从 CPU 转向 GPU 并不是简单地更换编译目标，而是计算范式与存储层级的根本跃迁：CPU 依赖少量高主频核心与大容量的硬件自动缓存（L1/L2/L3），而 GPU 依赖数千至上万个并发线程（SIMT 执行模型）以及由编译器显式管理的片上存储器（寄存器文件与共享内存）。本精学指南将沿原书脉络，从向量加法、一维滑动窗口求和到矩阵乘法（GEMM）的两级分块与 MetaSchedule 自动调优，逐层拆解 **SIMT 线程映射代数**、**滑动窗口 Halo 与存储压缩推导**、**全局内存合并访存（Coalescing）字节级分析**，以及 **两级分块算术强度（Arithmetic Intensity）闭环计算**。

## 一、GPU 硬件架构与 SIMT 线程映射代数

在编写任何 GPU TensorIR 调度原语之前，必须先将抽象的循环迭代空间与 GPU 的三级物理/执行层级建立严格的一一对应关系。

![GPU 硬件架构概览（流式多处理器与计算核心层级）](/assets/images/gpu_arch.png)

![GPU 流式多处理器与线程块/共享内存映射关系](/assets/images/gpu_stream_processors.png)

### 1.1 逻辑执行层级、物理硬件与 TVM Scope 的严格映射

| 逻辑概念（CUDA 术语） | TVM TensorIR 原语 / 轴标签 | 物理硬件承载体 | 对应存储层级与生命周期 |
| :--- | :--- | :--- | :--- |
| **Grid（网格）** | 核函数启动范围 | 整个 GPU 设备 | **Global Memory（HBM / DRAM）**，全设备可见，带宽最低、延迟最高（~200–400 周期） |
| **Thread Block / CTA（线程块）** | `blockIdx.x / y / z` | 单个 **SM（Streaming Multiprocessor）** | **Shared Memory（`shared`）**，同 Block 内所有线程共享，片上 SRAM，延迟低（~20–30 周期） |
| **Warp（线程束，32 线程）** | 硬件隐式调度单元（连续 32 个线性线程 ID） | SM 内的 Warp Scheduler 与 SIMT Core | 同周期以锁步（Lockstep）执行同一条指令，合并访存的基本事务单位 |
| **Thread（线程）** | `threadIdx.x / y / z` | SM 内的单个计算流水线（Core） | **Register File（`local`）**，单线程私有，带宽最高、延迟最低（~1 周期） |

```text
GPU Device (Global Memory / HBM)
 ├── SM 0 ◄──── CTA (blockIdx.x = 0) ──► Shared Memory (块内共享 SRAM)
 │               ├── Warp 0 (threadIdx.x =  0..31) ──► 32 并发 SIMT 通道 + 私有寄存器
 │               ├── Warp 1 (threadIdx.x = 32..63) ──► 32 并发 SIMT 通道 + 私有寄存器
 │               ├── Warp 2 (threadIdx.x = 64..95)
 │               └── Warp 3 (threadIdx.x = 96..127)
 ├── SM 1 ◄──── CTA (blockIdx.x = 1) ──► Shared Memory (独立片上空间)
 └── ...
```

<div class="callout" markdown="1">
**工程要点：SM 并行与片上资源约束**
一个线程块（CTA）一旦被调度到某个 SM 上，在执行结束前不会迁移到其他 SM；反过来，单个 SM 可以同时驻留多个 CTA，以通过 Warp 切换隐藏全局内存访问延迟。每个 CTA 消耗的 **Shared Memory 字节数** 与 **单线程寄存器数量** 直接决定单个 SM 的并发驻留率（Occupancy）。
</div>

### 1.2 向量加法与 `blockIdx.x` / `threadIdx.x` 映射推导

以向量加法 `MyModuleVecAdd`（长度 $N = 1024$）为例，原始计算仅有一层空间循环 `for i in T.grid(1024)`。为了在 GPU 上并发执行，必须通过 `split` + `bind` 构造两级索引双射：

```python
sch = tvm.s_tir.Schedule(MyModuleVecAdd)
block_C = sch.get_sblock("C")
i, = sch.get_loops(block=block_C)
i0, i1 = sch.split(i, [None, 128])
sch.bind(i0, "blockIdx.x")
sch.bind(i1, "threadIdx.x")
```

![GPU 线程块（blockIdx.x 与 threadIdx.x 一维映射）](/assets/images/gpu_thread_blocks.png)

设线程块大小为 $B = 128$，网格大小为 $G = \lceil N / B \rceil = 8$。`split` + `bind` 在迭代空间 $[0, N)$ 与硬件线程坐标 $(b_x, t_x) \in [0, G) \times [0, B)$ 之间建立了精确的**线性双射**：

$$i(b_x, t_x) = b_x \cdot B + t_x = \text{blockIdx.x} \times 128 + \text{threadIdx.x}$$

进一步映射到 SIMT 硬件的 Warp 与 Lane 编号：

$$\text{warp\_id} = \left\lfloor \frac{t_x}{32} \right\rfloor \in \{0, 1, 2, 3\}, \qquad \text{lane\_id} = t_x \bmod 32 \in [0, 31]$$

对于每个 Warp 内的 32 条线程，读取 `A[i]` 的字节地址序列为：

$$\text{addr}(\text{lane\_id}) = \text{base}_A + 4 \cdot \big(128 \cdot b_x + 32 \cdot \text{warp\_id} + \text{lane\_id}\big)$$

相邻通道的地址步长恒为 $\Delta \text{addr} = 4\text{ Bytes}$。32 个通道恰好覆盖一段连续且 128 字节对齐的 $32 \times 4 = 128\text{ Bytes}$ 区间，硬件访存控制器将其合并为**单次 128B Cache Line 事务**（效率 100%）。

<div class="callout" markdown="1">
**编译与跨平台执行提醒**
使用 `rt_mod = tvm.compile(sch.mod, target="cuda")` 后，TVM 将同一份调度好的 TensorIR 降级为两部分：**Host 侧驱动启动代码**（负责配置 `gridDim` / `blockDim` 与参数打包）与 **Device 侧 CUDA Kernel**。原书同时提醒：在缺少物理 GPU 的构建环境中，部分运行验证代码无法直接求值，但调度变换与 IR/源码生成依然可完整检查。
</div>

## 二、滑动窗口求和：Shared Memory、Halo 边界与协作搬运

向量加法中每个输入元素只被读取一次（零数据复用），因此无需片上缓存。而对于一维滑动窗口求和 `MyModuleWindowSum`：

$$B[i] = A[i] + A[i+1] + A[i+2], \qquad i \in [0, 1024), \quad A \in \mathbb{R}^{1027}$$

这等价于卷积核权重为 $[1, 1, 1]$、窗口宽度 $W = 3$ 的一维卷积。每个内部元素 $A[k]$ 会被 $B[k-2], B[k-1], B[k]$ **重复读取 3 次**。

![滑动窗口求和（权重为 1, 1, 1 的一维滑窗计算与共享内存缓存段）](/assets/images/window_sum.png)

### 2.1 Halo 边界与全局访存量推导

若直接采用与向量加法相同的 `split(i, [None, 128])` + `bind` 而不引入共享内存：
- 每个线程发起 3 次独立的全局内存（或 L1/L2）读取；
- 整个核函数共发起 $W \cdot N = 3 \times 1024 = 3072$ 次 `float32` 读取指令。

现在考察单个线程块 $b_x$（负责输出索引 $i \in [b_x B,\; b_x B + B - 1]$，其中 $B = 128$）所依赖的输入闭区间：

$$\mathcal{R}(b_x) = \bigcup_{t_x=0}^{B-1} \{b_x B + t_x,\; b_x B + t_x + 1,\; b_x B + t_x + 2\} = \big[\, b_x B,\; b_x B + B + W - 2 \,\big]$$

该区间长度精确为：

$$|\mathcal{R}(b_x)| = B + W - 1 = 128 + 3 - 1 = 130$$

其中多出来的 $W - 1 = 2$ 个边界元素称为**光环区（Halo Region）**。当一个线程块先将这 130 个元素加载到 Shared Memory 中，再由块内 128 个线程从 Shared Memory 完成三点累加时：

$$\text{总 GMEM 读取元素数} = G \cdot (B + W - 1) = \frac{N}{B}(B + W - 1) = N\left(1 + \frac{W - 1}{B}\right)$$

带入 $N = 1024, B = 128, W = 3$：
- 无 Shared Memory 复用：$3072$ 次 `float32` 读取；
- 引入 Shared Memory 后：$8 \times 130 = 1040$ 次 `float32` 全局读取，流量直接下降为原来的 $\frac{1040}{3072} \approx 33.9\%$，复用增益为：

$$\text{Reuse Factor} = \frac{W}{1 + (W - 1)/B} = \frac{3}{1 + 2/128} \approx 2.95\times$$

当窗口更宽（例如 $W = 7$ 或 2D $3\times 3$ 卷积 $W = 9$）时，只要片上容量允许，增大块尺寸 $B$ 可以让边界 Halo 开销 $\frac{W-1}{B}$ 趋近于 $0$，从而逼近理论极限 $W\times$ 的全局访存压缩率。

![GPU 流式多处理器内部的共享内存（Shared Memory）结构](/assets/images/gpu_stream_processors.png)

### 2.2 协作搬运（Cooperative Fetching）与编译器的自动隐式 Pass

在 TensorIR 中引入共享内存只需两步调度原语，但它们背后触发了 TVM 底层三个极其关键的自动化编译 Pass：

```python
# 1. 插入共享内存缓存阶段，并锚定在块级计算位置
A_shared = sch.cache_read(block_C, read_buffer_index=0, storage_scope="shared")
sch.compute_at(A_shared, i1)

# 2. 协作搬运：将 130 个元素的搬运循环切分并绑定到 128 个线程
ax = sch.get_loops(A_shared)[-1]
ax0, ax1 = sch.split(ax, [None, nthread])
sch.bind(ax1, "threadIdx.x")
```

请仔细核对调度后每个线程在 `A_shared` 阶段的精确执行行为：
1. **循环切分与尾块保护（Tail Guard）**：`ax` 范围为 $[0, 130)$，按 `[None, 128]` 拆分后，外层 `ax0` $\in \{0, 1\}$，内层 `ax1`（绑定到 `threadIdx.x`）$\in [0, 128)$。TVM 自动生成边界谓词：
   $$\text{if } (128 \cdot \text{ax0} + \text{threadIdx.x} < 130)$$
   - `ax0 = 0`：全部 128 个线程协作加载前 128 个元素（`A_shared[0..127]`）；
   - `ax0 = 1`：仅 `threadIdx.x` $\in \{0, 1\}$ 加载最后 2 个 Halo 元素（`A_shared[128..129]`），其余 126 个线程被谓词屏蔽。
2. **存储压缩（Storage Compaction）**：尽管原始张量 `A` 长度为 1027，但 TVM 静态分析出每个 CTA 仅访问长度为 130 的滑窗区域，自动将共享内存数组压缩分配为 `__shared__ float A_shared[130]`（仅占 520 字节），并将索引平移为 `A_shared[ax0 * 128 + threadIdx.x]`。
3. **块内同步屏障自动插入（ThreadSync Pass）**：写 `A_shared` 与随后跨线程读 `A_shared[threadIdx.x + 1]`、`A_shared[threadIdx.x + 2]` 之间存在**跨线程写后读（RAW）依赖**。TVM 编译降级时会自动在搬运循环与计算语句之间插入 `__syncthreads()`，避免数据竞争。

### 2.3 同一份 Schedule 的跨平台代码生成（CUDA 与 Metal）

因为 TensorIR 调度描述的是抽象的并行轴绑定（`blockIdx.x` / `threadIdx.x`）与存储作用域（`shared`），并未硬编码特定厂商语法，只需切换 `target` 即可面向异构 GPU 后端生成原生核函数：

- `tvm.compile(sch.mod, target="cuda")` → 生成 CUDA C++ Kernel（`__shared__`、`__syncthreads()`、`blockIdx.x`、`threadIdx.x`），可通过 `rt_mod.imported_modules[0].get_source()` 检视；
- `tvm.compile(sch.mod, target="metal")` → 自动映射为 Apple Metal Shading Language（`threadgroup float`、`threadgroup_barrier(mem_flags::mem_threadgroup)`、`threadgroup_position_in_grid`、`thread_position_in_threadgroup`）。

{% details 深度自测 1：如果将 sch.compute_at(A_shared, i1) 改为 sch.compute_at(A_shared, i0)，或者忘记协作搬运会怎样？ %}
**解答剖析：**

1. **`compute_at(A_shared, i1)` 与 `compute_at(A_shared, i0)` 的语义区别**：
   - 在 `MyModuleWindowSum` 中，`i0` 绑定了 `blockIdx.x`，`i1` 绑定了 `threadIdx.x`。由于 `A_shared` 的存储作用域是 `shared`（CTA 级共享），TVM 在语义上要求整个 `blockIdx.x` 对应的共享区域都被填充完毕后再执行计算。把 `A_shared` 放在 `i1` 内侧时，TVM 的 `CompactBufferAllocation` 与 `ThreadSync` 会识别出 `A_shared` 处于 `shared` 作用域，依然需要按 CTA 维度分配 130 个元素；但如果不对 `A_shared` 的加载循环执行 `split + bind("threadIdx.x")`，则会导致 **128 个线程中的每一条线程都把 130 个元素串行搬运一遍**（冗余加载 $128\times$！），彻底破坏协作搬运的初衷。
2. **为什么必须执行协作搬运（Cooperative Fetching）**：
   - 只有将 `A_shared` 的搬运循环也绑定到 `threadIdx.x`，每个线程才只需负责 $\lceil 130 / 128 \rceil = 2$ 次读取，将单线程访存开销从 $130$ 降至 $\le 2$，同时在 `ax0 = 0` 时让 128 个线程形成连续的合并访存。
{% enddetails %}

## 三、矩阵乘法（GEMM）优化第一阶：寄存器级局部内存分块（Local Blocking）

现在进入深度学习最核心的计算密集型算子——矩阵乘法 `MyModuleMatmul`（$M = N = K = 1024$，`float32`）：

$$C[i, j] = \sum_{k=0}^{K-1} A[i, k] \cdot B[k, j]$$

总浮点运算量为 $2MNK = 2 \times 1024^3 \approx 2.147 \times 10^9\text{ FLOPs}$。若采用最朴素的一线程算一元素方案（`1 thread -> 1 C[i,j]`），每次 FMA（2 FLOPs）都需要读取 1 个 `A` 元素（4B）和 1 个 `B` 元素（4B），算术强度仅为：

$$\text{AI}_{\text{naive}} = \frac{2\text{ FLOPs}}{8\text{ Bytes}} = 0.25\text{ FLOP/B}$$

远低于现代 GPU 数十甚至上百 FLOP/B 的屋顶线拐点（Roofline Ridge Point），计算单元几乎完全处于等待访存的空转状态。

### 3.1 局部内存分块（Thread-Level Register Tiling）原理

![GPU 局部内存分块（每线程计算 V×V 局部子矩阵的条带复用示意）](/assets/images/gpu_local_blocking.png)

核心思想是让**单个线程负责计算一个 $V_y \times V_x$ 大小的局部输出子矩阵**（原书取 $V_y = V_x = 8$），将其累加器固定在线程私有的寄存器文件（`C.local`）中。在归约维 `k` 的每一步 `k1` 上，单线程只需读取长度为 $V_y$ 的 `A` 列条带与长度为 $V_x$ 的 `B` 行条带，即可做一次外积（Outer Product）更新全部 $V_y \times V_x$ 个累加器：

- 读取量：$V_y + V_x = 8 + 8 = 16$ 个 `float32`（64 字节）；
- 计算量：$V_y \times V_x = 64$ 次 FMA $= 128\text{ FLOPs}$；
- 单元素复用次数：`A` 条带中每个元素复用 $V_x = 8$ 次，`B` 条带中每个元素复用 $V_y = 8$ 次；
- 算术强度直接提升 $8\times$：

$$\text{AI}_{\text{local}} = \frac{2 V_y V_x K}{4(V_y + V_x) K} = \frac{V_y V_x}{2(V_y + V_x)} = \frac{8 \times 8}{2(8 + 8)} = 2.0\text{ FLOP/B}$$

### 3.2 `blocking` 函数逐行解剖（6 条关键调度原语）

对照原书中的 `blocking(sch, 8, 8, 8, 8, 4)`：

| 调度语句 | 维度变化（$M=N=K=1024$） | 硬件语义与作用 |
| :--- | :--- | :--- |
| `C_local = sch.cache_write(block_C, 0, "local")` | 引入线程私有缓冲 `C.local` | 累加过程全程驻留寄存器，避免在 $K=1024$ 次迭代中反复读写全局内存 `C[i, j]` |
| `split(i, [None, 8, 8])`, `split(j, [None, 8, 8])` | $i \to (16, 8, 8)$，$j \to (16, 8, 8)$ | 三级切分：外层 `i0, j0` 为 Grid ($16 \times 16$ CTAs)，中层 `i1, j1` 为 Block ($8 \times 8 = 64$ 线程)，内层 `i2, j2` 为单线程寄存器分块 ($8 \times 8$) |
| `k0, k1 = sch.split(k, [None, 4]); sch.unroll(k1)` | $k \to (256, 4)$ | 将内层 `k1` 展开 4 步，减少循环分支指令并利于指令级并行（ILP） |
| `sch.reorder(i0, j0, i1, j1, k0, k1, i2, j2)` | 空间块/线程轴外提，局部外积轴 `i2, j2` 置于最内层 | 保证 `k` 循环每前进一步，就完整更新一次 $8 \times 8$ 外积子块 |
| `sch.reverse_compute_at(C_local, j1)` | 将 `C.local -> C` 的写回移至 `j1` 内侧、`k0` 外侧 | 直到所有 $K=1024$ 次归约完全结束后，才将 64 个寄存器结果一次性写回全局内存 `C` |
| `sch.decompose_reduction(block_C, k0)` | 拆分 `C_init` 与 `C_update` 两个 Block | 消除每次迭代判断 `k == 0` 的分支开销，初始化在 `k0` 之前执行一次即可 |

## 四、矩阵乘法优化第二阶：Shared Memory 分块与向量化合并访存

尽管 Local Blocking 将每线程的访存量降低了 $8\times$，但观察同一个 CTA 内的 $8 \times 8 = 64$ 个线程会发现巨大的**块内跨线程冗余**：
- 同处一行（相同 `i1`、不同 `j1`）的 8 个线程，需要读取**完全相同的 `A` 矩阵行条带**；
- 同处一列（不同 `i1`、相同 `j1`）的 8 个线程，需要读取**完全相同的 `B` 矩阵列条带**。

也就是说，若不借助 Shared Memory，同一份数据仍被块内相邻线程重复从全局内存（或 L2）拉取了 **8 遍**！

![GPU 共享内存分块（同一线程块内相邻线程通过 Shared Memory 复用 A、B 子块）](/assets/images/gpu_shared_blocking.png)

### 4.1 交互实验：调节 Block Tile 与寄存器分块，实时观察两级复用率

下方交互计算器对应经典的两级矩阵乘分块模型（CTA 覆盖 $L \times L$ 输出块，单线程负责 $V \times V$ 局部寄存器块）。拖动滑块，直观感受 **CTA 数量、单块 Shared Memory 占用、每线程寄存器压力** 以及 **GMEM 复用率（$L\times$）与 SMEM→寄存器复用率（$V\times$）** 之间的硬件权衡：

<div data-widget="mlc-gpu-bind"></div>

### 4.2 两级分块的流量与算术强度推导

在原书 `blocking_with_shared(sch, 8, 8, 8, 8, 8)` 中，各分块参数为：
- 线程级分块：$V_y = 8,\; V_x = 8$；
- 线程块级线程数：$T_y = 8,\; T_x = 8 \implies \text{nthread} = 64$（融合成一维 `tx = fuse(i1, j1)` 绑定至 `threadIdx.x`）；
- CTA 输出块尺寸：$B_M = T_y V_y = 64,\; B_N = T_x V_x = 64$；
- 沿归约轴的分块深度：$B_K = 8$。

对于每个 CTA，在 `k0` 循环的每一次迭代（共 $K / B_K = 128$ 次）：
1. **阶段一（GMEM $\to$ SMEM 协作搬运）**：64 个线程合力将大小为 $B_M \times B_K = 64 \times 8 = 512$ 个 `float32`（$2\text{ KB}$）的 `A.shared` 块，以及大小为 $B_K \times B_N = 8 \times 64 = 512$ 个 `float32`（$2\text{ KB}$）的 `B.shared` 块搬入片上共享内存（合计仅占用 $4\text{ KB}$ Shared Memory），随后由编译器插入 `__syncthreads()`。
2. **阶段二（SMEM $\to$ Register 外积计算）**：每个线程在 `k1` $\in [0, 8)$ 内从高速 Shared Memory 读取 8 个 `A` 与 8 个 `B` 元素，更新自己私有的 $8 \times 8$ 寄存器块 `C.local`。

此时，从**全局内存（HBM）视角**观测整个 CTA 的算术强度：

$$\text{AI}_{\text{GMEM}} = \frac{2 B_M B_N K}{4(B_M + B_N) K} = \frac{B_M B_N}{2(B_M + B_N)} = \frac{64 \times 64}{2 \times (64 + 64)} = 16.0\text{ FLOP/B}$$

将三阶演化放在同一张定量对比表中，优化的物理机制一目了然：

| 优化阶段 | 全局内存读取总流量（$1024^3$ GEMM） | GMEM 复用倍数 | GMEM 算术强度 | SMEM 复用倍数 | 每线程核心寄存器估算（`C` + `A/B` 缓存） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **朴素并行（Naive）** | $2 \times 1024^3 \times 4\text{B} = 8.59\text{ GB}$ | $1\times$ | $0.25\text{ FLOP/B}$ | — | $1 + 2 = 3$ |
| **Local Blocking**（$8\times 8$） | $1.07\text{ GB}$ | $8\times$ | $2.0\text{ FLOP/B}$ | — | $64 + 16 = 80$ |
| **Shared + Local Blocking**（$64\times 64 \times 8$） | $0.134\text{ GB}$（$134\text{ MB}$） | **$64\times$** | **$16.0\text{ FLOP/B}$** | **$8\times$** | $64 + 16 = 80$ |

### 4.3 全局内存合并访存（Coalescing）与 `float4` 向量化搬运的字节级证明

仔细看原书中极为精妙的 `cache_read_and_coop_fetch` 辅助函数：

```python
def cache_read_and_coop_fetch(sch, block, nthread, read_idx, read_loc):
    read_cache = sch.cache_read(block=block, read_buffer_index=read_idx, storage_scope="shared")
    sch.compute_at(block=read_cache, loop=read_loc)
    # vectorized cooperative fetch
    inner0, inner1 = sch.get_loops(block=read_cache)[-2:]
    inner = sch.fuse(inner0, inner1)
    _, tx, vec = sch.split(loop=inner, factors=[None, nthread, 4])
    sch.vectorize(vec)
    sch.bind(tx, "threadIdx.x")
```

为什么必须先将 `A.shared` / `B.shared` 的二维搬运循环 `fuse` 成一维，再按 `[None, nthread, 4]` 切分，并对最内层 `4` 实施 `vectorize`？我们来做严格的**硬件访存事务推导**：

GPU 全局内存控制器按 **32 字节扇区（Sector）** 与 **128 字节缓存行（Cache Line）** 服务单个 Warp（32 条线程）的访存请求。设一个 Warp 内第 $\ell \in [0, 31]$ 号通道（Lane）访问的字节地址为 $a(\ell)$，每次指令加载宽度为 $w \in \{4, 8, 16\}$ 字节：
- **理想合并条件**：相邻通道访问的地址严格连续，即 $a(\ell + 1) - a(\ell) = w$，此时 32 条线程的请求落入最少数量的连续 32B 扇区，有效字节利用率达 $100\%$。
- **非合并惩罚**：若相邻通道按大跨度（Stride $\ge 32\text{B}$）跳行访问，单个 Warp 的 32 条线程可能击中多达 32 个独立扇区，实际 DRAM 事务带宽被浪费高达 $8\times$（对 `float32` 而言每 32B 扇区只用掉 4B）！

现在将 `nthread = 64`、块元素总数 $512$ 代入 `split(inner, [None, 64, 4])`：
- 外层循环次数 $= 512 / (64 \times 4) = 2$（`ax0` $\in \{0, 1\}$）；
- 每个线程单次迭代通过 `vectorize(4)` 生成单条 **128-bit 向量加载指令** `LDG.E.128`（对应 CUDA `float4`，一次搬运 16 字节），指令发射数减少 $4\times$；
- 检验 **`B.shared`（$8 \times 64$，行主序）** 的 Warp 0（`tx = 0..31`）在 `ax0 = 0` 时的字节地址：
  - 行宽为 $64$ 个 `float32`（$= 256\text{B}$），每行恰好由 $16$ 个连续线程（每人 `float4` $= 16\text{B}$）完整铺满；
  - `tx = 0..15` 读取第 0 行连续 $256\text{B}$ $\to$ 精确覆盖 **8 个连续 32B 扇区（2 条 128B 缓存行），利用率 100%**；
  - `tx = 16..31` 读取第 1 行连续 $256\text{B}$ $\to$ 精确覆盖 **8 个连续 32B 扇区（2 条 128B 缓存行），利用率 100%**；
- 再检验 **`A.shared`（$64 \times 8$，行主序）** 的 Warp 0（`tx = 0..31`）在 `ax0 = 0` 时的字节地址：
  - 行宽为 $8$ 个 `float32`（$= 32\text{B}$），恰好等于 **1 个 32B 扇区**！
  - `tx = 0, 1` 共同读取第 0 行完整的 $32\text{B}$（1 个扇区，利用率 100%）；`tx = 2, 3` 读取第 1 行完整的 $32\text{B}$（1 个扇区，利用率 100%）；以此类推，Warp 0 跨 16 行共精准命中 **16 个 32B 扇区**，没有任何一个扇区存在冗余字节浪费！

```text
B.shared (8×64, 每行 256B = 8 Sectors) — Warp 0 (tx = 0..31), ax0 = 0:
Row 0: [tx0:16B][tx1:16B]...[tx15:16B]  ──► 256B 连续合并 (8 Sectors, 100% 有效)
Row 1: [tx16:16B][tx17:16B]...[tx31:16B] ──► 256B 连续合并 (8 Sectors, 100% 有效)

A.shared (64×8, 每行 32B = 1 Sector) — Warp 0 (tx = 0..31), ax0 = 0:
Row 0: [tx0:16B][tx1:16B] ──► 32B = 1 Sector (100% 有效)
Row 1: [tx2:16B][tx3:16B] ──► 32B = 1 Sector (100% 有效)
... (共 16 行 × 1 Sector = 16 Sectors, 0 字节浪费)
```

<div class="callout" markdown="1">
**为什么 `blocking_with_shared` 要将 `i1, j1` 融合成一维 `tx = fuse(i1, j1)`？**
在 `blocking` 中我们使用了二维线程块 `(threadIdx.y=8, threadIdx.x=8)`；但在 `blocking_with_shared` 中，为了复用同一个一维线程索引 `threadIdx.x`（范围 $0..63$）来驱动 `A.shared` 和 `B.shared` 的一维 `fuse` 协作搬运，将主计算块的 `(i1, j1)` 也融合并绑定到一维 `threadIdx.x` 是最简洁且避免二维到一维重映射错位的设计。注意：**协作搬运时的线程组织方式（一维线性连续）与计算时的线程逻辑布局（$8 \times 8$ 二维网格）可以完全解耦！**
</div>

{% details 深度自测 2：若将 B_K 从 8 缩减为 4（即 A.shared 变为 64×4），同样使用 vec = 4 向量化协作搬运，扇区利用率会发生什么变化？ %}
**解答剖析：**

- 当 $B_K = 4$ 时，`A.shared` 每行仅有 $4$ 个 `float32`（$= 16\text{B}$），小于单个硬件 32B 扇区！
- 此时单条线程（如 `tx = 0`）加载第 0 行的 `float4`（16B），而下一条线程 `tx = 1` 直接跳到下一行（偏移 $1024 \times 4 = 4096\text{B}$）加载第 1 行的 16B。
- 由于每行只读取了前 16 字节，硬件 DRAM 控制器仍不得不以最小粒度（32 字节扇区）搬运数据，导致 **50% 的全局内存总线带宽被白白浪费**！
- 这正是原书在 `blocking`（无 Shared Memory）中取 `tile_k = 4`，而在 `blocking_with_shared` 中刻意将 `tile_k` 提升至 **`8`**（恰好凑满 $8 \times 4\text{B} = 32\text{B}$ 单扇区宽度）的深层硬件原因。
{% enddetails %}

## 五、从手工调度到 MetaSchedule 自动程序优化

至此，我们已经通过手工构造完成了从朴素并行 $\to$ Local Blocking $\to$ Shared Memory + 向量化协作搬运的完整演进。然而在实际 GPU 算子工程中，最优的分块组合 $(T_y, T_x, V_y, V_x, B_K)$、循环展开深度、向量化宽度、共享内存 Bank Conflict 消除（Padding/Swizzle）以及不同代际 GPU（如 Pascal Tesla P100、Volta V100、Ampere A100、Hopper/Blackwell）的寄存器与 SMEM 容量配比千差万别，纯手工调参难以跨架构泛化。

原书最后展示了如何直接调用 **MetaSchedule（`tvm.s_tir.meta_schedule`）** 对同一个 `MyModuleMatmul` 自动搜索 GPU 调度空间：

```python
from tvm.s_tir import meta_schedule as ms

database = ms.tune_tir(
    mod=MyModuleMatmul,
    target="nvidia/tesla-p100",
    max_trials_global=64,
    num_trials_per_iter=64,
    work_dir="./tune_tmp",
)
sch = ms.tir_integration.compile_tir(database, MyModuleMatmul, "nvidia/tesla-p100")
sch.mod.show()
```

### 手工调度与 MetaSchedule 自动搜索的对应关系

| 维度 | 手工 GPU TensorIR 调度 | MetaSchedule 自动调优（`ms.tune_tir`） |
| :--- | :--- | :--- |
| **设计规则来源** | 工程师手动组合 `cache_write` / `cache_read` / `split` / `bind` / `vectorize` | 内置 MultiLevelTiling 等 GPU Schedule Rule 自动生成包含多级分块、协作搬运、共享内存缓存与展开的**搜索空间** |
| **超参确定方式** | 人工经验指定（如 `8, 8, 8, 8, 8`） | 演化搜索 + XGBoost 代价模型引导采样，在目标 GPU（如 `nvidia/tesla-p100`）上实测反馈迭代 |
| **目标硬件适配** | 更换 GPU 架构常需重调参数甚至重写结构 | 只需修改 `target` 描述字符串（含 SM 数量、寄存器上限、Shared Memory 上限），自动适配最优配置 |
| **核心价值** | 建立对 SIMT、局部性与访存合并的底层直觉，定义有效搜索原语 | 在工程师构建的良构变换空间上自动逼近甚至超越手工调优吞吐（GFLOPS） |

{% details 深度自测 3：在 blocking_with_shared(8, 8, 8, 8, 8) 中，为什么不能无限制地增大 V_y 和 V_x（例如设成 16×16）来追求更高的算术强度？ %}
**解答剖析：**

尝试在上面的交互计算器中把寄存器分块 $V$ 往大调即可看到瓶颈所在：
1. **单线程寄存器硬上限（Hardware Register Limit）**：CUDA 架构规定单线程最多只能使用 **255 个 32 位寄存器**。若设 $V_y = V_x = 16$，仅 `C.local` 累加器就需要 $16 \times 16 = 256$ 个寄存器，加上 `A`/`B` 条带缓存（32 个）与地址/循环控制寄存器，总需求超过 300 个寄存器，必然触发 **Register Spilling（寄存器溢出到本地内存/DRAM）**，导致性能断崖式暴跌。
2. **SM 并发驻留率（Occupancy）下降**：即使未触发溢出（例如单线程用满 128 个寄存器），单个 SM 的 65,536 个寄存器总池也最多只能同时容纳 $65536 / 128 = 512$ 条线程（仅 16 个 Warp），隐藏全局内存与指令流水线延迟的能力显著下降。
3. **最优平衡点**：因此实际工程与 MetaSchedule 搜索通常将单线程输出分块 $V_y \times V_x$ 控制在 $4\times 4$ 到 $8\times 8$（即 16–64 个累加器）之间，同时增大 CTA 级分块 $B_M \times B_N$（如 $64\times 64$ 或 $128\times 128$）以压榨 Shared Memory 复用率。
{% enddetails %}

## 六、本章核心知识图谱总结

1. **两级并行映射**：GPU 采用 Grid（`blockIdx`）$\to$ CTA/SM $\to$ Thread（`threadIdx`）的两级显式并行结构；在 TensorIR 中通过 `split` + `bind`（以及必要时的 `fuse`）将张量循环映射到 SIMT 线程网格。
2. **数据复用决定性能上限**：
   - 滑动窗口类算子利用 `cache_read(..., "shared")` + **协作搬运（Cooperative Fetching）** 消除相邻线程对重叠区与 Halo 区的冗余全局读取，并依托 TVM 自动完成共享内存压缩与 `__syncthreads()` 同步插入；
   - 矩阵乘法通过 **寄存器级局部内存分块（Local Blocking）** 与 **Shared Memory 块级分块（Shared Blocking）** 形成二级数据复用，将 $1024^3$ GEMM 的全局访存算术强度从 $0.25\text{ FLOP/B}$ 提升至 $16.0\text{ FLOP/B}$（$64\times$ 流量压缩）。
3. **合并访存与向量化**：借助 `fuse` + `split(..., [None, nthread, 4])` + `vectorize` 组织协作搬运，可生成 128-bit `float4` 向量加载并最大化 32B 硬件扇区利用率。
4. **跨平台与自动调优闭环**：同一套 TensorIR 调度抽象既可直接编译至 CUDA、Metal 等多类 GPU 平台，也能交由 MetaSchedule 自动搜索面向特定微架构的高性能实现。下一章将进一步探讨更深层的硬件特化技术（如 Tensor Core 张量化与专用硬件原语映射）。
