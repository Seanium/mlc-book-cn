本节从 GPU 层次化内存分块自然过渡到**专用张量硬件（Tensor Core / NPU / 脉动阵列）**的编译抽象。理解本节的核心，在于打通两条相互呼应的主线：一是如何利用 `cache_read` / `cache_write`、**协作搬运（Cooperative Fetching）**与 **`vthread` 寄存器分块**压榨分级存储带宽；二是如何通过 **`blockize` 块化**、**专用内存作用域（Special Memory Scope）**与 **`TensorIntrin` + `tensorize` 硬件原语下沉**，将高层循环自动映射为硬件原生矩阵乘指令或定制微内核。

## 一、硬件专用化趋势与张量计算范式

![硬件专用化发展趋势](/assets/images/hardware_specialization.png)

回顾硬件算力密度的演进，体系结构经历了从**标量（Scalar）** $\to$ **向量（SIMD：AVX-512 / ARM NEON）** $\to$ **矩阵/张量引擎（NVIDIA Tensor Core / Google TPU MXU / Apple AMX）**的三级跃迁。其底层驱动力是计算逻辑面积与片外 DRAM 带宽之间的剪刀差——每次从主存搬运数据的能耗与延迟远高于单次乘加（FMA）运算，因此硬件必须以**二维矩阵 Tile** 为原子粒度执行计算。

以本节引入的 $16 \times 16 \times 16$ 矩阵乘微操作（`C += A @ B.T`）为例，我们可以定量计算单个张量指令周期的数据复用收益：

- **浮点计算量（FLOPs）**：单次 $16 \times 16 \times 16$ 乘加包含 $2 \times 16^3 = 8192\text{ FLOPs}$。
- **输入操作数搬运量**：加载 FP32 的 `A_reg(16, 16)` 与 `B_reg(16, 16)` 共需 $2 \times 16 \times 16 \times 4\text{ B} = 2048\text{ B}$。
- **单步计算访存比（Arithmetic Intensity）**：仅就 `A_reg` 和 `B_reg` 而言，算术强度立即达到 $8192 / 2048 = 4\text{ FLOP/B}$（而标量逐元素计算若无缓存复用仅约 $0.17\text{ FLOP/B}$）。
- **片上累加器写回压缩**：对于 $1024 \times 1024$ 矩阵乘，沿规约维 $K = 1024$ 需迭代 $1024 / 16 = 64$ 次。由于中间部分和全部驻留在片上 `C_accumulator(16, 16)` 中，最后仅在 $k$ 循环结束时执行一次 `accel_dma_copy` 写回 DRAM，使输出矩阵 $C$ 的主存读写流量直接压缩 **$64\times$**。

![数据在专用硬件内存区域间的流动](/assets/images/hardware_specialization_abc.png)

### 底层 NumPy 硬件行为模型（`lnumpy_tmm`）

为了将专用加速器的执行语义剥离出来，本节先用三组原语函数在 Python 中构造了硬件抽象模型：

1. `accel_fill_zero(C_accumulator)`：在片上累加器内存清零；
2. `accel_dma_copy(dst, src)`：在全局 DRAM 与专用片上存储（`A_reg` / `B_reg` / `C_accumulator`）之间执行二维多维 DMA 搬运；
3. `accel_tmm_add(C_accumulator, A_reg, B_reg)`：执行原子级 $16 \times 16 \times 16$ 矩阵乘累加 $C_{\text{acc}} \mathrel{+}= A_{\text{reg}} B_{\text{reg}}^T$。

```python
def accel_fill_zero(C):
    C[:] = 0

def accel_tmm_add(C, A, B):
    C[:] += A @ B.T

def accel_dma_copy(reg, dram):
    reg[:] = dram[:]

def lnumpy_tmm(A: np.ndarray, B: np.ndarray, C: np.ndarray):
    # a special accumulator memory
    C_accumulator = np.empty((16, 16), dtype="float32")
    A_reg = np.empty((16, 16), dtype="float32")
    B_reg = np.empty((16, 16), dtype="float32")

    for i in range(64):
        for j in range(64):
            accel_fill_zero(C_accumulator[:,:])
            for k in range(64):
                accel_dma_copy(A_reg[:], A[i * 16 : i * 16 + 16, k * 16 : k * 16 + 16])
                accel_dma_copy(B_reg[:], B[j * 16 : j * 16 + 16, k * 16 : k * 16 + 16])
                accel_tmm_add(C_accumulator[:,:], A_reg, B_reg)
            accel_dma_copy(C[i * 16 : i * 16 + 16, j * 16 : j * 16 + 16], C_accumulator[:,:])
```

<div class="callout" markdown="1">
**工程洞察：注意乘法表达式中的转置 `A @ B.T`**

原章代码计算的是 $C[i, j] = \sum_k A[i, k] \cdot B[j, k]$（即 `A @ B.T`），而非标准的 `A @ B`。在硬件与编译器设计中，将 $B$ 按行存储为 $(N, K)$（NT 布局）具有极高的工程价值：访问 `B[j, k]` 时，内层规约轴 $k$ 恰好落在 $B$ 的最内层连续内存维度上，使 DMA 搬运与 SIMD/Tensor Core 加载均无需在访存时做跨步转置。
</div>

---

## 二、GPU 层次化分块：`cache_read("shared")`、`cache_write("local")` 与 `vthread` 深度拆解

在把上述硬件分块思想映射到真实 GPU（以及衔接到 Tensor Core 张量化）之前，必须先透彻掌握 GPU 三级内存体系下的 TensorIR 调度三板斧：**Shared Memory 协作搬运**、**Local Register 累加缓存**与 **`vthread`（Virtual Thread）寄存器分块**。

先通过下方交互式计算器，调节矩阵尺寸 $N$、线程块分块 $L$（CTA Tile）与每线程寄存器分块 $V$（VThread Tile），直观观察 CTA 网格规模、每 Block Shared Memory 占用、寄存器消耗与两级访存复用率之间的定量制约关系：

<div data-widget="mlc-gpu-bind"></div>

### 1. 三级存储数据流与复用率严格推导

考虑 $N \times N$ FP32 矩阵乘，假设每个 Thread Block（CTA）负责计算输出矩阵 $C$ 中一个 $L \times L$ 的子块，并在每个规约步沿 $K$ 轴切分步长 $K_b$（在交互器中取对称方阵 Tile $K_b = L$），每个线程负责计算其中 $V \times V$ 个输出元素（因此每 Block 物理线程数为 $\frac{L}{V} \times \frac{L}{V}$）：

```text
Global Memory (HBM / DRAM, ~2-3 TB/s, ~300-600 cycles)
  │  [cache_read("shared") + Cooperative Fetching]
  │  每个 CTA 协作搬运 A_tile[L, L] 与 B_tile[L, L]，整块被 L×L 输出复用
  ▼  ——▶ 全局内存（GMEM）访存流量缩减倍数：L×
Shared Memory (On-chip SRAM, ~15-20 TB/s, ~20-30 cycles)
  │  [vthread / local register tiling]
  │  每个线程从 SMEM 取出长度 V 的条带 A_frag[V] 与 B_frag[V] 做 V×V 外积
  ▼  ——▶ 共享内存（SMEM）访存流量再缩减倍数：V×
Register File (Thread-private, ~100+ TB/s, ~1 cycle)
  │  [cache_write("local")]
  └─▶ C_local[V, V] 全程驻留寄存器，完成全部 K 次规约后一次性写回 GMEM
```

我们可以严格写出每一级资源与访存量的解析表达式：

$$
\text{Grid 尺寸} = \left\lceil \frac{N}{L} \right\rceil \times \left\lceil \frac{N}{L} \right\rceil, \qquad
\text{SMEM/Block} = 2 \cdot L^2 \cdot 4\text{ B} = \frac{8 L^2}{1024}\text{ KB}
$$

对于全局内存（GMEM）读取：每个 CTA 负责计算 $L^2 \cdot N$ 次乘加（共 $2 L^2 N$ FLOPs），在沿 $K$ 轴的 $N / L$ 次迭代中，每次加载 $A$ 的 $L \times L$ 块与 $B$ 的 $L \times L$ 块，总计从 GMEM 读取 $2 L N$ 个元素。对比无分块时每个输出元素需独立读 $2N$ 个元素（每 CTA 共读 $2 L^2 N$ 个元素），**GMEM 访存量精准缩减了 $L$ 倍**：

$$
\text{GMEM 复用率} = \frac{2 L^2 N}{2 L N} = L
$$

对于共享内存（SMEM）到寄存器：在每个内层 $k_i$ 步，单个线程从 SMEM 加载 $V$ 个 $A$ 元素和 $V$ 个 $B$ 元素（共 $2V$ 次 LDS 读取），随后在寄存器中执行 $V \times V$ 外积（$V^2$ 次 FMA 指令，即 $2 V^2$ FLOPs），因此 **SMEM 到寄存器的元素复用率精准为 $V$ 倍**，每线程消耗的活跃寄存器数量约为：

$$
\text{Regs/Thread} \approx \underbrace{V^2}_{C_{\text{local}}\text{ 累加器}} + \underbrace{2V}_{A/B\text{ 切片缓存}}
$$

### 2. `cache_read("shared")` 与协作搬运（Cooperative Fetching）调度模式

若仅执行 `A_shared = sch.cache_read(block_C, 0, "shared")` 并 `sch.compute_at(A_shared, k0)`，此时 `A_shared` 对应的搬运循环尚未绑定到线程，会被每个线程重复执行或退化为单线程串行搬运。必须对缓存块执行**协作搬运（Cooperative Fetching）**调度：

```python
# 典型 GPU Shared Memory 协作搬运调度模板
A_shared = sch.cache_read(block_C, 0, "shared")
sch.compute_at(A_shared, k0)

# 将 A_shared 的空间拷贝轴融合为一维连续区间，再按物理线程数切分绑定
ax0, ax1 = sch.get_loops(A_shared)[-2:]
fused = sch.fuse(ax0, ax1)
# 若支持 128-bit 向量化访存，可先拆出 vectorize=4 (float4)
fused, vec = sch.split(fused, factors=[None, 4])
fused, tx = sch.split(fused, factors=[None, block_x])
fused, ty = sch.split(fused, factors=[None, block_y])
sch.bind(ty, "threadIdx.y")
sch.bind(tx, "threadIdx.x")
sch.vectorize(vec)
```

这段调度在 TVM 底层编译 Pass（`StorageFlatten` / `ThreadSync`）中会触发三项关键硬件优化：

1. **合并访存（Memory Coalescing）**：因为 `tx`（`threadIdx.x`）绑定在最内层（紧邻 `vec=4`），同一 Warp 内 32 个连续线程访问 Global Memory 中连续的 $32 \times 16\text{ B} = 512\text{ B}$（4 条 128B 缓存行），杜绝了内存事务分裂（Uncoalesced Transaction）。
2. **自动内存紧缩（Storage Compaction）**：虽然 `A_shared` 在逻辑上对应整个 $1024\times 1024$ 矩阵，但 TVM 会根据 `compute_at(A_shared, k0)` 的循环区域自动收缩为仅占 CTA 所需大小的片上数组 `[L, K_b]`。
3. **自动同步屏障插入（`ThreadSync` Pass）**：编译器检测到 `A_shared` 存在跨线程的先写后读（RAW）以及下一轮 `k0` 的先读后写（WAR）依赖，自动在协作搬运之后与下一轮写入之前插入 `__syncthreads()`。

### 3. `cache_write("local")` 与 `vthread` 寄存器分块原理

对比直接用连续内层循环做寄存器分块与引入 **`vthread`（Virtual Thread）** 的差异：

| 寄存器分块策略 | TensorIR 绑定方式 | 每线程负责的 $C$ 坐标分布 | 共享内存 Bank 冲突与硬件效应 |
| :--- | :--- | :--- | :--- |
| 朴素连续分块 (`local` blocking) | `i_l, j_l` 直接展开，不绑 `vthread` | 相邻物理线程负责相邻连续小块，线程内地址间隔为 $1$ | 若 $j$ 轴连续展开，线程 $t$ 读取 $B_{\text{shared}}[k, t \cdot V + v]$ 时步长为 $V$；当 $V$ 为 2 的幂（如 $V=4$）时，线程 $t$ 与 $t+8$ 落入同一 Bank，引发 **4-way / 8-way Bank Conflict** |
| **`vthread` 虚拟线程分块** | `sch.bind(vi_vt, "vthread.y")`<br>`sch.bind(vj_vt, "vthread.x")` | 将一个物理线程逻辑上映射为 $V_y \times V_x$ 个**跨步交错**的虚拟线程，物理线程 `tx` 读取地址间隔为 `block_x` | 相邻物理线程 `tx` 与 `tx+1` 始终访问相邻 Bank（步长为 1），**彻底消除 Shared Memory 32-Bank 冲突**；同时 `vthread` 在编译期完全静态展开为独立寄存器变量，增加独立 FMA 指令流以隐藏流水线延迟（ILP） |

配合 `C_local = sch.cache_write(block_C, 0, "local")` 与 `sch.reverse_compute_at(C_local, j1)`，整个 $C_{\text{local}}$ 数组全部落入线程私有寄存器文件（Register File），仅在 $k$ 轴规约完全结束后一次性将结果写回 Global Memory。

---

## 三、张量化计算块（Tensorized Block）与块化（Blockization）

当目标硬件进一步从通用 SIMT 标量/FMA 核演进到 **Tensor Core / 专用矩阵引擎** 时，单元素粒度的 `T.sblock` 已经无法直接表达硬件指令。TensorIR 通过**张量化块（Tensorized Block）**将计算粒度从单个标量提升到张量子区域。

### 1. 标量块 vs 张量化块的读写语义对比

回顾 `MatmulBlockModule` 的核心结构：

```python
@tvm.script.ir_module
class MatmulBlockModule:
    @T.prim_func
    def main(
        A: T.Buffer((1024, 1024), "float32"),
        B: T.Buffer((1024, 1024), "float32"),
        C: T.Buffer((1024, 1024), "float32"),
    ) -> None:
        T.func_attr({"global_symbol": "main", "tirx.noalias": True})
        for i0, j0, k0 in T.grid(64, 64, 64):
            with T.sblock("tmm-16x16"):
                vi0, vj0, vk0 = T.axis.remap("SSR", [i0, j0, k0])
                with T.init():
                    for i1, j1 in T.grid(16, 16):
                        with T.sblock("tmm_init"):
                            vi1, vj1 = T.axis.remap("SS", [i1, j1])
                            C[vi0 * 16 + vi1, vj0 * 16 + vj1] = T.float32(0)
                
                for i1, j1, k1 in T.grid(16, 16, 16):
                    with T.sblock("tmm"):
                        vi1, vj1, vk1 = T.axis.remap("SSR", [i1, j1, k1])
                        C[vi0 *16 + vi1, vj0 * 16 + vj1] += \
                            A[vi0 * 16 + vi1, vk0 * 16 + vk1] * B[vj0 * 16 + vj1, vk0 * 16 + vk1]
```

查看 `MatmulBlockModule.show()` 自动推导出的外层块读写区域：

```python
with T.sblock("tmm-16x16"):
    T.reads(A[vi0 * 16 : vi0 * 16 + 16, vk0 * 16 : vk0 * 16 + 16], B[vj0 * 16 : vj0 * 16 + 16, vk0 * 16 : vk0 * 16 + 16])
    T.writes(C[vi0 * 16 : vi0 * 16 + 16, vj0 * 16 : vj0 * 16 + 16])
    ...
```

可以看到，与常规标量块仅读写单个坐标 `(vi, vj)` 不同，`tmm-16x16` 声明了整片 $[16, 16]$ 的子区域契约（Buffer Region）。正是这一契约使得两件事成为可能：

1. **外围循环变换与内部实现解耦**：针对 `tmm-16x16` 的外层循环 `i, j, k`，我们可以照常应用 `split` 和 `reorder`（例如 `i0, i1 = sch.split(i, [None, 4]); sch.reorder(i0, j, i1, k)`），从而优化块间 L2 Cache 复用或并行切分，同时**完全不破坏内部 $16\times 16\times 16$ 张量块的原子语义**。
2. **以块为单位的数据搬运与指令替换**：后续的 `cache_read`、`cache_write` 和 `tensorize` 均直接作用在该张量化块的区域契约之上。

### 2. 从标量循环自动构造张量化块：`split` + `reorder` + `blockize`

在实际编译前端（如 PyTorch / Relax 降级到 TensorIR）中，算子最初几乎总是标量形式的 `MatmulModule`（三层 `T.grid(1024, 1024, 1024)` 循环）。TensorIR 提供了 **`sch.blockize(loop)`** 原语，自动将标量循环转换为嵌套张量化块：

```python
sch = tvm.s_tir.Schedule(MatmulModule)
i, j, k = sch.get_loops("matmul")
i, ii = sch.split(i, factors=[None, 16])
j, ji = sch.split(j, factors=[None, 16])
k, ki = sch.split(k, factors=[None, 16])
sch.reorder(i, j, k, ii, ji, ki)
block_mm = sch.blockize(ii)
```

`blockize(ii)` 在 IR 层精确完成了如下形式化重写：

- **切分内外层级**：将循环 `ii` 及其所包含的整个子树（`ii, ji, ki` 及内部标量块 `matmul`）封装为一个新的外层块 `matmul_o`（`block_mm`）。
- **迭代轴重参数化**：原标量块的逻辑坐标满足仿射分解：
  $$
  v_i = 16 \cdot v_{i,o} + v_{i,i}, \quad v_j = 16 \cdot v_{j,o} + v_{j,i}, \quad v_k = 16 \cdot v_{k,o} + v_{k,i}
  $$
  其中 $v_{i,o}, v_{j,o}, v_{k,o} \in [0, 64)$ 绑定为外层块 `matmul_o` 的块轴（`SSR`），而 $v_{i,i}, v_{j,i}, v_{k,i} \in [0, 16)$ 成为内层块轴。
- **自动区域规约（Region Summarization）**：对内层读写下标在 $[0, 16)$ 上求凸包边界，自动生成 `T.reads(A[vi_o*16 : vi_o*16+16, vk_o*16 : vk_o*16+16], ...)` 与 `T.writes(C[vi_o*16 : vi_o*16+16, vj_o*16 : vj_o*16+16])`，同时将 `T.init()` 自动提升到外层规约块上，保持语义完全等价。

---

## 四、专用内存作用域（Special Memory Scope）与数据搬运调度

拥有了 `block_mm` 之后，下一步是将数据显式暂存到专用硬件存储层级。本节通过 `cache_read` 与 `cache_write` 引入了三个自定义作用域：

```python
A_reg = sch.cache_read(block_mm, 0, storage_scope="global.A_reg")
B_reg = sch.cache_read(block_mm, 1, storage_scope="global.B_reg")
sch.compute_at(A_reg, k)
sch.compute_at(B_reg, k)

write_back_block = sch.cache_write(block_mm, 0, storage_scope="global.accumulator")
sch.reverse_compute_at(write_back_block, j)
```

![通过 cache_read 与 cache_write 引入的专用硬件内存数据流](/assets/images/hardware_specialization_abc.png)

### 1. 双段式作用域命名规范：`<thread_scope>.<memory_tag>`

TensorIR 的 `storage_scope` 采用两段结构：

| 作用域字符串 | 线程可见层级（前缀） | 专用硬件存储标签（后缀） | 典型真实硬件对应 |
| :--- | :--- | :--- | :--- |
| `shared` | CTA 内所有线程共享 | 通用片上 SRAM | GPU Shared Memory |
| `local` | 单线程私有 | 通用寄存器/局部栈 | GPU Register File |
| `global.A_reg` / `global.B_reg` | 全局可见（概念抽象） | 专用输入矩阵寄存器文件 | NPU/TPU Matrix Buffer / Scratchpad |
| `global.accumulator` | 全局可见（概念抽象） | 专用高位宽矩阵累加器 | TPU Accumulator / Blackwell TMEM |
| `wmma.matrix_a` / `wmma.accumulator` | Warp 内 32 线程协同持有 | Tensor Core Fragment 寄存器 | NVIDIA Ampere/Hopper WMMA / MMA Fragment |

前缀用于指导编译器分析线程同步（如是否需要 `__syncthreads()` 或是否需要按线程维度切分缓冲区），后缀标签则透传给下游目标后端（CodeGen / StorageRewrite）以分配至特定硬件地址空间或专用寄存器类。

### 2. `compute_at(..., k)` 与 `reverse_compute_at(..., j)` 的拓扑法则

- **输入搬运（`A_reg`, `B_reg`）挂载到 `k` 循环**：`matmul_o` 在每个 `(i, j, k)` 步需要读取新的 $16\times 16$ 切片 `A[i*16:..., k*16:...]` 与 `B[j*16:..., k*16:...]`。将其 `compute_at` 到规约轴 `k` 下，恰好对应 `lnumpy_tmm` 中在 `for k in range(64)` 内部执行两次 `accel_dma_copy`，且缓冲区紧缩为仅占 $(16, 16)$ 的片上容量。
- **输出写回（`write_back_block`）挂载到 `j` 循环**：累加器 `C_global_accumulator` 必须在整个 `k` 轴（全部 64 次乘加）累积完毕后才写回主存 `C`，因此必须用 `reverse_compute_at(write_back_block, j)` 将写回块放到 `k` 循环**之外**、`j` 循环**之内**。同时，规约初始化块将在随后被拆出并同样落于 `j` 循环内、`k` 循环前，从而与 `lnumpy_tmm` 形成逐行同构的循环拓扑！

---

## 五、`TensorIntrin` 注册与 `tensorize` 硬件原语下沉全流程

完成块化与专用内存阶段划分后，IR 中的计算块依然是三层嵌套的标量乘加循环。**张量化（Tensorization）**负责将这个规约计算块替换为原生硬件指令或定制微内核调用。

### 1. 为什么必须先执行 `decompose_reduction(block_mm, k)`？

在调用 `sch.tensorize` 之前，必须先执行：

```python
sch.decompose_reduction(block_mm, k)
```

原因在于：块化生成的 `block_mm` 包含 `with T.init():` 分支（即在 `k == 0` 时将 `C_acc` 清零）与主体累加分支（`C_acc += A_reg @ B_reg.T`）。而专用硬件矩阵乘指令（如 `tmm16`、`wmma.mma.sync`、`mma.sync.aligned`）通常**只执行纯乘加更新**，不包含条件清零分支！

`decompose_reduction(block_mm, k)` 将其等价拆分为两个独立的块：
1. `matmul_o_init`：放置于 `k` 循环之前（`j` 循环之下），专责将 $16\times 16$ 累加器清零（对应 `accel_fill_zero`，如有清零硬件指令也可单独再 `tensorize`）；
2. `matmul_o_update`（即此时的 `block_mm`）：留在 `k` 循环之内，纯粹执行 $C_{\text{acc}} \mathrel{+}= A_{\text{reg}} B_{\text{reg}}^T$，从而与 `tmm16_desc` 的计算图严格同构。

### 2. 逐字段解剖 `TensorIntrin`：描述（`desc`）与实现（`impl`）

```python
@T.prim_func
def tmm16_desc(a: T.handle, b: T.handle, c: T.handle) -> None:
    A = T.match_buffer(a, (16, 16), "float32", offset_factor=16, scope="global.A_reg")
    B = T.match_buffer(b, (16, 16), "float32", offset_factor=16, scope="global.B_reg")
    C = T.match_buffer(c, (16, 16), "float32", offset_factor=16,  scope="global.accumulator")

    with T.sblock("root"):
        T.reads(C[0:16, 0:16], A[0:16, 0:16], B[0:16, 0:16])
        T.writes(C[0:16, 0:16])
        for i, j, k in T.grid(16, 16, 16):
            with T.sblock(""):
                vii, vjj, vkk = T.axis.remap("SSR", [i, j, k])
                C[vii, vjj] = C[vii, vjj] + A[vii, vkk] * B[vjj, vkk]


@T.prim_func
def tmm16_impl(a: T.handle, b: T.handle, c: T.handle) -> None:
    sa = T.int32()
    sb = T.int32()
    sc = T.int32()
    A = T.match_buffer(a, (16, 16), "float32", offset_factor=16, strides=[sa, 1], scope="global.A_reg")
    B = T.match_buffer(b, (16, 16), "float32", offset_factor=16, strides=[sb, 1], scope="global.B_reg")
    C = T.match_buffer(c, (16, 16), "float32", offset_factor=16, strides=[sc, 1], scope="global.accumulator")

    with T.sblock("root"):
        T.reads(C[0:16, 0:16], A[0:16, 0:16], B[0:16, 0:16])
        T.writes(C[0:16, 0:16])
        T.evaluate(
            T.call_extern(
                "tmm16",
                C.access_ptr("w"),
                A.access_ptr("r"),
                B.access_ptr("r"),
                sa,
                sb,
                sc,
                dtype="int32",
            )
        )

tvm.s_tir.TensorIntrin.register("tmm16", tmm16_desc, tmm16_impl)
```

理解 `tmm16_desc` 与 `tmm16_impl` 的四个关键编译器机制：

1. **子图同构匹配（`tmm16_desc`）**：`sch.tensorize(block_mm, "tmm16")` 会把目标块内部的 AST（迭代域、轴类型 `SSR`、表达式 `C = C + A * B`、缓冲区 dtype 与 `scope`）与 `tmm16_desc` 做结构比对。哪怕 `scope` 不匹配（例如漏做 `cache_read("global.A_reg")`），匹配都会立即报错拒绝，保证硬件指令只能在合法的专用内存上发射。
2. **符号步长与切片兼容（`strides=[sa, 1]`）**：当外部缓冲区是一个更大的 2D 数组，或者在 Shared Memory 中添加了 Padding（如步长从 16 变为 24 以消除 Bank Conflict）时，子区域的逻辑形状虽为 `(16, 16)`，但其行步长（leading dimension）并不一定等于 16。声明符号变量 `sa = T.int32()` 并在 `T.match_buffer` 中写 `strides=[sa, 1]`，让编译器在匹配时自动将源缓冲区的真实行步长绑定并传入 `sa, sb, sc`。
3. **对齐约束（`offset_factor=16`）**：告知编译器子区域起始偏移 `elem_offset` 必须能被 16 整除（满足 SIMD / DMA / Tensor Core 对齐要求），同时保留 `elem_offset` 字段使 `access_ptr` 能准确算出子块首地址。
4. **裸指针与读写掩码（`access_ptr("r" / "w")`）**：`A.access_ptr("r")` 生成指向当前 $16\times 16$ 子块首元素的基址指针（等价于 `A.data + A.elem_offset`），并附带只读（`"r"`）或写（`"w"`）访问属性供后续别名分析与依赖检查使用。

### 3. `sch.tensorize` 内部 4 步 Lowering 与真实 GPU 硬件原语映射

```text
[Step 1: 结构匹配]  比对 block_mm 内部 AST 与 tmm16_desc（形状、dtype、scope、计算表达式）
        │
[Step 2: 区域绑定]  将外层缓冲区切片 A_reg[0:16, 0:16] 等通过 T.match_buffer 绑定至局部句柄，
        │           并提取动态/静态行步长 sa, sb, sc 及起始偏移 elem_offset
        ▼
[Step 3: 代码替换]  销毁 block_mm 内部三层标量循环，替换为 tmm16_impl 块体（T.call_extern）
        │
[Step 4: 目标下沉]  LLVM/NVPTX CodeGen：
                    ├─ CPU/微内核模式：通过 pragma_import_llvm 将 extern "C" C/ASM 代码内联进模块
                    └─ GPU Tensor Core 模式：直接发射 PTX 硬件原语（见下表）
```

下表总结了本节概念性 `tmm16` 机制如何一一对应到现代 NVIDIA GPU 的 Tensor Core 编译流水线中：

| 本节概念抽象 | NVIDIA Volta/Turing (`wmma`) | NVIDIA Ampere/Hopper (`mma`) | NVIDIA Blackwell (`tcgen05`) |
| :--- | :--- | :--- | :--- |
| `global.A_reg` / `global.B_reg` | `wmma.matrix_a` / `wmma.matrix_b`（Warp 寄存器 Fragment） | `shared.dyn` $\to$ `local`（经 `ldmatrix.sync` 加载） | `shared`（SMEM Descriptor，经 TMA 异步加载） |
| `global.accumulator` | `wmma.accumulator`（Warp 寄存器） | `local`（Warp 分布式寄存器） | 专用片上 Tensor Memory（`TMEM`） |
| `accel_dma_copy` | `T.tvm_load_matrix_sync` | `cp.async` + `ldmatrix.sync.aligned.x4` | `cp.async.bulk.tensor`（TMA 多维异步引擎） |
| `T.call_extern("tmm16", ...)` | `T.tvm_mma_sync`（`wmma.mma.sync`） | `T.ptx_mma`（`mma.sync.aligned.m16n8k16`） | `tcgen05.mma.cta_group::1/2` |

### 4. 进阶延伸：专用内存布局约束与线程层级交互

原文在讨论部分指出了通往生产级 Tensor Core / NPU 内核的两道关键进阶课题：

- **专用内存布局约束（Layout Constraints）**：真实硬件矩阵单元对操作数在片上存储中的物理排布有严格要求——例如 GPU Tensor Core 的 `ldmatrix` / `wgmma` 要求 Shared Memory 采用 128B / 64B **XOR Swizzle 布局**以规避 32-Bank 冲突，而累加器寄存器中每个线程所持有的矩阵坐标也不是简单的连续切块，而是遵循固定的交错映射（如 `m16n8k16` 中每线程持有 4 个分散在两行两列中的元素）。在 TensorIR 中，这通过 `sch.transform_layout(block, buffer, index_map)` 在调度阶段无损重写缓冲区逻辑到物理地址的映射函数来解决。
- **与线程层级结构的交互（Thread Hierarchy Interaction）**：在 CPU 微内核或单核 NPU 上，一条 `tmm16` 指令由单个控制流发射；而在 GPU 上，一条 `mma.sync` 指令必须由 **一个 Warp 内的 32 条物理线程（`threadIdx.x ∈ [0, 32)`）协同发射**。因此，Warp 级的 `tensorize` 块内部本身包含 `threadIdx.x` 绑定，而外围的 CTA 级共享内存协作搬运则跨越多个 Warp（`threadIdx.y` + `threadIdx.x`），编译器必须同时协调 CTA 级 `__syncthreads()` 与 Warp 级锁步语义。

---

## 六、深度推导与自测思考题

{% details 思考题 1：为什么 A_reg / B_reg 必须 compute_at(..., k)，而 write_back_block 必须 reverse_compute_at(..., j)？如果把 write_back_block 误放到 k 轴下会发生什么？ %}
**核心分析**：

1. **数据生命周期与缓冲大小**：
   - `A_reg` 与 `B_reg` 在 `for k in range(64)` 的每一次迭代中都会读取不同的 $16\times 16$ 切片（依赖 `vk0`）。将它们 `compute_at` 到 `k` 轴下，TVM 会把它们紧缩为 $(16, 16)$ 大小，每次迭代加载新切片覆盖复用同一片片上空间。
   - `C_global_accumulator`（`write_back_block` 的读入源）在 `k = 0..63` 的整个规约过程中持续累加同一个输出子块 $C[i\cdot 16 : i\cdot 16+16, j\cdot 16 : j\cdot 16+16]$（不依赖 `k`）。只有等 `k` 循环全部结束，`C_global_accumulator` 中才存有最终和。
2. **若误将 `write_back_block` 放到 `k` 轴之下**：
   - **性能灾难**：每执行一次 `k` 步就会把当前部分和通过 DMA 写回 DRAM 一次，导致 $C$ 的主存写流量暴增 **$64\times$**，彻底丧失片上累加器的带宽红利。
   - **语义合法性检查**：在 TensorIR 的 `reverse_compute_at` 调度原语中，实际上会直接**禁止**将消费规约输出的写回块移入规约循环 `k` 之内（因为规约块在 `k` 轴迭代完成前输出尚未完备，违反数据依赖完整性），编译器会直接抛出 `ScheduleError`。
{% enddetails %}

{% details 思考题 2：在 GPU 矩阵乘中（N = 1024, FP32），当 Block Tile L = 32、VThread V = 4 时，定量计算 GMEM 流量、SMEM 占用与寄存器需求；若盲目将 L 增大至 64，为何有时反而性能下降？ %}
**定量推导（可对照上方 `mlc-gpu-bind` 交互器验证）**：

1. **当 $N=1024, L=32, V=4$ 时**：
   - **CTA 网格规模**：$(1024/32) \times (1024/32) = 32 \times 32 = 1024$ 个 Block；
   - **每 Block 物理线程数**：$(32/4) \times (32/4) = 8 \times 8 = 64$ 个线程（2 个 Warp）；
   - **每 Block Shared Memory 占用**：$2 \times 32^2 \times 4\text{ B} = 8.0\text{ KB}$（若双缓冲则为 $16\text{ KB}$）；
   - **每线程核心寄存器**：$V^2 + 2V = 16 + 8 = 24$ 个寄存器（外加循环索引与地址计算约 32–40 个寄存器，远低于单线程上限 255）；
   - **总 GMEM 读取量**：$1024\text{ CTA} \times (2 \times 32 \times 1024 \times 4\text{ B}) = 256\text{ MB}$，相比朴素实现（$1024^2 \times 2 \times 1024 \times 4\text{ B} = 8\text{ GB}$）**精准减少 $32\times$**；SMEM 到寄存器再复用 **$4\times$**。
2. **为何盲目增大 $L=64$（且 $V$ 增大至 $8$）可能导致性能下降？**
   - **Shared Memory 容量瓶颈**：当 $L=64$ 时，单缓冲 `SMEM/Block` 飙升至 $2 \times 64^2 \times 4\text{ B} = 32\text{ KB}$（双缓冲即 $64\text{ KB}$），每个 SM 同时能驻留的活跃 Block 数急剧减少。
   - **寄存器溢出（Register Spilling）**：若同时增大 $V=8$，仅 `C_local` 与切片就需要 $8^2 + 2\times 8 = 80$ 个寄存器；一旦超过 SM 的寄存器文件划分阈值（或编译器估算超过单线程限制），多余寄存器将被溢出到片外 Local Memory（实际位于 L1/DRAM），延迟从 1 周期恶化到数百周期。
   - **Grid 并行度不足**：当 $N=1024, L=64$ 时，全网仅剩 $16 \times 16 = 256$ 个 CTA；在拥有 108–132 个 SM（如 A100/H100）的 GPU 上，尾波效应（Wave Quantization）会导致大量 SM 在最后一轮闲置。
{% enddetails %}

{% details 思考题 3：在 tmm16_impl 中为何必须声明符号步长 sa, sb, sc 和 offset_factor=16？如果要将硬件原语改为标准非转置矩阵乘 C += A @ B，tmm16_desc 与微内核应如何修改？ %}
**机制解析**：

1. **符号步长 `sa, sb, sc` 的作用**：
   - 在通用调度中，传入 `tmm16` 的 $(16, 16)$ 逻辑子块往往源自一个更大的二维缓冲区切片（例如未做 `cache_read` 时直接从 $1024\times 1024$ 矩阵切片，行步长为 1024；或者在共享内存中为了消除 Bank Conflict 做了行填充 Padding，行步长为 `16 + 8 = 24`）。
   - 如果 `tmm16_impl` 写死了连续步长 `[16, 1]`，那么只要外部缓冲区的真实行步长不是 16，匹配就会失败或寻址错位。使用符号变量 `strides=[sa, 1]` 后，TVM 会在 `tensorize` 匹配阶段自动提取实际行跨度并作为实参传递给 `tmm16(cc, aa, bb, sa, sb, sc)`。
2. **`offset_factor=16` 的作用**：
   - TVM 的 `T.match_buffer` 默认 `offset_factor=0`（即假设 `elem_offset == 0`，不允许非零基址偏移）。对于被 `blockize` 切出的任意块起始位置 `(vi0 * 16, vj0 * 16)`，其线性偏移非零且是 16 的倍数。设置 `offset_factor=16` 一方面启用 `elem_offset` 字段使 `access_ptr` 正确加上基址偏移，另一方面向后端断言指针满足 16 元素（64 字节）对齐约束。
3. **适配标准 `C += A @ B` 的修改**：
   - 在 `tmm16_desc` 中，将计算行改为：
     `C[vii, vjj] = C[vii, vjj] + A[vii, vkk] * B[vkk, vjj]`
   - 在对应的 `extern "C"` 微内核 `tmm16` 中，将 `bb[j * stride_b + k]` 修改为 `bb[k * stride_b + j]`，即可与非转置标量 `MatmulModule` 匹配并保持数值一致。
{% enddetails %}

---

## 本节小结

- **专用化演进**：硬件算力正从标量/SIMD 加速向二维张量块指令（Tensor Core / NPU）集中，核心收益源于极高的片上计算访存比与累加器写回压缩。
- **GPU 分级存储调度**：通过 `cache_read("shared")` + Cooperative Fetching 缩减 $L\times$ 全局内存带宽压力，再通过 `cache_write("local")` + `vthread` 寄存器分块实现 $V\times$ 共享内存复用并消除 32-Bank 冲突。
- **张量化编译流水线**：`split` + `reorder` + `blockize`（构造张量化块） $\to$ `cache_read` / `cache_write`（引入专用内存作用域） $\to$ `decompose_reduction`（分离初始化与纯更新） $\to$ `TensorIntrin.register` + `tensorize`（匹配并下沉至硬件指令或 `pragma_import_llvm` 微内核）。
