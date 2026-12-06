本精学版沿着 **TensorIR 抽象定义 → `Schedule` 增量等价变换 → 硬件级缓存行与寄存器局部性定量推导 → 编译评测与多路径构建** 四条主线，完整覆盖 `mm_relu` 实战案例的全部核心原语与底层编译机理，帮助你建立从循环结构到 CPU 多级缓存、SIMD 向量单元及多线程并行的端到端硬件直觉。

<div class="callout" markdown="1">
**前置环境准备**：本节所有 TVMScript 与 `tvm.s_tir.Schedule` 代码基于 MLC 课程预编译的 Apache TVM 发行版：

```bash
python -m pip install --pre -U -f https://mlc.ai/wheels mlc-ai-nightly-cpu
```
</div>

## 一、从高层计算到张量程序抽象：为什么要穿透“黑盒”？

![线性层与 ReLU 激活的张量函数变换](/assets/images/tensor_func_linear_relu.png)

机器学习编译（MLC）的核心命题只有两个：**用什么抽象表示张量函数**，以及**在张量函数之间施加哪些等价变换**。以神经网络中最典型的融合算子——带 ReLU 激活的矩阵乘法 `mm_relu`（输入 $A, B \in \mathbb{R}^{128 \times 128}$，数据类型 `float32`）为例，其数学定义为：

$$
Y_{i, j} = \sum_{k=0}^{127} A_{i, k} \times B_{k, j}, \qquad C_{i, j} = \mathrm{relu}(Y_{i, j}) = \max(Y_{i, j}, 0)
$$

在高层 NumPy 中，一行 `c_mm_relu = np.maximum(a_np @ b_np, 0)` 即可完成计算，但它把内存分配、循环次序、分块策略、SIMD 向量化与多线程调度全部隐藏在了 OpenBLAS 与 C 扩展的黑盒之后。为了暴露底层执行语义，我们首先采用**底层 NumPy（low-level NumPy）**风格——显式分配中间缓冲区 `Y = np.empty(...)` 并展开所有循环：

```python
import numpy as np

dtype = "float32"
a_np = np.random.rand(128, 128).astype(dtype)
b_np = np.random.rand(128, 128).astype(dtype)
c_mm_relu = np.maximum(a_np @ b_np, 0)

def lnumpy_mm_relu(A: np.ndarray, B: np.ndarray, C: np.ndarray):
    Y = np.empty((128, 128), dtype="float32")
    for i in range(128):
        for j in range(128):
            for k in range(128):
                if k == 0:
                    Y[i, j] = 0
                Y[i, j] = Y[i, j] + A[i, k] * B[k, j]
    for i in range(128):
        for j in range(128):
            C[i, j] = max(Y[i, j], 0)

c_np = np.empty((128, 128), dtype=dtype)
lnumpy_mm_relu(a_np, b_np, c_np)
np.testing.assert_allclose(c_mm_relu, c_np, rtol=1e-5)
```

这段参考代码提炼出了任何真实硬件算子内核都具备的三个基本构件：**多维缓冲区（Buffer）**、**多维循环嵌套（Loops）**与**循环体计算语句（Compute Statements）**。

## 二、TensorIR 语法全景与 Block 自包含性原理

TensorIR 是 Apache TVM 中描述元张量函数（`PrimFunc`）的中间表示，通过嵌入在 Python AST 中的领域方言 **TVMScript** 书写与检视。下面给出与 `lnumpy_mm_relu` 等价的完整 TensorIR 模块 `MyModule`：

```python
import tvm
from tvm.ir.module import IRModule
from tvm.script import tirx as T

@tvm.script.ir_module
class MyModule:
    @T.prim_func
    def mm_relu(A: T.Buffer((128, 128), "float32"),
                B: T.Buffer((128, 128), "float32"),
                C: T.Buffer((128, 128), "float32")):
        T.func_attr({"global_symbol": "mm_relu", "tirx.noalias": True})
        Y = T.alloc_buffer((128, 128), dtype="float32")
        for i, j, k in T.grid(128, 128, 128):
            with T.sblock("Y"):
                vi = T.axis.spatial(128, i)
                vj = T.axis.spatial(128, j)
                vk = T.axis.reduce(128, k)
                with T.init():
                    Y[vi, vj] = T.float32(0)
                Y[vi, vj] = Y[vi, vj] + A[vi, vk] * B[vk, vj]
        for i, j in T.grid(128, 128):
            with T.sblock("C"):
                vi = T.axis.spatial(128, i)
                vj = T.axis.spatial(128, j)
                C[vi, vj] = T.max(Y[vi, vj], T.float32(0))
```

![TensorIR 与低层 NumPy 实现元素一一对照](/assets/images/tensor_func_and_numpy.png)

### 2.1 核心构件逐项解剖

| 语法元素 | TensorIR 写法 | 底层 NumPy 对应 | 编译期关键语义与工程价值 |
| --- | --- | --- | --- |
| **模块与函数装饰器** | `@tvm.script.ir_module` / `@T.prim_func` | Python 函数定义 | 构造 `IRModule` 容器与 `PrimFunc` 节点；单个 `IRModule` 可容纳多个函数（如 `mm` + `relu`） |
| **函数属性** | `T.func_attr({"global_symbol": "mm_relu", "tirx.noalias": True})` | 无 | `global_symbol` 指定导出符号名；`tirx.noalias=True` 保证参数缓冲区内存互不重叠，消除指针别名检查、解锁激进重排与 SIMD 向量化 |
| **缓冲区声明与分配** | `A: T.Buffer((128, 128), "float32")`、`Y = T.alloc_buffer(...)` | `np.ndarray`、`np.empty(...)` | 携带静态形状与数据类型，供代码生成器执行常量折叠、静态地址偏移计算与栈/片上内存规划 |
| **嵌套循环语法糖** | `for i, j, k in T.grid(128, 128, 128):` | 三层嵌套 `for ... in range(128):` | 紧凑表达完美循环嵌套，等价于三层串行循环 |
| **计算块与初始化块** | `with T.sblock("Y"):` + `with T.init():` | `if k == 0: Y[i, j] = 0` | 将规约初始化与更新统一封装为单一原子调度单元，便于循环拆排时自动保持初始化与累加同步 |
| **块轴绑定与属性** | `vi = T.axis.spatial(128, i)` / `vk = T.axis.reduce(128, k)` | `vi, vj, vk = i, j, k` | 显式声明迭代空间范围（`128`）、映射表达式（`i`）与依赖属性（`spatial` / `reduce`） |

### 2.2 为什么 `T.sblock` 的块轴属性是安全调度的基石？

![TensorIR 计算块（Block）轴属性与读写区域关系](/assets/images/tensor_ir_block_axis.png)

在通用 C/Python 循环里，编译器必须做复杂且脆弱的多面体依赖分析（Polyhedral Dependence Analysis）才能判断两层循环能否交换或并行。TensorIR 通过在 `T.sblock` 中显式标注块轴签名 `[block_axis] = T.axis.[axis_type]([axis_range], [mapped_value])`，将依赖信息直接编码进 IR 结构中：

1. **空间轴（`spatial` 轴，`S`）**：如 `vi`、`vj`。固定任意一对 $(v_i, v_j)$，计算块写入的输出元素 `Y[vi, vj]` 与所有其他 $(v_i', v_j') \neq (v_i, v_j)$ 的计算**不存在写后写（WAW）或读后写（WAR）竞争**。因此，空间轴天然满足**无条件可交换性**与**无锁并行性**。
2. **规约轴（`reduce` 轴，`R`）**：如 `vk`。同一输出元素 `Y[vi, vj]` 在 `vk = 0..127` 上被反复读改写（Read-Modify-Write），存在循环携带数据依赖（Loop-Carried Dependence）。因此，规约轴不能直接做普通线程并行，必须依赖加法结合律配合归约分解或局部缓冲（`rfactor` / 原子加）。
3. **块级自包含性与越界静态验证**：块轴中声明的 `axis_range`（例如 `128`）定义了该块独立于外层循环的完整迭代定义域。一旦外层循环范围与块轴需求不匹配（例如外层写成 `for i in range(127):` 而块内要求 `T.axis.spatial(128, i)`），TVM 静态验证器会立即捕获迭代域不匹配错误，防止隐蔽的静默数值错误。

### 2.3 语法糖 `T.axis.remap` 与多函数 `IRModule`

当块轴与外层循环变量呈一对一直接映射时，可用 `T.axis.remap` 将多行轴声明压缩为一行：

```python
@tvm.script.ir_module
class MyModuleWithAxisRemapSugar:
    @T.prim_func
    def mm_relu(A: T.Buffer((128, 128), "float32"),
                B: T.Buffer((128, 128), "float32"),
                C: T.Buffer((128, 128), "float32")):
        T.func_attr({"global_symbol": "mm_relu", "tirx.noalias": True})
        Y = T.alloc_buffer((128, 128), dtype="float32")
        for i, j, k in T.grid(128, 128, 128):
            with T.sblock("Y"):
                vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                with T.init():
                    Y[vi, vj] = T.float32(0)
                Y[vi, vj] = Y[vi, vj] + A[vi, vk] * B[vk, vj]
        for i, j in T.grid(128, 128):
            with T.sblock("C"):
                vi, vj = T.axis.remap("SS", [i, j])
                C[vi, vj] = T.max(Y[vi, vj], T.float32(0))
```

此外，一个 `IRModule` 不仅能容纳单个融合函数，也可以同时管理多个独立的元张量函数（例如拆分后的 `mm` 与 `relu`），通过 `type(MyModule)`（`IRModule`）和 `type(MyModule["mm_relu"])`（`PrimFunc`）按符号名索引访问：

```python
@tvm.script.ir_module
class MyModuleWithTwoFunctions:
    @T.prim_func
    def mm(A: T.Buffer((128, 128), "float32"),
           B: T.Buffer((128, 128), "float32"),
           Y: T.Buffer((128, 128), "float32")):
        T.func_attr({"global_symbol": "mm", "tirx.noalias": True})
        for i, j, k in T.grid(128, 128, 128):
            with T.sblock("Y"):
                vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                with T.init():
                    Y[vi, vj] = T.float32(0)
                Y[vi, vj] = Y[vi, vj] + A[vi, vk] * B[vk, vj]

    @T.prim_func
    def relu(A: T.Buffer((128, 128), "float32"),
             B: T.Buffer((128, 128), "float32")):
        T.func_attr({"global_symbol": "relu", "tirx.noalias": True})
        for i, j in T.grid(128, 128):
            with T.sblock("B"):
                vi, vj = T.axis.remap("SS", [i, j])
                B[vi, vj] = T.max(A[vi, vj], T.float32(0))
```

## 三、交互实验室：`tvm.s_tir.Schedule` 增量变换全景演练

在下方交互模拟器中，你可以逐阶切换 **朴素循环 → `split + reorder` → `decompose_reduction` → `parallel + vectorize`** 四个演化阶段，直观对比代码结构与端到端耗时加速比：

<div data-widget="mlc-schedule-sim"></div>

### 3.1 从 `MyModule` 到 `v2` 与 `v3` 的逐步 Schedule 变换

在 TensorIR 中，我们无需像传统开发那样手动复制改写 `lnumpy_mm_relu_v2` 和 `lnumpy_mm_relu_v3`，而是借助过程式调度对象 `sch = tvm.s_tir.Schedule(MyModuleWithAxisRemapSugar)` 施加一系列语义保持的原子变换：

```python
sch = tvm.s_tir.Schedule(MyModuleWithAxisRemapSugar)
block_Y = sch.get_sblock("Y", func_name="mm_relu")
i, j, k = sch.get_loops(block_Y)

# 阶段 1：将 j 拆分为 (j0=32, j1=4)，再将 k 提到 j1 外层 -> 等价于 lnumpy_mm_relu_v2
j0, j1 = sch.split(j, factors=[None, 4])
sch.reorder(j0, k, j1)

# 阶段 2：将消费者块 C 移入生产者块 Y 的 j0 循环内部（局部性融合）
block_C = sch.get_sblock("C", "mm_relu")
sch.reverse_compute_at(block_C, j0)

# 阶段 3：在规约循环 k 处将 Y 的初始化与累加更新拆分为两个独立 Block -> 等价于 lnumpy_mm_relu_v3
sch.decompose_reduction(block_Y, k)
```

<div class="callout" markdown="1">
**工程细节提醒（Stateful In-Place API）**：`tvm.s_tir.Schedule` 的每次原语调用都会原地更新 `sch.mod` 中的 AST 节点并令旧循环句柄失效。若在交互式 Notebook 中对已拆分过的 `j` 重复执行 `sch.split(j, ...)`，将抛出循环变量不存在异常，需重新初始化 `sch` 从头执行。
</div>

经过上述四条原语变换后，`sch.mod` 的底层控制流等价于如下三段式微块流水代码（即原文中的 `lnumpy_mm_relu_v3`）：

```python
def lnumpy_mm_relu_v3(A: np.ndarray, B: np.ndarray, C: np.ndarray):
    Y = np.empty((128, 128), dtype="float32")
    for i in range(128):
        for j0 in range(32):
            # 1. Y_init：清空长度 f=4 的连续微块
            for j1 in range(4):
                j = j0 * 4 + j1
                Y[i, j] = 0
            # 2. Y_update：沿 k 规约累加，内层 j1 连续访问 B 与 Y
            for k in range(128):
                for j1 in range(4):
                    j = j0 * 4 + j1
                    Y[i, j] = Y[i, j] + A[i, k] * B[k, j]
            # 3. C：趁 Y[i, j0*4 : j0*4+4] 仍热驻 L1/寄存器，立刻计算 ReLU
            for j1 in range(4):
                j = j0 * 4 + j1
                C[i, j] = max(Y[i, j], 0)
```

### 3.2 五大核心调度原语语义与依赖约束对照表

| 调度原语 | 输入与变换动作 | 合法性前提（Block 轴依赖约束） | 底层代码生成直接效应 |
| --- | --- | --- | --- |
| `sch.split(j, factors=[None, f])` | 将单层循环 $j \in [0, N)$ 拆为外层 $j_0 \in [0, \lceil N/f \rceil)$ 与内层 $j_1 \in [0, f)$，满足 $j = j_0 \cdot f + j_1$ | 任意单循环（若 $f \nmid N$ 自动插入边界保护谓词 `where`） | 构造长度受控的微块维度，为重排与向量化建立载体 |
| `sch.reorder(j0, k, j1)` | 调整完美嵌套循环的次序 | 仅涉及规约/空间轴的仿射重排，且不破坏块内写入顺序语义 | 改变最内层访存步长，将跨步列访问转化为连续行访问 |
| `sch.reverse_compute_at(block_C, j0)` | 将消费者块 `C` 下沉并内嵌至生产者循环 `j0` 的迭代体内 | `C` 所读取的 `Y` 切片在当前 `j0` 迭代结束时已完全就绪（所有 `k` 归约已完成） | 压缩中间缓冲区 `Y` 的活跃工作集，大幅提升时间局部性 |
| `sch.decompose_reduction(block_Y, k)` | 在规约循环 `k` 之前拆出独立初始化块 `Y_init`，原块变为纯累加更新块 `Y_update` | `block_Y` 具有 `T.init()`，且 `k` 位于所有初始化循环之外 | 消除最内层 `if k == 0` 分支判断，生成纯净的 FMA 累加循环 |
| `sch.parallel(i)` / `sch.vectorize(j1)` | 将外层循环映射为线程池并行；将最内层定长循环映射为硬件 SIMD 向量指令 | 必须作用于 `spatial` 轴（或已解耦的独立子块），且 `vectorize` 轴需无跨迭代数据依赖 | 释放多核吞吐（$\le P\times$）与单核 SIMD 宽发射（AVX2 $8\times$ / AVX-512 $16\times$） |

## 四、硬件级缓存行局部性（Cache-Line Locality）数学推导

为什么仅仅交换了几层循环顺序、把 `C` 挪进 `j0`、再叠加 `parallel` 与 `vectorize`，性能就能从基准实现提升数倍乃至数十倍？答案深藏在现代 CPU 的多级存储层次与硬件微架构之中。

![现代计算机体系结构中的多级存储层次](/assets/images/cpu_arch.png)

设定常见现代 x86-64 CPU 硬件参数如下：
- **缓存行大小（Cache Line Size）**：$L = 64\text{ Bytes} = 16 \text{ 个 } \texttt{float32}$ 元素（每个 `float32` 占 $4\text{ B}$）。
- **典型 L1 数据缓存（L1D）容量**：$32\text{ KB} \sim 48\text{ KB}$（访问延迟 $\approx 4 \sim 5$ cycles）；L2 缓存 $256\text{ KB} \sim 1\text{ MB}$（$\approx 12 \sim 14$ cycles）；主存 DRAM（$\approx 200$ cycles）。
- **矩阵尺寸与存储布局**：$A, B, Y, C \in \mathbb{R}^{128 \times 128}$ 均采用 **C 语言行主序（Row-Major）**连续存储，单矩阵体积为：

$$
\text{Size}(M) = 128 \times 128 \times 4\text{ B} = 65{,}536\text{ B} = 64\text{ KB}
$$

注意一个极为关键的巧合：**单个矩阵 $B$ 或 $Y$ 的大小恰好是 $64\text{ KB}$，刚好超出单核 $32\text{ KB} \sim 48\text{ KB}$ 的 L1D 容量！** 元素 $B[k, j]$ 的线性字节地址为：

$$
\mathrm{addr}(B[k, j]) = \mathrm{base}_B + 4 \cdot (128 k + j)
$$

### 4.1 朴素循环 `(i, j, k)` 的缓存行灾难

在原始 `MyModule` 中，最内层循环变量是 $k$（固定 $i, j$，让 $k = 0, 1, \dots, 127$）。观察三个缓冲区的相邻迭代地址步长（Stride）：

- `Y[i, j]`：步长 $\Delta \mathrm{addr}_Y = 0$（标量累加器可常驻寄存器，最优）。
- `A[i, k]`：步长 $\Delta \mathrm{addr}_A = 4\text{ B}$（Stride-1 连续访问，每 16 次迭代仅触发 1 次缓存行加载，缓存行利用率 $100\%$）。
- `B[k, j]`：相邻两次迭代 $k \to k+1$ 的地址步长为：

$$
\Delta \mathrm{addr}_B = \mathrm{addr}(B[k+1, j]) - \mathrm{addr}(B[k, j]) = 128 \times 4\text{ B} = 512\text{ B} = 8 \text{ 条缓存行}
$$

这意味着每读取 1 个 4 字节的 `B[k, j]`，硬件被迫从 L2/主存拉取整条 64 B 缓存行（16 个 `float32`），但当前内层循环只消费了其中 **1 个元素**，其余 15 个元素完全闲置：

$$
\text{Cache-Line 有效利用率}_{\text{naive}}(B) = \frac{4\text{ B}}{64\text{ B}} = \frac{1}{16} = 6.25\%
$$

更致命的是，内层 $k$ 扫完一轮 $128$ 步会触碰 $128$ 条互不相邻的缓存行，在地址空间上横跨整整 $64\text{ KB}$。当外层 $j$ 推进到 $j+1$ 时，由于 L1D 容量仅为 $32\text{ KB} \sim 48\text{ KB}$（且 512 B 是 2 的高次幂，极易在同一组 Cache Set 内引发 **Set Conflict Miss 冲突抖动**），上一轮载入 `B[0, j+1]` 的缓存行大概率已被驱逐出 L1D！因此整个矩阵乘对 $B$ 产生的有效缓存行加载次数高达最坏情况：

$$
N_{\text{CL, naive}}(B) \approx 128 \times 128 \times 128 = 2{,}097{,}152 \text{ 次缓存行请求}
$$

### 4.2 `split(j, [None, f])` + `reorder(j0, k, j1)` 的空间局部性与寄存器复用增益

![张量函数循环重排后的局部性访存轨迹可视化](/assets/images/tensor_func_loop_order.png)

施加 `split` 与 `reorder` 后，最内层循环变为 `j1 = 0..f-1`（固定 $i, j_0, k$），外层为 `k = 0..127`。让我们用内存布局示意对比两种最内层访问轨迹（以 $f=8$ 为例）：

```text
[1] 朴素循环 (内层沿 k 步进): 访问 B[k, j] 每次跳跃 512 B (8 条 Cache Line)
Row k=0: [ B[0,0] | ... 15 个闲置 fp32 ... ]  <-- 载入 64B，仅用 4B (6.25%)
Row k=1: [ B[1,0] | ... 15 个闲置 fp32 ... ]  <-- 跨 512B，再次 Cache Miss!
Row k=2: [ B[2,0] | ... 15 个闲置 fp32 ... ]  <-- 512B 步长极易触发 L1 Set 冲突!

[2] split + reorder (内层沿 j1 步进, f=8): 访问 B[k, j0*8 + j1] 步长仅 4 B!
Row k=0: [ B[0,0] B[0,1] ... B[0,7] | B[0,8] ... B[0,15] ] <-- 1 条 64B Cache Line 连续命中 8 次!
           \______ 1 条 256-bit AVX2 向量加载 vmovups ______/
Row k=1: [ B[1,0] B[1,1] ... B[1,7] | B[1,8] ... B[1,15] ] <-- 硬件流预取器顺序预取
```

定量计算该变换带来的**三重局部性红利**：

1. **矩阵 `B` 的缓存行命中率提升 $\min(f, 16)\times$**：内层 `j1` 连续读取 `B[k, j0*f + 0 .. f-1]`，步长降为 $\Delta \mathrm{addr}_B = 4\text{ B}$（Stride-1）。当 $f \le 16$ 且对齐缓存行边界时，连续 $f$ 次读取只需访问 **1 条缓存行**，单次 `k` 循环内的缓存行访问量直接缩减为原来的 $1/f$（当 $f=16$ 时缓存行利用率拉满至 $100\%$，加载次数减少整整 **$16\times$**！）。
2. **矩阵 `A` 的寄存器广播复用率提升 $f\times$**：在 `j1` 整个内层循环中，`A[i, k]` 索引完全不随 `j1` 变化，编译器只需将其从 L1 载入 1 个标量/广播寄存器（例如 `vbroadcastss`），即可复用于全部 $f$ 次乘加运算，对 `A` 的访存次数减少 **$f\times$**。
3. **累加器 `Y[i, j0*f + j1]` 的片上驻留**：在 `k = 0..127` 整轮归约期间，仅需维护 $f$ 个活跃累加器（$4f\text{ B}$）。只要 $f$ 不超过硬件向量寄存器文件容量，这 $f$ 个累加器全程锁死在 CPU 物理寄存器中，128 轮规约期间**零内存写回**！

### 4.3 `reverse_compute_at(block_C, j0)` 的时间局部性收益

对比融合前后中间矩阵 `Y` 的生命周期与内存流量：
- **融合前**：两个独立的顶级循环。第一阶段写满整个 $64\text{ KB}$ 的 `Y`（超出 L1D，早期行已被挤出至 L2）；第二阶段再从头扫描读取全部 $64\text{ KB}$ 的 `Y` 来计算 ReLU。额外产生 $64\text{ KB (写)} + 64\text{ KB (读)} = 128\text{ KB}$ 的 L1/L2 级联数据搬运。
- **融合后（`reverse_compute_at(block_C, j0)`）**：`C` 的计算紧跟在 `k` 归约完成之后、仍在同一层 `j0` 迭代内执行。此时 `Y[i, j0*f : j0*f+f]` 的活跃工作集大小从 **$64\text{ KB}$ 骤降为 $4f\text{ B}$**（例如 $f=8$ 时仅 $32\text{ B}$，不到半条缓存行，甚至直接位于寄存器中），ReLU 在不触发任何 L2 访存的情况下即时消费 `Y` 并写回 `C`，显著削减内存带宽开销。

### 4.4 `decompose_reduction(block_Y, k)` 的分支消除效应

在未分解的归约循环体中，逻辑上等价于每次内层迭代都附带条件判断 `if k == 0: Y[...] = 0`。对于 $128^3 = 2{,}097{,}152$ 次总乘加操作，若将其留在内层循环中会引入分支判断指令并阻断最内层循环的纯 SIMD 规约模式。调用 `decompose_reduction(block_Y, k)` 后：
- `Y_init` 成为不含任何分支的纯零填充循环（可直接编译为 `vxorps` 寄存器清零）；
- `Y_update` 成为纯净的 FMA 乘加循环，无条件分支干扰，为后续 LLVM 后端流水线调度与 `vectorize` 扫清一切控制流障碍。

### 4.5 进阶原语：`parallel(i)` 与 `vectorize(j1)` 的硬件映射上限

在 `lnumpy_mm_relu_v3`（已完成 `split` + `reorder` + `reverse_compute_at` + `decompose_reduction`）的基础上，进一步施加交互实验室第 3 步的两条硬件映射原语：

```python
sch.parallel(i)
sch.vectorize(j1)
```

1. **`sch.parallel(i)`（多核并行与零伪共享证明）**：
   - 由于 `vi` 是空间轴，128 行输出相互独立，TVM 运行时线程池可将 $i \in [0, 128)$ 均匀分配到 $P$ 个物理核上并行执行，理论算力上限放大 $P\times$。
   - **零伪共享（Zero False Sharing）校验**：矩阵 `Y` 和 `C` 每行包含 $128$ 个 `float32`，行字节跨度为 $128 \times 4 = 512\text{ B} = 8 \times 64\text{ B}$，恰好是缓存行长度的整数倍！因此不同线程写入相邻行 `C[i, :]` 与 `C[i+1, :]` 时，绝对不会落在同一条 64 B 缓存行内，完全避免多核 MESI 缓存一致性协议的伪共享乒乓效应。
2. **`sch.vectorize(j1)`（SIMD 向量发射与寄存器压力边界）**：
   - 当 $f = 8$（目标 CPU 支持 256-bit AVX2）时，最内层 8 次标量乘加被编译为单组向量指令序列：
     - `vbroadcastss ymm1, dword ptr [A + ...]`（将标量 `A[i, k]` 广播到 8 通道向量寄存器）
     - `vmovups ymm2, ymmword ptr [B + ...]`（单周期连续载入 8 个相邻 `B[k, j0*8 + 0..7]`）
     - `vfmadd231ps ymm0, ymm1, ymm2`（单条 FMA 指令完成 8 次乘加 = 16 FLOPs！）
   - 这同时印证了开头 `T.func_attr({"tirx.noalias": True})` 的工程价值：因为编译器已知 `A`、`B`、`Y`、`C` 内存无重叠，所以无需生成保守的指针重叠检测分支，直接生成最高吞吐的向量指令。

## 五、编译、运行与 `jfactor` 调参实战剖析

完成 Schedule 变换后，通过 `tvm.compile` 将 `IRModule` 降级为 LLVM 机器码（`runtime.Module`），利用 `tvm.runtime.tensor` 封装数据并用 `time_evaluator` 执行高精度微基准测试（自动执行预热与多次采样取均值，规避 Python 调用开销抖动）：

```python
rt_lib = tvm.compile(MyModule, target="llvm")
a_nd = tvm.runtime.tensor(a_np)
b_nd = tvm.runtime.tensor(b_np)
c_nd = tvm.runtime.tensor(np.empty((128, 128), dtype="float32"))

func_mm_relu = rt_lib["mm_relu"]
func_mm_relu(a_nd, b_nd, c_nd)
np.testing.assert_allclose(c_mm_relu, c_nd.numpy(), rtol=1e-5)

rt_lib_after = tvm.compile(sch.mod, target="llvm")
rt_lib_after["mm_relu"](a_nd, b_nd, c_nd)
np.testing.assert_allclose(c_mm_relu, c_nd.numpy(), rtol=1e-5)

f_timer_before = rt_lib.mod.time_evaluator("mm_relu", tvm.cpu())
print("Time cost of MyModule %g sec" % f_timer_before(a_nd, b_nd, c_nd).mean)
f_timer_after = rt_lib_after.mod.time_evaluator("mm_relu", tvm.cpu())
print("Time cost of transformed sch.mod %g sec" % f_timer_after(a_nd, b_nd, c_nd).mean)
```

### 5.1 课后习题解析：不同 `jfactor` 为何存在性能最优甜点？

原文给出了参数化变换函数，鼓励测试不同 `jfactor` 对性能的影响：

```python
def transform(mod, jfactor):
    sch = tvm.s_tir.Schedule(mod)
    block_Y = sch.get_sblock("Y", func_name="mm_relu")
    i, j, k = sch.get_loops(block_Y)
    j0, j1 = sch.split(j, factors=[None, jfactor])
    sch.reorder(j0, k, j1)
    block_C = sch.get_sblock("C", "mm_relu")
    sch.reverse_compute_at(block_C, j0)
    return sch.mod

mod_transformed = transform(MyModule, jfactor=8)
rt_lib_transformed = tvm.compile(mod_transformed, "llvm")
f_timer_transformed = rt_lib_transformed.mod.time_evaluator("mm_relu", tvm.cpu())
print("Time cost of transformed mod_transformed %g sec" % f_timer_transformed(a_nd, b_nd, c_nd).mean)
```

随着 `jfactor` 从 $1$ 增大到 $128$，硬件层面发生两股力量的博弈——**缓存行利用率/SIMD 宽度收益** vs **向量寄存器溢出（Register Spilling）惩罚**：

| `jfactor` ($f$) | `B` 的缓存行利用率 | 所需 `Y` 累加器空间 | AVX2 向量寄存器占用（总计 16 个 YMM） | 性能表现与瓶颈诊断 |
| --- | --- | --- | --- | --- |
| $f = 1$ | $1/16 = 6.25\%$ | $4\text{ B}$ | 1 标量寄存器 | 退化为朴素循环，严重 L1 Cache Miss，性能最差 |
| $f = 4$ | $4/16 = 25\%$ | $16\text{ B}$ | 1 个 128-bit XMM | 显著提速，但尚未打满 256-bit AVX2 宽度与 64 B 缓存行 |
| $f = 8$ | $8/16 = 50\%$ | $32\text{ B}$ | 1 个 256-bit YMM | 刚好对齐 1 条 AVX2 向量寄存器；LLVM 自动向量化效率极高 |
| $f = 16$ | $16/16 = 100\%$ | $64\text{ B}$ | 2 个 YMM | 恰好吃满整条 64 B 缓存行（16 个 fp32）且寄存器充裕，通常为单核甜点区 |
| $f = 32 \sim 64$ | $100\%$（跨 2~4 行） | $128 \sim 256\text{ B}$ | 4~8 个 YMM | 寄存器仍可容纳，A 复用率更高，但在低寄存器架构或融合更复杂算子时逼近上限 |
| $f = 128$ | $100\%$（整行 8 条 CL） | $512\text{ B}$ | 需 16 个 YMM（仅累加器即占满全部物理寄存器！） | 加上 `A` 广播与 `B` 加载寄存器必然超出 16 个物理 YMM，触发 **Register Spilling（溢出至栈内存）**，内层循环被迫频繁读写栈上 `Y`，性能回落！ |

## 六、获取 TensorIR 的三条路径与 MLC 工作流范式

在实际工程中，我们并非只能手写 TVMScript。TVM 提供了三种互补的 TensorIR 构造途径：

| 构造路径 | 核心 API / 手段 | 典型适用场景 |
| --- | --- | --- |
| **1. TVMScript 直接编写** | `@tvm.script.ir_module` + `@T.prim_func` | 精细手写底层算子模板、打印/审阅变换中间状态、手工微调后再固化回自动化 Schedule |
| **2. 张量表达式（TE）声明式生成** | `te.placeholder` + `te.reduce_axis` + `te.compute` + `te.create_prim_func` | 从高层数学公式（如 $Y_{ij}=\sum_k A_{ik}B_{kj}$）以纯函数式声明自动生成标准 `PrimFunc` |
| **3. 程序变换自动派生** | 算子融合（将独立 `mm` 与 `relu` 融合为 `mm_relu`）与 Schedule 变换 | 端到端模型编译流水线中自动生成定制化的高性能融合算子 |

以下为途径 2（使用 Tensor Expression 生成与 `MyModule` 等价的 `IRModule`）的完整示例：

```python
from tvm import te
A = te.placeholder((128, 128), "float32", name="A")
B = te.placeholder((128, 128), "float32", name="B")
k = te.reduce_axis((0, 128), "k")
Y = te.compute((128, 128), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name="Y")
C = te.compute((128, 128), lambda i, j: te.max(Y[i, j], 0), name="C")

te_func = te.create_prim_func([A, B, C]).with_attr({"global_symbol": "mm_relu"})
MyModuleFromTE = tvm.IRModule({"mm_relu": te_func})
```

### 传统开发流程 vs MLC 变换驱动流程

![标准软件开发与手动重写变体的流程](/assets/images/standard_process.png)

![基于程序变换的机器学习编译（MLC）流程](/assets/images/mlc_process.png)

将两张流程图并置对比，便能看清机器学习编译的核心生产力跃迁：
- **传统开发模式**：每尝试一种优化思路（分块因子、循环顺序、算子融合、SIMD 展开），都必须手工重写一整份源码再编译验证，组合爆炸导致研发维护成本极高。
- **MLC 范式（Develop → Transform → Build）**：将**“算什么”（数学计算定义）**与**“怎么算”（硬件调度变换）**彻底解耦。开发者既可以凭借领域经验编写高质量初始 IR，又可以通过程序化 `Schedule` 自动探索成百上千种等价实现变体（后续第 4 章的自动调优 MetaSchedule 正是建立在此抽象之上）。

## 七、深度推导与自测思考题

{% details 深度推导 1：为什么可以对空间轴 `i` 直接调用 `sch.parallel(i)`，却不能对规约轴 `k` 直接调用 `sch.parallel(k)`？ %}
**定量依赖分析**：

在计算块 `Y` 中，循环体语句为：

$$
Y[v_i, v_j] \leftarrow Y[v_i, v_j] + A[v_i, v_k] \cdot B[v_k, v_j]
$$

1. **沿空间轴 `i` 并行**：令线程 $t_1$ 处理 $i_1$，线程 $t_2$ 处理 $i_2$（$i_1 \neq i_2$）。线程 $t_1$ 写入的缓冲区地址集合为 $\{Y[i_1, j] \mid 0 \le j < 128\}$，线程 $t_2$ 写入集合为 $\{Y[i_2, j] \mid 0 \le j < 128\}$。两集合交集为空集 $\varnothing$，不存在任何读后写（WAR）、写后读（RAW）或写后写（WAW）数据竞争，且按 64 B 缓存行天然对齐无伪共享。因此 `sch.parallel(i)` 是严格语义等价的。
2. **沿规约轴 `k` 直接并行**：若线程 $t_1$ 执行 $k_1$、线程 $t_2$ 执行 $k_2$（固定同一组 $i, j$），两者将**并发读写同一个内存地址 `Y[i, j]`**！在没有同步原语的情况下，标准的 Load → FMA → Store 序列会发生交错覆盖（Lost Update），导致计算结果随机出错；此外，即使改用浮点原子加（Atomic Add），也会因高并发锁争用和浮点加法非严格结合性导致严重性能退化。
3. **规约轴并行的正确编译策略**：若必须在规约维并行（如 $M, N$ 极小而 $K$ 极大的瘦高矩阵乘），必须使用 TVM 的 **`sch.rfactor`（Reduction Factoring）** 原语：先将 `k` 拆分为 `(k0, k1)`，为每个并行线程分配私有局部累加缓冲区 `Y_rf[i, j, k0]`（把 `k0` 转化为新块的空间轴，消除竞争），最后再新增一个规约块将所有线程的 `Y_rf[i, j, :]` 汇总到 `Y[i, j]`。
{% enddetails %}

{% details 深度推导 2：为什么 `reverse_compute_at(block_C, j0)` 必须把 `block_C` 放在 `j0` 之内，而不能放在 `k` 之内？ %}
**数据流完备性证明**：

计算块 `C` 的语句是 `C[vi, vj] = T.max(Y[vi, vj], 0.0)`，其对 `Y[vi, vj]` 的读取依赖要求 `Y[vi, vj]` 已经完成了全部规约步的累加，即：

$$
Y[v_i, v_j] = \sum_{k=0}^{127} A[v_i, k] \cdot B[k, v_j]
$$

- **若放入 `k` 循环内部**（例如 `k = 0..127` 每次迭代内）：当 $k < 127$ 时，`Y[vi, vj]` 仅仅保存了部分和 $\sum_{t=0}^{k} A[v_i, t] B[t, v_j]$，尚未收敛到最终点积值。此时执行 `C[vi, vj] = max(Y[vi, vj], 0)` 不仅语义非法（会产生中间错误覆盖），而且违背了生产者-消费者依赖关系——TVM Schedule 的依赖验证器会直接拒绝将 `block_C` 移入 `k` 循环之内。
- **放入 `j0` 循环内部（位于 `k` 循环之后）**：当单个 `(i, j0)` 迭代下的内层 `for k in range(128): for j1 in range(f):` 执行完毕时，切片 `Y[i, j0*f : j0*f + f]` 的全部 $128$ 次规约已经彻底完成。此时立刻在同一层 `j0` 内执行 `block_C` 既严格满足数据依赖完备性，又实现了最小活跃工作集（$4f\text{ B}$）的极致时间局部性。
{% enddetails %}

{% details 深度推导 3：对于 $128 \times 128$ 的 `float32` 矩阵乘，对比朴素实现与最优单核 `jfactor=16` 实现的算术强度与缓存行流量 %}
**定量核算**：

1. **总浮点运算量（FLOPs）**：
   - 矩阵乘法：$128 \times 128 \times 128 \times 2 = 4{,}194{,}304 \text{ FLOPs} \approx 4.19 \text{ MFLOPs}$；
   - ReLU 激活：$128 \times 128 = 16{,}384$ 次比较（可忽略，占总运算 $<0.4\%$）。
2. **朴素循环 `(i, j, k)` 的最坏 L1D 缓存行加载流量**：
   - 矩阵 `B` 每次内层 $k$ 访问都跨越 512 B（1 条 64 B 缓存行仅用 4 B），若因 $64\text{ KB} > \text{L1D}$ 全部未命中 L1D，则每次访问从 L2 拉取 64 B，累计 L2→L1 流量高达：
     $$2{,}097{,}152 \times 64\text{ B} = 134{,}217{,}728\text{ B} = 128\text{ MB}$$
   - 此时等效 L2→L1 算术强度骤降至仅 $\frac{4.19\text{ MFLOPs}}{128\text{ MB}} \approx 0.033 \text{ FLOPs/Byte}$，完全卡死在缓存带宽瓶颈上。
3. **变换后（`jfactor = 16` + `reorder` + `reverse_compute_at`）**：
   - `B` 在 `j1 = 0..15` 上连续消费整条 64 B 缓存行，L2→L1 流量直接压缩 **$16\times$** 至 $8\text{ MB}$（若叠加外层 `i` 分块还可以进一步将 $B$ 的 $64\text{ KB}$ 驻留复用，压缩至接近理论下界 $64\text{ KB}$！）。
   - 同时 `Y` 的 $128\text{ KB}$ 读写流量被彻底消除在寄存器/L1 内部，等效算术强度提升超过 **$16\times$**，配合 AVX2/AVX-512 SIMD 向量化与多核 `parallel(i)`，最终实现接近硬件峰值算力的数十倍端到端加速。
{% enddetails %}
