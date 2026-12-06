在深度学习模型编译栈中，计算图决定了算子之间的宏观数据流，而真正决定硬件算力利用率（峰值 FLOPS 与内存带宽逼近程度）的，是单个算子内部的循环调度与指令映射。本节精学指南围绕**元张量函数（Primitive Tensor Function）**与**张量程序抽象（Tensor Program Abstraction）**展开，在完整覆盖原书概念的基础上，进一步展开 **TensorIR `T.block` 的空间轴（`S`）与规约轴（`R`）形式化不变量**以及**读写区域（`T.reads` / `T.writes`）数据依赖分析**，为下一节的矩阵乘实战调度奠定严格的编译器理论基础。

## 一、元张量函数：从黑盒库调用到白盒程序变换

一个完整的神经网络前向推理过程由多个连续的张量计算单元组成。如下图所示，在一个输入形状为 `(1, 3072)` 的两层多层感知机（MLP）中，`linear`、`add`、`relu` 和 `softmax` 中的每一个基本计算步骤，都是一个**元张量函数（Primitive Tensor Function）**。

![元张量函数：模型执行中对应单一计算单元的张量函数](/assets/images/primitive_tensor_func.png)

同一个元张量函数在数学语义上完全等价，但在工程系统中可以采用截然不同的抽象层次来实现。以长度为 `128` 的一维向量加法 `add` 为例：

![同一元张量函数（add）的不同抽象与实现形式](/assets/images/tensor_func_abstractions.png)

| 实现抽象层 | 典型形态 | 优点 | 编译器可变换性与局限 |
| :--- | :--- | :--- | :--- |
| **框架算子库调用** | `torch.add`、`numpy.add` | 开箱即用，底层常由厂商手工调优 | 属于**黑盒函数**：编译器无法穿透函数边界做循环级算子融合（如将 `add` 融进前驱 `linear` 或后继 `relu` 的写回循环） |
| **高级脚本循环** | Python `for i in range(128): c[i] = a[i] + b[i]` | 语义透明、易于原型验证 | 解释器逐迭代动态派发开销巨大，与底层硬件流水线完全隔离 |
| **底层静态代码** | C/C++ 循环 + 手写 SIMD 内联汇编 | 直接操控寄存器、缓存行与向量单元 | 为单一硬件与固定形状**硬编码特化**，跨架构（x86 AVX-512 / ARM NEON / NVIDIA GPU）移植与自动调优成本极高 |
| **张量程序 IR（TensorIR）** | 带有多维缓冲、循环嵌套与显式迭代轴语义的 IR | 兼具白盒可分析性与底层硬件映射能力 | 可由编译器或自动搜索器通过一系列**等价程序变换原语**系统化生成目标特化代码 |

机器学习编译（MLC）的核心价值之一，就是把算子从“不可拆解的黑盒库调用”转化为“可程序化变换的白盒张量程序”，针对特定输入形状（workload）和目标硬件微架构生成高度特化的实现：

![元张量函数之间的等价程序变换](/assets/images/tensor_func_transformation.png)

观察上图 `add` 算子左右两侧的等价变换，我们可以直接写出其中的**索引代数与硬件映射关系**：

- **原始标量循环**：循环变量 $x \in [0, 128)$ 顺序执行 $128$ 次标量 FP32 加法指令（每次处理 $32\text{ bit}$），仅占用单个 CPU 核心的标量 ALU 流水线。
- **索引双射拆分**：将 $x$ 拆分为外层块索引 $x_o \in [0, 32)$ 与内层向量通道索引 $x_i \in [0, 4)$，满足双射恒等式：
  $$x = 4 \cdot x_o + x_i, \quad x_o \in \{0, 1, \dots, 31\},\; x_i \in \{0, 1, 2, 3\}$$
- **硬件并行与向量化映射**：
  1. 内层连续 4 个 `float32` 元素构成的切片 `A[xo*4 : xo*4+4]`（共 $4 \times 32 = 128\text{ bit}$）被打包进一条 SIMD 向量指令 `f32x4.add`（对应 x86 SSE `addps` 或 ARM NEON `fadd v.4s`），指令发射数直接降至原来的 $1/4$；
  2. 外层 `xo` 的 32 次迭代标记为 `parallel for`，可无锁分发至多核 CPU 的多个硬件线程并发执行。

## 二、张量程序抽象的三要素与变换原语

为了在编译器内部统一表达上述“从标量循环到并行向量化代码”的演化过程，我们需要建立**张量程序抽象（Tensor Program Abstraction）**。如下图所示，在 TVM 的 TensorIR（以 TVMScript 语法呈现）中，一个典型的元张量函数由三大核心要素构成：

![元张量函数（张量程序）中的典型核心要素](/assets/images/tensor_func_elements.png)

将图中的 TVMScript 程序完整写出如下：

```python
from tvm.script import tir as T

@T.prim_func
def main(
    A: T.Buffer[(128,), "float32"],
    B: T.Buffer[(128,), "float32"],
    C: T.Buffer[(128,), "float32"],
):
    for i in range(128):
        with T.block("C"):
            vi = T.axis.spatial(128, i)
            C[vi] = A[vi] + B[vi]
```

三大核心要素在编译器 IR 中的精确职责如下：

1. **多维缓冲区（Multi-dimensional Buffers，`T.Buffer`）**：承载输入、输出及中间结果的逻辑多维数组，显式携带**形状（shape）**、**数据类型（dtype）**、**步长（strides）**以及**存储作用域（scope，如 CPU 内存、GPU Global/Shared Memory 或寄存器）**。相比 C 语言的裸指针 `float*`，多维缓冲区避免了指针算术带来的多维边界信息丢失。
2. **循环嵌套（Loop Nests，`for`）**：构成张量程序的执行骨架，决定计算实例的遍历次序与并行层次。每一层循环都带有明确的迭代范围（`min`, `extent`）和执行属性（串行 `serial`、多线程并行 `parallel`、向量化 `vectorized`、循环展开 `unrolled` 或 GPU 线程绑定 `thread_binding`）。
3. **计算语句（Compute Statements）与 `T.block` 封装**：执行具体算术与访存操作的叶子节点。在 TensorIR 中，计算语句被包裹在 `with T.block(...)` 内，使其逻辑计算语义与外部循环调度解耦。

基于这一抽象，优化不再是手工重写全新的 C/C++ 文件，而是对同一个 IR 施加一条**有序的程序变换原语链（Sequential Program Transformations）**：

![对元张量函数施加一系列程序变换原语](/assets/images/tensor_func_seq_transform.png)

图中的三步变换原语在抽象语法树（AST）上的逐阶演化如下：

```text
[初始 IR]
for x in range(128):                        # 1 层串行标量循环，迭代次数 = 128
    C[x] = A[x] + B[x]

        │  原语 1: xo, xi = split(x, factor=4)
        ▼  （索引双射替换: x -> xo * 4 + xi）

for xo in range(32):
    for xi in range(4):
        C[xo * 4 + xi] = A[xo * 4 + xi] + B[xo * 4 + xi]

        │  原语 2: parallelize(xo)
        ▼  （标注外层循环为多线程并行）

parallel for xo in range(32):
    for xi in range(4):
        C[xo * 4 + xi] = A[xo * 4 + xi] + B[xo * 4 + xi]

        │  原语 3: vectorize(xi)
        ▼  （将内层定长 4 连续访存降级为 128-bit SIMD 向量指令）

parallel for xo in range(32):
    C[xo*4 : xo*4+4] = f32x4.add(A[xo*4 : xo*4+4], B[xo*4 : xo*4+4])
```

<div class="callout" markdown="1">
**关键洞察：为什么变换原语必须是“保语义（Semantics-Preserving）”的？**
自动程序优化（如 TVM MetaSchedule）需要在数千乃至数万个候选变换序列中高速搜索最优调度。如果每一次变换都需要编译运行并通过数值对比来猜测正确性，搜索成本将完全失控。因此，IR 必须在**语法与类型系统层面**携带足够的结构信息，使得编译器能在 $O(1)$ 或静态分析时间内严格证明某条变换原语不会破坏程序语义。
</div>

## 三、核心深入：TensorIR `T.block` 的空间轴（`S`）与规约轴（`R`）不变量

通用编程语言（如 C/C++）的循环变换长期受限于一个根本难题：**循环携带依赖（Loop-Carried Dependency）与指针别名（Pointer Aliasing）的静态判定极为困难**。例如，若函数签名仅为 `void add(float* a, float* b, float* c)`，C 编译器无法先验排除 `c` 与 `a + 1` 内存重叠的可能，因此不敢随意并行化或重排循环。

TensorIR 的突破在于引入了**额外结构信息（Extra Structure）**——通过 `T.block` 将计算体与外部循环隔离，并在 Block 头部显式声明每个逻辑迭代轴的类型与绑定关系：

![迭代轴属性作为张量程序的额外结构信息](/assets/images/tensor_func_iteration.png)

如图所示，`vi = T.axis.spatial(128, i)` 声明了三个编译期不变量：
1. **逻辑定义域**：Block 内部坐标 `vi` 的完整值域为 $[0, 128)$；
2. **绑定映射**：外部循环表达式 `i` 被绑定到内部坐标 `vi`（执行 `split` 后该绑定自动更新为 `xo * 4 + xi`，而计算体 `C[vi] = A[vi] + B[vi]` 保持纹丝不动）；
3. **迭代轴语义属性**：`spatial` 明确告知编译器，不同 `vi` 之间不存在跨迭代数据依赖。

在实际深度学习算子中（如 GEMM、Conv2D、LayerNorm、Attention），并非所有迭代轴都是彼此独立的。TensorIR 将 `T.block` 的核心迭代轴划分为两大类：**空间轴（Spatial Axis，记作 `S`）**与**规约轴（Reduction Axis，记作 `R`）**。以矩阵乘法 $C_{M \times N} = A_{M \times K} \cdot B_{K \times N}$ 的标准 TensorIR 表示为例：

```python
@T.prim_func
def matmul(
    A: T.Buffer[(128, 128), "float32"],
    B: T.Buffer[(128, 128), "float32"],
    C: T.Buffer[(128, 128), "float32"],
):
    for i, j, k in T.grid(128, 128, 128):
        with T.block("C"):
            vi, vj, vk = T.axis.remap("SSR", [i, j, k])
            # 等价于:
            # vi = T.axis.spatial(128, i)
            # vj = T.axis.spatial(128, j)
            # vk = T.axis.reduce(128, k)
            with T.init():
                C[vi, vj] = T.float32(0)
            C[vi, vj] = C[vi, vj] + A[vi, vk] * B[vk, vj]
```

下面我们从数学集合与编译器不变量的角度，严格剖析 `S` 轴与 `R` 轴的本质差异。

### 1. 空间轴（Spatial Axis, `S`）的形式化不变量

设 Block $B$ 的某一条空间轴为 $v_s \in [0, D_s)$，固定其余所有轴的值。记某次迭代 $v_s$ 所读取的缓冲区元素集合为 $R(v_s)$，写入的缓冲区元素集合为 $W(v_s)$。空间轴必须满足以下两条核心不变量：

1. **写入目标严格互斥（Write Disjointness）**：
   $$W(v_s) \cap W(v_s') = \emptyset, \quad \forall\, v_s, v_s' \in [0, D_s),\; v_s \neq v_s'$$
   即不同迭代绝不会写入同一个内存地址，天然不存在**输出依赖（WAW）**与写竞争（Data Race）。
2. **无跨迭代读写流依赖（No Loop-Carried Flow/Anti-Dependency）**：
   $$R(v_s') \cap W(v_s) = \emptyset, \quad \forall\, v_s \neq v_s'$$
   即迭代 $v_s$ 产生的输出不会被同一 Block 内的另一迭代 $v_s'$ 读取，也不存在覆盖另一迭代待读数据的冲突。

**编译器合法性推论**：只要变换后的循环嵌套对空间域 $[0, D_s)$ 构成**双射覆盖（每个点恰好访问一次）**，任何不破坏外部生产者-消费者依赖的 `split`、`fuse`、`reorder`、`parallel`、`vectorize`、`unroll` 或 GPU `bind("blockIdx.x" / "threadIdx.x")` 都是**无条件语义等价的**。

### 2. 规约轴（Reduction Axis, `R`）的形式化不变量

设 Block $B$ 的某一条规约轴为 $v_r \in [0, D_r)$，固定所有空间轴 $(v_i, v_j)$。此时所有规约迭代都在向**完全相同的输出地址**执行累加更新：

$$W(v_r) = W(v_r') = \{C[v_i, v_j]\}, \quad \forall\, v_r, v_r' \in [0, D_r)$$

且迭代 $v_r$ 的写操作直接流入后续迭代的读操作（$C[v_i, v_j] \in W(v_r) \cap R(v_r')$）。因此规约轴同时携带 **RAW（写后读）**、**WAR（读后写）** 与 **WAW（写后写）** 三重循环携带依赖。它之所以仍然允许部分重排与优化，依赖的是以下三条结构不变量：

1. **代数幺半群性质（Associative & Commutative Monoid）**：更新算子 $\oplus$（如 `+`、`max`）在数学上满足结合律与交换律（浮点编译中在允许有限舍入误差的前提下视为可重排），并具有与 `with T.init():` 对应的单位元 $e$（加法为 `0`，最大值为 $-\infty$）。
2. **初始化先行约束（Init-Before-Update Invariant）**：`with T.init():` 块在语义上等价于条件分支 `if (vk == 0) { C[vi, vj] = 0; }`（更严格地说，在所有规约轴均处于初始值 $v_{r_1} = \dots = v_{r_m} = 0$ 时执行一次）。若尚未调用 `decompose_reduction` 将初始化拆分为独立 Block，则外部循环变换**不得破坏初始化先于一切更新执行的偏序**，且规约循环不能被随意拆开以致丢失初始化触发条件。
3. **写入互斥被破坏 $\Rightarrow$ 禁止直接并行**：若直接对 `R` 轴标注 `parallel`，多个线程将并发执行 `load C[vi, vj] -> add -> store C[vi, vj]`，触发典型的**非原子读-改-写数据竞争（Lost Update）**。要对规约轴实现并行，必须借助专门的变换原语：
   - **`rfactor`（规约因子化）**：将 `R` 轴拆为 `(r_o, r_i)`，为每个 `r_o` 分配独立的部分和缓冲区 `C_rf[vi, vj, r_o]`，从而把 `r_o` 转化为可并行的空间轴，再追加第二个规约 Block 对 `C_rf` 汇总；
   - **`decompose_reduction`（规约初始化分离）**：将 `with T.init():` 提前拆成只包含 `S` 轴的独立初始化 Block `C_init`，解除初始化与主累加循环的耦合，使内层空间轴（如 `j1`）能够安全穿过 `k` 轴并向量化。

### 3. `S` 轴与 `R` 轴不变量与合法变换速查表

| 维度 / 变换原语 | 空间轴 `T.axis.spatial` (`S`) | 规约轴 `T.axis.reduce` (`R`) |
| :--- | :--- | :--- |
| **写集合关系** | $\forall v \neq v',\; W(v) \cap W(v') = \emptyset$ | $\forall v, v',\; W(v) = W(v')$（共享同一累加位置） |
| **循环携带依赖** | 无（RAW / WAR / WAW 均不存在） | 存在（依赖累加更新链 + `T.init()` 先行约束） |
| **`split` / `fuse`** | 任意合法拆分与同类型融合 | 允许拆分；通常仅与同 Block 其他 `R` 轴融合 |
| **`reorder`（跨轴重排）** | 任意重排（只要满足外层生产者-消费者依赖） | 可与 `S` 轴交错（如 `(i, j0, k, j1)`），前提是 `T.init()` 语义或分离后的初始化 Block 仍先于累加执行 |
| **`parallel` / `bind(threadIdx)`** | **直接合法**（无写冲突） | **直接非法**（会引发 Data Race；需经 `rfactor` 或跨线程 Warp/Block 归约） |
| **`vectorize`** | **直接合法**（要求连续访存与定长范围） | 不可直接对单地址做 SIMD 写；需先拆分并归约到寄存器累加器 |

## 四、深度剖析：读写区域（`T.reads` / `T.writes`）与数据依赖分析

单个 `T.block` 内部的迭代安全性由 `S`/`R` 轴不变量保证；而当程序包含**多个 Block（例如 `add` 后接 `relu`，或矩阵乘后接偏置与激活）**，或者编译器试图执行跨 Block 融合（`compute_at` / `reverse_compute_at`）与内存层级缓存（`cache_read` / `cache_write`）时，编译器如何自动验证这些跨 Block 变换是否安全？

答案正是 TensorIR 中每个 Block 都会显式或自动推导维护的**缓冲区读写区域（Buffer Access Regions）**：`T.reads(...)` 与 `T.writes(...)`。

### 1. 缓冲区区域与整数区间聚合

在 TensorIR 中，每一个 `T.block` 不仅包含计算体，还包含其访问切片声明。对于前面矩阵乘中的 Block `"C"`，其完整展开的读写区域声明如下：

```python
with T.block("C"):
    vi, vj, vk = T.axis.remap("SSR", [i, j, k])
    T.reads(A[vi, vk], B[vk, vj])
    T.writes(C[vi, vj])
    with T.init():
        C[vi, vj] = T.float32(0)
    C[vi, vj] = C[vi, vj] + A[vi, vk] * B[vk, vj]
```

> **注意**：在累加语句 `C[vi, vj] = C[vi, vj] + ...` 中，`C[vi, vj]` 属于规约更新目标，在 `T.init()` 的完整规约语义下，该 Block 从外部视角只向 `C[vi, vj]` 产生最终写输出，不依赖于进入 Block 之前 `C[vi, vj]` 的旧值，因此 `T.reads` 中不包含 `C[vi, vj]`（仅当调用 `decompose_reduction` 拆出独立更新 Block `C_update` 后，`C_update` 才同时声明读与写 `C[vi, vj]`）。

当编译器站在某一层外部循环的视角分析子树时，会使用**整数区间算术（Integer Set / Range Relaxation）**把内层循环变量的值域代入缓冲区下标表达式，求出整个循环子树覆盖的多维凸包切片（Buffer Region）。例如，对于分块后的 `add` 循环：

```python
for xo in range(32):
    for xi in range(4):
        with T.block("C"):
            vi = T.axis.spatial(128, xo * 4 + xi)
            T.reads(A[vi], B[vi])
            T.writes(C[vi])
            C[vi] = A[vi] + B[vi]
```

在外层循环 `xo` 的单次迭代体内，聚合 `xi in [0, 4)` 得到的区域为：
$$\mathcal{R}_{x_o}(A) = \bigcup_{x_i \in [0, 4)} \{A[4 x_o + x_i]\} = A[4 x_o : 4 x_o + 4]$$
$$\mathcal{W}_{x_o}(C) = \bigcup_{x_i \in [0, 4)} \{C[4 x_o + x_i]\} = C[4 x_o : 4 x_o + 4]$$

这正是编译器能够安全把内层 `xi` 降级为连续 `f32x4` 向量访存的直接数学依据（区域长度为 4、步长为 1、无空洞）。

### 2. 基于 Bernstein 条件的跨 Block 数据依赖判定

对于程序中的两个 Block（生产者 $B_1$ 与消费者 $B_2$），记其读写区域分别为 $(\mathcal{R}_1, \mathcal{W}_1)$ 与 $(\mathcal{R}_2, \mathcal{W}_2)$。TensorIR 依据经典的 **Bernstein 数据依赖条件**自动构建 Block 依赖图（Block Dependency Graph）：

| 依赖类型 | 集合交集判定条件 | 编译语义与变换约束 |
| :--- | :--- | :--- |
| **真依赖 / 流依赖（RAW, Flow）** | $\mathcal{W}_1 \cap \mathcal{R}_2 \neq \emptyset$ | $B_2$ 消费 $B_1$ 产生的数据。任何调度变换（包括算子融合）都必须保证：在 $B_2$ 读取任意元素之前，$B_1$ 对该元素的**全部规约更新**已彻底完成 |
| **反依赖（WAR, Anti）** | $\mathcal{R}_1 \cap \mathcal{W}_2 \neq \emptyset$ | $B_2$ 覆写 $B_1$ 需要读取的缓冲区。变换不得让 $B_2$ 的写入提前到 $B_1$ 读取完成之前（原地复用缓冲区时尤为关键） |
| **输出依赖（WAW, Output）** | $\mathcal{W}_1 \cap \mathcal{W}_2 \neq \emptyset$ | 两者写入同一缓冲区区域。变换不得颠倒最终写入顺序，且禁止在不隔离缓冲区的情况下并行执行 |

### 3. 实例演练：读写区域如何指导 `add + relu` 算子融合

考虑图 1 中的连续两个元张量函数：`Y = A + B`（Block $B_1$）与 `Z = relu(Y)`（Block $B_2$）：

```python
@T.prim_func
def add_relu(
    A: T.Buffer[(128,), "float32"],
    B: T.Buffer[(128,), "float32"],
    Z: T.Buffer[(128,), "float32"],
):
    Y = T.alloc_buffer((128,), "float32")
    # 阶段 1: 完整计算 Y[0:128] 并写回主存
    for i in range(128):
        with T.block("Y"):
            vi = T.axis.spatial(128, i)
            T.reads(A[vi], B[vi])
            T.writes(Y[vi])
            Y[vi] = A[vi] + B[vi]
    # 阶段 2: 从主存重新读回 Y[0:128] 计算 Z[0:128]
    for j in range(128):
        with T.block("Z"):
            vj = T.axis.spatial(128, j)
            T.reads(Y[vj])
            T.writes(Z[vj])
            Z[vj] = T.max(Y[vj], T.float32(0))
```

若我们将 `Z` 的循环拆分 `jo, ji = split(j, 4)`，并调用 `compute_at(block_Y, jo)` 将生产者 `Y` 融合进消费者 `Z` 的外层循环 `jo` 内部，TensorIR 编译器会自动执行如下三步区域推导：

```text
Step 1: 聚合消费者 Z 在循环 jo 作用域内的读区域
        R_jo(Z) = U_{ji in [0,4)} { Y[4*jo + ji] } = Y[4*jo : 4*jo + 4]

Step 2: 依据 RAW 区域覆盖条件，反推生产者 Y 所需的最小写区域
        要求:  R_jo(Z) ⊆ W_jo(Y)   ==>   Y[4*jo : 4*jo + 4] ⊆ W_jo(Y)

Step 3: 自动重构生产者 Y 的内层循环域并缩减中间缓冲区 Y 的物理分配（Compact Buffer）
        for jo in range(32):
            for yi in range(4):                  # 仅计算本块需要的 4 个元素
                Y_local[yi] = A[4*jo + yi] + B[4*jo + yi]
            for ji in range(4):                  # 紧接着从寄存器/L1 命中读取
                Z[4*jo + ji] = max(Y_local[ji], 0)
```

从内存带宽角度看，原始两阶段程序对中间张量 `Y` 产生了一次完整的 Global/DRAM 写出与读回（$2 \times 128 \times 4 = 1024\text{ B}$ 的额外访存）；经过基于读写区域的 `compute_at` 融合与缓冲区紧缩后，`Y` 从全局内存彻底消失，仅保留在大小为 `4` 个 `float32`（刚好装入一个 128-bit 向量寄存器）的局部暂存中。

<div class="callout" markdown="1">
**架构级总结：TensorIR 设计哲学的闭环**
本节的四个概念环环相扣，共同构成了现代机器学习编译器的底层基石：
1. **多维缓冲区 + 循环嵌套 + 计算语句**提供了贴近硬件的表达力；
2. **`T.block` 隔离机制**把“算什么（逻辑坐标下的计算体）”和“怎么算（外部循环形态与硬件绑定）”彻底解耦；
3. **空间轴（`S`）与规约轴（`R`）不变量**给出了单 Block 内部重排、并行与向量化的充要安全边界；
4. **`T.reads` / `T.writes` 读写区域**给出了多 Block 之间依赖分析、算子融合与缓冲区紧缩的自动化数学工具。
</div>

## 五、本节核心回顾与深度自测

本节核心要点回顾：
- **元张量函数**是模型执行中的单一计算单元，MLC 编译流程可对其底层实现进行针对性变换。
- **张量程序抽象**由多维缓冲区、循环嵌套与计算语句三要素组成，支持通过 `split`、`parallelize`、`vectorize` 等程序变换原语实施等价改写。
- **额外结构信息**（`T.block` 的 `S`/`R` 迭代轴属性与读写区域）虽不直接参与标量解释执行，却是编译器自动验证变换合法性、执行跨算子融合与开展自动性能搜索的基石。

{% details 思考题 1：为什么前缀和循环不能标注为 `T.axis.spatial`？ %}
**问题**：考虑一维前缀和（Prefix Sum / Scan）计算：
```python
for i in range(1, 128):
    A[i] = A[i - 1] + B[i]
```
如果我们在 TensorIR 中错误地将 `i` 映射为 `vi = T.axis.spatial(127, i)`，并进一步施加 `parallelize(i)`，会破坏空间轴的哪一条数学不变量？在实际硬件上执行会产生什么后果？

**深度推导与解答**：
1. **破坏的不变量**：考察相邻两次迭代 $v_s = k$ 与 $v_s' = k + 1$：
   - 迭代 $k$ 的写集合为 $W(k) = \{A[k]\}$；
   - 迭代 $k + 1$ 的读集合为 $R(k + 1) = \{A[k], B[k + 1]\}$。
   两者交集为：
   $$W(k) \cap R(k + 1) = \{A[k]\} \neq \emptyset$$
   因此存在严格的**循环携带写后读流依赖（Loop-Carried RAW Dependency）**，直接违背空间轴“跨迭代无流依赖”的不变量（尽管它的写集合 $W(k) \cap W(k+1) = \emptyset$ 是互斥的！）。
2. **硬件执行后果**：一旦施加 `parallelize(i)`，不同 CPU 线程将并发执行不同范围的 `i`。负责迭代 $k+1$ 的线程极有可能在迭代 $k$ 尚未写回新值 `A[k]` 之前就读到了 `A[k]` 的初始旧值，导致输出完全错误且结果随线程调度呈现非确定性。
3. **正确做法**：前缀和属于串行扫描依赖（Scan），在 TensorIR 中不能直接标为 `spatial` 并行，而需要通过算法级改写（如 Blelloch/Hillis-Steele 并行树形归约扫描）将其重构为多层满足空间独立性的阶段性 Block。
{% enddetails %}

{% details 思考题 2：矩阵乘 `(i, j, k)` 重排为 `(i, k, j)` 为何合法，而直接 `parallelize(k)` 为何非法？ %}
**问题**：对于矩阵乘 `C[vi, vj] = C[vi, vj] + A[vi, vk] * B[vk, vj]`（其中 `vi, vj` 为 `S` 轴，`vk` 为 `R` 轴，`with T.init(): C[vi, vj] = 0`），结合轴不变量与读写依赖证明：
1. 将循环顺序从 `(i, j, k)` 重排为 `(i, k, j)`（配合初始化分离）为何语义等价？
2. 为什么不能直接执行 `sch.parallel(k)`？

**深度推导与解答**：
1. **`(i, j, k)` $\to$ `(i, k, j)` 的合法性**：
   - 将 `with T.init()` 通过 `decompose_reduction` 拆分为独立的初始化 Block `for i, j: C[i, j] = 0` 后，主更新循环体变为纯累加 `C[i, j] += A[i, k] * B[k, j]`。
   - 考察固定 `i` 下内层 `(j, k)` 的交换：对于任意不同的 $j_1 \neq j_2$，其写地址 $C[i, j_1] \neq C[i, j_2]$ 互斥（空间轴性质）；对于任意固定的 $j$，不同的 $k$ 仍严格按照 $k = 0, 1, \dots, K-1$ 的升序依次累加到 $C[i, j]$！也就是说，不仅满足了加法交换/结合律，连**每个元素的累加次序都与原始 `(i, j, k)` 完全一致**（甚至连浮点舍入误差都完全相同）。
   - 同时在硬件微架构上，`(i, k, j)` 让内层最紧密的循环 `j` 沿 `B[k, j]` 和 `C[i, j]` 的行主序连续访存，大幅消除 L1 Cache Miss 并释放 SIMD 向量化机会。
2. **直接 `parallel(k)` 的非法性**：
   - `k` 绑定到规约轴 `vk` (`R`)，不同迭代 $k_1 \neq k_2$ 的写集合完全重合：
     $$W(k_1) \cap W(k_2) = \{C[i, j]\} \neq \emptyset$$
   - 多线程同时对同一地址 $C[i, j]$ 执行非原子 `load -> fma -> store` 必然产生 WAW 与 RAW 竞态（丢失更新）。若需在 `K` 维度并行（如 Split-K GEMM），必须使用 `rfactor` 引入额外缓冲维度 `C_rf[i, j, ko]`，把外层 `ko` 转为空间轴后再二次规约。
{% enddetails %}

{% details 思考题 3：用读写区域分析推导 1D 滑窗算子融合的 Halo 边界效应 %}
**问题**：考虑一个带有空间滑窗依赖的两阶段张量程序：
- Block $B_1$（生产者）：`T[i] = A[i] + B[i]`，其中 $i \in [0, 128)$；
- Block $B_2$（消费者）：`C[j] = T[j] + T[j + 1]`，其中 $j \in [0, 127)$。

现在将消费者循环按步长 4 拆分为 `jo, ji = split(j, 4)`（即 `j = 4 * jo + ji`），并将生产者 Block $B_1$ 通过 `compute_at` 融合到外层循环 `jo` 内部。请用 `T.reads` / `T.writes` 区域推导：在单次 `jo` 迭代中，生产者 $B_1$ 需要计算 `T` 的多大区域？会产生多少冗余计算？

**深度推导与解答**：
1. **聚合消费者在 `jo` 内的读区域**：
   消费者每次执行访问 `T[j]` 与 `T[j + 1]`，即区域 `T[j : j + 2]`。将 $j = 4 j_o + j_i$（其中 $j_i \in [0, 4)$）代入并求并集：
   $$\mathcal{R}_{j_o}(B_2) = \bigcup_{j_i \in \{0, 1, 2, 3\}} \{T[4 j_o + j_i],\; T[4 j_o + j_i + 1]\} = T[4 j_o : 4 j_o + 5]$$
   （注意当到达右边界 $4 j_o + 4 \ge 128$ 时，编译器会自动加 `T.min` 裁剪防越界）。
2. **反推生产者的最小写区域**：
   为满足 RAW 覆盖条件 $\mathcal{R}_{j_o}(B_2) \subseteq \mathcal{W}_{j_o}(B_1)$，融合后的生产者 $B_1$ 在每次 `jo` 迭代中必须计算长度为 **5**（而非 4！）的切片 `T[4*jo : 4*jo + 5]`，多出的 1 个边界元素 `T[4*jo + 4]` 即为典型的 **Halo（光环/重叠边界）区域**。
3. **冗余计算与访存权衡**：
   - 每个 `jo` 块（共 32 个块，除末尾块外）都会与下一个块重叠计算 1 个边界元素 `T[4*jo + 4]`，总冗余计算比例约为 $1/4 = 25\%$；
   - 作为回报，原本需要完整写入并重读主存的中间数组 `T[128]` 被紧缩为仅占 5 个 `float32`（20 字节）的片上寄存器/L1 局部缓冲，完全消除了主存往返带宽开销。在内存带宽受限（Memory-Bound）的现代 CPU/GPU 上，这种**用少量冗余算力换取大幅 DRAM 流量削减**的策略正是算子融合与 Halo 分块（Tile-and-Fuse）的核心收益来源。
{% enddetails %}
