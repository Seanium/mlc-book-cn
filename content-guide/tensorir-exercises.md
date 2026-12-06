本精学指南围绕 TensorIR 的两大核心能力——**手工建模（从高层数学语义到低层循环与 TIR 块）**与**程序变换（基于 `tvm.s_tir.Schedule` 的精确循环调度）**——逐题展开公式推导、内存布局分析、AST 变换轨迹以及硬件微架构级性能解读。所有原题描述、脚手架代码与校验测试均完整保留，且每道习题均配有经静态 AST 推演验证的完整 TVMScript / Schedule 参考解答。

```python
import tvm
from tvm.ir.module import IRModule
from tvm.script import tirx as T
import numpy as np
import IPython
```

<div class="callout" markdown="1">
**核心方法论：编写 TensorIR 的三步建模流水线**

1. **数学与形状对齐**：明确定义输入/输出张量的维度、数据类型（`dtype`）以及每个输出元素依赖的归约维度；
2. **低层循环显式化（`lnumpy`）**：将 NumPy / PyTorch 的隐式广播、滑窗和归约展开为显式多重 `for` 循环，并明确写出归约缓冲区的初始化条件；
3. **TensorIR 块抽象（`T.sblock`）**：将循环迭代变量绑定到 `T.axis.spatial`（空间并行轴 `S`）或 `T.axis.reduce`（归约累加轴 `R`），并用 `with T.init():` 声明归约初值，使调度器能够合法地分析数据依赖与读写区域。
</div>

## 第一节：如何编写 TensorIR

在本节中，我们根据高层计算描述（NumPy 或 PyTorch）手工编写 TensorIR 程序，并编译到 LLVM CPU 后端进行数值验证。

### 示例：逐元素加法

首先使用 NumPy 构造输入张量并计算参考结果：

```python
# init data
a = np.arange(16).reshape(4, 4)
b = np.arange(16, 0, -1).reshape(4, 4)
```

```python
# numpy version
c_np = a + b
c_np
```

在直接编写 TensorIR 之前，应先将高层计算抽象（`ndarray + ndarray`）翻译为包含显式循环和元素索引的低层 Python 实现。**工程关键点**：通过 `np.empty` 或 `T.alloc_buffer` 分配的输出缓冲区内存包含未初始化的脏数据，其初始值并不保证为 `0`——对于逐元素覆盖写算子每次写入都会覆写旧值，但对于矩阵乘、卷积等**累加型归约算子**，必须在累加前显式初始化为 `0`。

```python
# low-level numpy version
def lnumpy_add(a: np.ndarray, b: np.ndarray, c: np.ndarray):
  for i in range(4):
    for j in range(4):
      c[i, j] = a[i, j] + b[i, j]
c_lnumpy = np.empty((4, 4), dtype=np.int64)
lnumpy_add(a, b, c_lnumpy)
c_lnumpy
```

进一步将其翻译为 TensorIR，并通过 `tvm.compile(..., target="llvm")` 编译与对比：

```python
# TensorIR version
@tvm.script.ir_module
class MyAdd:
  @T.prim_func
  def add(A: T.Buffer((4, 4), "int64"),
          B: T.Buffer((4, 4), "int64"),
          C: T.Buffer((4, 4), "int64")):
    T.func_attr({"global_symbol": "add"})
    for i, j in T.grid(4, 4):
      with T.sblock("C"):
        vi = T.axis.spatial(4, i)
        vj = T.axis.spatial(4, j)
        C[vi, vj] = A[vi, vj] + B[vi, vj]

rt_lib = tvm.compile(MyAdd, target="llvm")
a_tvm = tvm.runtime.tensor(a)
b_tvm = tvm.runtime.tensor(b)
c_tvm = tvm.runtime.tensor(np.empty((4, 4), dtype=np.int64))
rt_lib["add"](a_tvm, b_tvm, c_tvm)
np.testing.assert_allclose(c_tvm.numpy(), c_np, rtol=1e-5)
```

<div class="callout" markdown="1">
**语法拆解：`MyAdd` 中的关键 TensorIR 构造**

- **`T.grid(4, 4)`**：嵌套串行循环的语法糖，等价于 `for i in T.serial(4): for j in T.serial(4):`。
- **`with T.sblock("C"):`**：定义一个计算块（Schedule Block）。Block 将外部循环变量 `(i, j)` 与内部块迭代变量 `(vi, vj)` 解耦，方便后续在不改动算子计算式的前提下重排、切分或并行化外部循环。
- **`T.axis.spatial(4, i)`**：声明 `vi` 的定义域为 $[0, 4)$、绑定到外部表达式 `i`，且不同 `vi` 迭代之间**无循环携带依赖**（可安全并行/向量化）。
- **隐式读写区域**：TVMScript 会根据块体内的缓冲区访问自动补全 `T.reads(A[vi, vj], B[vi, vj])` 与 `T.writes(C[vi, vj])`。
</div>

### 练习 1：广播加法（Broadcast Add）

**题目要求**：编写一个支持广播机制的 TensorIR 函数，将二维数组 `a`（形状 `(4, 4)`）与一维数组 `b`（形状 `(4,)`）相加。

```python
# init data
a = np.arange(16).reshape(4, 4)
b = np.arange(4, 0, -1).reshape(4)
```

```python
# numpy version
c_np = a + b
c_np
```

**脚手架代码与测试校验**：

```python
@tvm.script.ir_module
class MyAdd:
  @T.prim_func
  def add():
    T.func_attr({"global_symbol": "add", "tirx.noalias": True})
    # TODO
    ...

rt_lib = tvm.compile(MyAdd, target="llvm")
a_tvm = tvm.runtime.tensor(a)
b_tvm = tvm.runtime.tensor(b)
c_tvm = tvm.runtime.tensor(np.empty((4, 4), dtype=np.int64))
rt_lib["add"](a_tvm, b_tvm, c_tvm)
np.testing.assert_allclose(c_tvm.numpy(), c_np, rtol=1e-5)
```

#### 数学与索引推导

按照 NumPy 的**尾维度右对齐（right-aligned broadcasting）**规则，形状 `(4, 4)` 与 `(4,)` 在广播时先在左侧补 1 对齐为 `(4, 4)` 与 `(1, 4)`：

| 张量 | 原始形状 | 广播对齐形状 | 逻辑步长（元素级） | 索引映射 $(i, j)$ |
| :--- | :---: | :---: | :---: | :---: |
| `A` | `(4, 4)` | `(4, 4)` | `(4, 1)` | `A[i, j]` |
| `B` | `(4,)` | `(1, 4)` | `(0, 1)` | `B[j]` |
| `C` | `(4, 4)` | `(4, 4)` | `(4, 1)` | `C[i, j]` |

由于 `B` 在第 0 维的广播步长为 $0$，对于任意 $i \in \{0,1,2,3\}$ 和 $j \in \{0,1,2,3\}$，数学计算定义为：

$$C[i, j] = A[i, j] + B[j]$$

在编写 TVMScript 函数签名时有两个常见细节需要注意：
1. **单元素元组写法**：一维缓冲区形状必须写成 `T.Buffer((4,), "int64")`（保留逗号）或 `T.Buffer([4], "int64")`，因为 Python 中 `(4)` 仅是整型字面量 `4` 而非元组；
2. **`"tirx.noalias": True`**：向编译器承诺参数指针 `A`、`B`、`C` 指向互不重叠的内存区域，允许 LLVM 放心地做向量加载、指令重排与循环变换，而无需插入运行时指针重叠检查。

{% details 参考解答与逐行解析 %}

完整的可编译参考实现如下：

```python
@tvm.script.ir_module
class MyAdd:
  @T.prim_func
  def add(A: T.Buffer((4, 4), "int64"),
          B: T.Buffer((4,), "int64"),
          C: T.Buffer((4, 4), "int64")):
    T.func_attr({"global_symbol": "add", "tirx.noalias": True})
    for i, j in T.grid(4, 4):
      with T.sblock("C"):
        vi, vj = T.axis.remap("SS", [i, j])
        C[vi, vj] = A[vi, vj] + B[vj]

rt_lib = tvm.compile(MyAdd, target="llvm")
a_tvm = tvm.runtime.tensor(a)
b_tvm = tvm.runtime.tensor(b)
c_tvm = tvm.runtime.tensor(np.empty((4, 4), dtype=np.int64))
rt_lib["add"](a_tvm, b_tvm, c_tvm)
np.testing.assert_allclose(c_tvm.numpy(), c_np, rtol=1e-5)
```

**逐行解析**：
- **第 4–6 行**：声明三个参数缓冲区，注意 `B` 的维度为 `(4,)`，`dtype` 与 `np.arange` 在 64 位平台上默认生成的 `np.int64` 保持一致（`"int64"`）。
- **第 8 行**：`for i, j in T.grid(4, 4):` 遍历输出张量 `C` 的全部 $4 \times 4 = 16$ 个空间位置。
- **第 10 行**：`vi, vj = T.axis.remap("SS", [i, j])` 是语法糖，严格等价于显式写出 `vi = T.axis.spatial(4, i)` 与 `vj = T.axis.spatial(4, j)`；两个迭代轴均为空间轴（`"S"`），因为对不同 `(vi, vj)` 的写操作互不干扰。
- **第 11 行**：`C[vi, vj] = A[vi, vj] + B[vj]`，索引 `B[vj]` 中不包含 `vi`，从而在 IR 层面显式表达了 `B` 沿第 0 维的广播复用（在硬件上 `B[0..3]` 共 32 字节可常驻 L1 缓存或向量寄存器，供 `A` 的 4 行重复使用）。

{% enddetails %}

---

### 练习 2：二维卷积（2D Convolution）

**题目要求**：针对 NCHW 布局、步长 `stride=1`、零填充 `padding=0` 的二维卷积编写 TensorIR 函数 `MyConv`，并与 PyTorch `torch.nn.functional.conv2d` 对齐校验。

NCHW 布局下二维卷积的数学定义如下：

$$\operatorname{Conv}[b, k, i, j] = \sum_{di, dj, q} A[b, q, \text{strides} \cdot i + di, \text{strides} \cdot j + dj] \cdot W[k, q, di, dj]$$

其中，`A` 为输入特征图，`W` 为卷积核权重，`b` 为批索引，`k` 为输出通道索引，`i`、`j` 为输出特征图的高与宽索引，`di`、`dj` 为卷积核空间索引，`q` 为输入通道索引，`strides` 为滑动步长。

```python
N, CI, H, W, CO, K = 1, 1, 8, 8, 2, 3
OUT_H, OUT_W = H - K + 1, W - K + 1
data = np.arange(N*CI*H*W).reshape(N, CI, H, W)
weight = np.arange(CO*CI*K*K).reshape(CO, CI, K, K)
```

```python
# torch version
import torch
data_torch = torch.Tensor(data)
weight_torch = torch.Tensor(weight)
conv_torch = torch.nn.functional.conv2d(data_torch, weight_torch)
conv_torch = conv_torch.numpy().astype(np.int64)
conv_torch
```

**脚手架代码与测试校验**：

```python
@tvm.script.ir_module
class MyConv:
  @T.prim_func
  def conv():
    T.func_attr({"global_symbol": "conv", "tirx.noalias": True})
    # TODO
    ...

rt_lib = tvm.compile(MyConv, target="llvm")
data_tvm = tvm.runtime.tensor(data)
weight_tvm = tvm.runtime.tensor(weight)
conv_tvm = tvm.runtime.tensor(np.empty((N, CO, OUT_H, OUT_W), dtype=np.int64))
rt_lib["conv"](data_tvm, weight_tvm, conv_tvm)
np.testing.assert_allclose(conv_tvm.numpy(), conv_torch, rtol=1e-5)
```

#### 数学推导、迭代空间与滑窗访存分析

1. **输出维度公式与本题具体数值**：
   一般地，对于输入高/宽 $(H, W)$、卷积核大小 $K$、步长 $S$、填充 $P$，输出空间尺寸为：
   $$\text{OUT\_H} = \left\lfloor \frac{H + 2P - K}{S} \right\rfloor + 1, \quad \text{OUT\_W} = \left\lfloor \frac{W + 2P - K}{S} \right\rfloor + 1$$
   代入 $H = W = 8, K = 3, S = 1, P = 0$，得 $\text{OUT\_H} = \text{OUT\_W} = 6$。三个张量的精确形状与 `dtype` 为：
   - 输入 `A`：`(1, 1, 8, 8)`，`"int64"`
   - 权重 `W`：`(2, 1, 3, 3)`，`"int64"`
   - 输出 `C`：`(1, 2, 6, 6)`，`"int64"`

2. **边界安全性验证**：
   当 $i \in [0, 5], di \in [0, 2]$ 时，输入行索引满足：
   $$0 \le i + di \le 5 + 2 = 7 < H = 8$$
   同理 $0 \le j + dj \le 7 < W = 8$，因此无须边界判断（无需 `if` 掩码即可直接寻址）。

3. **7 维迭代轴分类（4S + 3R）**：
   卷积本质上是 **4 个空间轴（Spatial）** 与 **3 个归约轴（Reduce）** 组成的 7 重循环：

```text
  输入特征图 A[b, q, 8, 8]              卷积核 W[k, q, 3, 3]          输出 C[b, k, 6, 6]
  +-----------------------+             +-----------+                 +-----------------+
  | . . . . . . . .       |             | w00 w01 w02 |               | c00 ... c05     |
  | . [a00 a01 a02] . . . |  * (乘累加)  | w10 w11 w12 |  ===求和===>  | ...  C[b,k,i,j] |
  | . [a10 a11 a12] . . . |             | w20 w21 w22 |               | c50 ... c55     |
  | . [a20 a21 a22] . . . |             +-----------+                 +-----------------+
  +-----------------------+
   滑窗左上角 (i, j) ∈ [0,6)×[0,6)      偏移 (di, dj) ∈ [0,3)×[0,3)
   沿输入通道 q ∈ [0,1) 及 (di, dj) 执行 3 维归约求和 (RRR)
```

| 迭代轴 | 含义 | 范围 | 轴类型 | 是否参与输出 `C` 索引 |
| :---: | :--- | :---: | :---: | :---: |
| `vb` | 批大小 `N` | `[0, 1)` | `S` (spatial) | 是（第 0 维） |
| `vk` | 输出通道 `CO` | `[0, 2)` | `S` (spatial) | 是（第 1 维） |
| `vi` | 输出高度 `OUT_H` | `[0, 6)` | `S` (spatial) | 是（第 2 维） |
| `vj` | 输出宽度 `OUT_W` | `[0, 6)` | `S` (spatial) | 是（第 3 维） |
| `vq` | 输入通道 `CI` | `[0, 1)` | `R` (reduce) | 否（归约消去） |
| `vdi` | 卷积核高度 `K` | `[0, 3)` | `R` (reduce) | 否（归约消去） |
| `vdj` | 卷积核宽度 `K` | `[0, 3)` | `R` (reduce) | 否（归约消去） |

4. **归约初始化 `with T.init():` 与严格类型匹配**：
   - 在 TensorIR 中，凡是含 `R` 轴的累加块都必须通过 `with T.init():` 声明归约初值；语义上，它仅在所有归约轴同时为 `0`（即 `vq == 0 and vdi == 0 and vdj == 0`）时执行一次。
   - **类型陷阱**：TVMScript 中裸写的整数字面量 `0` 默认类型为 `int32`，而此处输出缓冲区 `C` 的类型是 `int64`，因此必须写 `T.int64(0)` 以避免 TVMScript 解析期类型检查报错。
   - 顺带一提，参考代码中的 `torch.Tensor(data)` 以 `float32` 执行计算再转回 `int64`；因为本题最大元素乘积和不超过 $9 \times 63 \times 17 = 9639 \ll 2^{24}$，FP32 可以精确表示全部中间整数结果，故与整数卷积完全一致。

{% details 参考解答与逐行解析 %}

完整的可编译参考实现如下：

```python
@tvm.script.ir_module
class MyConv:
  @T.prim_func
  def conv(A: T.Buffer((1, 1, 8, 8), "int64"),
           W: T.Buffer((2, 1, 3, 3), "int64"),
           C: T.Buffer((1, 2, 6, 6), "int64")):
    T.func_attr({"global_symbol": "conv", "tirx.noalias": True})
    for b, k, i, j, q, di, dj in T.grid(1, 2, 6, 6, 1, 3, 3):
      with T.sblock("conv"):
        vb, vk, vi, vj, vq, vdi, vdj = T.axis.remap(
            "SSSSRRR", [b, k, i, j, q, di, dj]
        )
        with T.init():
          C[vb, vk, vi, vj] = T.int64(0)
        C[vb, vk, vi, vj] = (
            C[vb, vk, vi, vj]
            + A[vb, vq, vi + vdi, vj + vdj] * W[vk, vq, vdi, vdj]
        )

rt_lib = tvm.compile(MyConv, target="llvm")
data_tvm = tvm.runtime.tensor(data)
weight_tvm = tvm.runtime.tensor(weight)
conv_tvm = tvm.runtime.tensor(np.empty((N, CO, OUT_H, OUT_W), dtype=np.int64))
rt_lib["conv"](data_tvm, weight_tvm, conv_tvm)
np.testing.assert_allclose(conv_tvm.numpy(), conv_torch, rtol=1e-5)
```

**逐行解析**：
- **第 4–6 行**：三个缓冲区按 `rt_lib["conv"](data_tvm, weight_tvm, conv_tvm)` 的调用顺序依次对应输入 `A`、权重 `W`、输出 `C`，维度精确匹配 `(N, CI, H, W)`、`(CO, CI, K, K)` 和 `(N, CO, OUT_H, OUT_W)`。
- **第 8 行**：`T.grid(1, 2, 6, 6, 1, 3, 3)` 按「先空间轴 `(b, k, i, j)`、后归约轴 `(q, di, dj)`」的规范顺序构造 7 层循环。注意 `q, di, dj` 三者之间加法满足交换律与结合律，互换三者顺序不影响数值正确性，但将空间轴置于外层、归约轴置于内层可使每个输出元素 `C[vb, vk, vi, vj]` 一次性完成全部累加。
- **第 10–12 行**：`T.axis.remap("SSSSRRR", ...)` 将前 4 个轴标记为空间轴、后 3 个轴标记为归约轴。这一标注是后续调度器判断合法性的前提（例如只有 `S` 轴可以直接 `parallel`，而 `R` 轴若要拆分重排则必须维护初始化与累加依赖）。
- **第 13–14 行**：`with T.init(): C[vb, vk, vi, vj] = T.int64(0)` 在进入归约维度首元素时清零目标累加单元。
- **第 15–18 行**：执行乘累加。因为 `stride=1`，公式中的 `strides * i + di` 化简为 `vi + vdi`，`strides * j + dj` 化简为 `vj + vdj`。
- **工程延伸（支持非零 `padding` 与任意 `stride`）**：若 `padding = P > 0`，常规编译器做法不是在卷积内层循环里写带 `T.if_then_else` 的分支（分支会破坏向量化与流水线），而是先通过一个独立的 `PadInput` Block 将输入零填充到形状 `(N, CI, H + 2*P, W + 2*P)` 的中间缓冲区，再在卷积 Block 内做无分支滑窗 `PadA[vb, vq, stride * vi + vdi, stride * vj + vdj]`。

{% enddetails %}

---

## 第二节：如何变换 TensorIR

TensorIR 不仅是描述算子的 DSL，更是面向程序变换的中间表示。本节先引入三个直接控制循环执行方式的调度原语，随后以 Transformer 常见的批量矩阵乘法接 ReLU 激活算子 `bmm_relu` 为例，完整演练多阶段调度变换。

### `parallel`、`vectorize` 与 `unroll`

这三个原语均作用于单个循环句柄（`LoopRV`），通过修改 TIR `ForNode` 的执行属性（`ForKind`）来指导底层代码生成器（如 LLVM）如何将循环映射到硬件执行单元：

```python
@tvm.script.ir_module
class MyAdd:
  @T.prim_func
  def add(A: T.Buffer((4, 4), "int64"),
          B: T.Buffer((4, 4), "int64"),
          C: T.Buffer((4, 4), "int64")):
    T.func_attr({"global_symbol": "add"})
    for i, j in T.grid(4, 4):
      with T.sblock("C"):
        vi = T.axis.spatial(4, i)
        vj = T.axis.spatial(4, j)
        C[vi, vj] = A[vi, vj] + B[vi, vj]

sch = tvm.s_tir.Schedule(MyAdd)
block = sch.get_sblock("C", func_name="add")
i, j = sch.get_loops(block)
i0, i1 = sch.split(i, factors=[2, 2])
sch.parallel(i0)
sch.unroll(i1)
sch.vectorize(j)
IPython.display.Code(sch.mod.script(), language="python")
```

上述调度将 `MyAdd` 的循环结构变换为：
- `for i0 in T.parallel(2):`（线程级并行）
- `  for i1 in T.unroll(2):`（编译期完全展开为 2 份无循环开销的体代码）
- `    for j in T.vectorized(4):`（4 通道 SIMD 向量指令）

| 调度原语 | 生成的 TIR 标记 | 底层硬件与编译映射 | 典型适用位置与约束 |
| :--- | :--- | :--- | :--- |
| `sch.parallel(loop)` | `T.parallel(N)` | 降低为 TVM 线程池 / OpenMP 多线程并行派发 | **最外层**粗粒度独立空间循环；禁止作用于存在写冲突的归约循环，且粒度过细会引入显著线程同步开销 |
| `sch.vectorize(loop)` | `T.vectorized(W)` | 降低为 LLVM `<W x dtype>` 向量 IR，映射至 AVX2/AVX-512/NEON SIMD 指令 | **最内层**连续访存（unit-stride）的小型空间循环；循环长度 $W$ 通常取 SIMD 寄存器宽度的倍数（如 AVX2 FP32 取 $W=8$） |
| `sch.unroll(loop)` | `T.unroll(K)` | 编译期将循环体复制 $K$ 份并常量折叠索引 | **次内层或内层**极小常量范围循环（如 $K=4$）；消除循环计数与条件跳转指令，暴露多条独立 FMA 链以隐藏流水线延迟，但展开因子过大会导致寄存器溢出（register spilling）和指令缓存（I-Cache）膨胀 |

---

### 练习 3：变换批量矩阵乘法程序

#### 数学定义与原始低层实现

`bmm_relu`（Batched Matrix Multiplication + ReLU）的数学定义分为两个阶段：

- $Y_{n, i, j} = \sum_k A_{n, i, k} \times B_{n, k, j}$
- $C_{n, i, j} = \operatorname{relu}(Y_{n, i, j}) = \max(Y_{n, i, j}, 0)$

题目给出的低层 NumPy 参考实现如下（规模 $N = 16, M = 128, N_{\text{col}} = 128, K = 128$，单精度浮点 `float32`）：

```python
def lnumpy_mm_relu_v2(A: np.ndarray, B: np.ndarray, C: np.ndarray):
    Y = np.empty((16, 128, 128), dtype="float32")
    for n in range(16):
        for i in range(128):
            for j in range(128):
                for k in range(128):
                    if k == 0:
                        Y[n, i, j] = 0
                    Y[n, i, j] = Y[n, i, j] + A[n, i, k] * B[n, k, j]
    for n in range(16):
        for i in range(128):
            for j in range(128):
                C[n, i, j] = max(Y[n, i, j], 0)
```

**子任务 3.1 脚手架代码（编写原始 `MyBmmRelu`）**：

```python
@tvm.script.ir_module
class MyBmmRelu:
  @T.prim_func
  def bmm_relu():
    T.func_attr({"global_symbol": "bmm_relu", "tirx.noalias": True})
    # TODO
    ...

sch = tvm.s_tir.Schedule(MyBmmRelu)
IPython.display.Code(sch.mod.script(), language="python")
# Also please validate your result
```

#### 子任务 3.1 推导要点

与单 Block 的逐元素加法和卷积不同，`bmm_relu` 包含**两个存在生产者-消费者依赖的 Block**：
1. **中间缓冲区分配**：在函数体内使用 `Y = T.alloc_buffer((16, 128, 128), dtype="float32")`（等价于 `[16, 128, 128]`）在 `root` 块内申请临时缓冲区；
2. **生产者块 `T.sblock("Y")`**：4 维循环 `(n, i, j, k)` 对应 `"SSSR"`，使用 `with T.init(): Y[vn, vi, vj] = T.float32(0)` 替代 `lnumpy` 中的 `if k == 0:` 分支；
3. **消费者块 `T.sblock("C")`**：3 维循环 `(n, i, j)` 对应 `"SSS"`，计算 `C[vn, vi, vj] = T.max(Y[vn, vi, vj], T.float32(0))`；注意 `0` 必须写为 `T.float32(0)`，且块名必须严格为 `"Y"` 和 `"C"`，以便后续 `sch.get_sblock("Y", ...)` 与 `TargetModule` 中的 `"Y_init"` / `"Y_update"` / `"C"` 精准对应。

{% details 参考解答与逐行解析（子任务 3.1：编写 MyBmmRelu 与数值验证） %}

```python
@tvm.script.ir_module
class MyBmmRelu:
  @T.prim_func
  def bmm_relu(
      A: T.Buffer((16, 128, 128), "float32"),
      B: T.Buffer((16, 128, 128), "float32"),
      C: T.Buffer((16, 128, 128), "float32"),
  ):
    T.func_attr({"global_symbol": "bmm_relu", "tirx.noalias": True})
    Y = T.alloc_buffer((16, 128, 128), dtype="float32")
    for n, i, j, k in T.grid(16, 128, 128, 128):
      with T.sblock("Y"):
        vn, vi, vj, vk = T.axis.remap("SSSR", [n, i, j, k])
        with T.init():
          Y[vn, vi, vj] = T.float32(0)
        Y[vn, vi, vj] = Y[vn, vi, vj] + A[vn, vi, vk] * B[vn, vk, vj]
    for n, i, j in T.grid(16, 128, 128):
      with T.sblock("C"):
        vn, vi, vj = T.axis.remap("SSS", [n, i, j])
        C[vn, vi, vj] = T.max(Y[vn, vi, vj], T.float32(0))

sch = tvm.s_tir.Schedule(MyBmmRelu)
IPython.display.Code(sch.mod.script(), language="python")

# 数值正确性校验（与 NumPy 批量矩阵乘 + ReLU 对比）
a_np = np.random.rand(16, 128, 128).astype("float32")
b_np = np.random.rand(16, 128, 128).astype("float32")
c_ref = np.maximum(np.matmul(a_np, b_np), 0.0)

rt_lib = tvm.compile(MyBmmRelu, target="llvm")
a_tvm = tvm.runtime.tensor(a_np)
b_tvm = tvm.runtime.tensor(b_np)
c_tvm = tvm.runtime.tensor(np.empty((16, 128, 128), dtype="float32"))
rt_lib["bmm_relu"](a_tvm, b_tvm, c_tvm)
np.testing.assert_allclose(c_tvm.numpy(), c_ref, rtol=1e-4, atol=1e-4)
```

**逐行解析**：
- **第 10 行**：`Y = T.alloc_buffer((16, 128, 128), dtype="float32")` 在根块中声明中间张量 `Y`。
- **第 11–16 行**：`sblock("Y")` 完成 $16$ 个 $128 \times 128$ 矩阵乘的累加计算。`A[vn, vi, vk]` 与 `B[vn, vk, vj]` 共享批索引 `vn` 与归约索引 `vk`。
- **第 17–20 行**：`sblock("C")` 逐元素执行 ReLU。因为 `float32` 浮点加法不严格满足结合律，检验矩阵乘时设置 `rtol=1e-4, atol=1e-4` 以容忍不同求值次序带来的舍入误差。

{% enddetails %}

---

#### 目标程序与子任务 3.2（Schedule 变换）

题目给定的目标程序 `TargetModule` 如下：

```python
@tvm.script.ir_module
class TargetModule:
    @T.prim_func
    def bmm_relu(A: T.Buffer((16, 128, 128), "float32"), B: T.Buffer((16, 128, 128), "float32"), C: T.Buffer((16, 128, 128), "float32")) -> None:
        T.func_attr({"global_symbol": "bmm_relu", "tirx.noalias": True})
        Y = T.alloc_buffer([16, 128, 128], dtype="float32")
        for i0 in T.parallel(16):
            for i1, i2_0 in T.grid(128, 16):
                for ax0_init in T.vectorized(8):
                    with T.sblock("Y_init"):
                        n, i = T.axis.remap("SS", [i0, i1])
                        j = T.axis.spatial(128, i2_0 * 8 + ax0_init)
                        Y[n, i, j] = T.float32(0)
                for ax1_0 in T.serial(32):
                    for ax1_1 in T.unroll(4):
                        for ax0 in T.serial(8):
                            with T.sblock("Y_update"):
                                n, i = T.axis.remap("SS", [i0, i1])
                                j = T.axis.spatial(128, i2_0 * 8 + ax0)
                                k = T.axis.reduce(128, ax1_0 * 4 + ax1_1)
                                Y[n, i, j] = Y[n, i, j] + A[n, i, k] * B[n, k, j]
                for i2_1 in T.vectorized(8):
                    with T.sblock("C"):
                        n, i = T.axis.remap("SS", [i0, i1])
                        j = T.axis.spatial(128, i2_0 * 8 + i2_1)
                        C[n, i, j] = T.max(Y[n, i, j], T.float32(0))
```

**子任务 3.2 脚手架代码（五步变换模板）**：

```python
sch = tvm.s_tir.Schedule(MyBmmRelu)
# TODO: transformations
# Hints: you can use
# `IPython.display.Code(sch.mod.script(), language="python")`
# or `print(sch.mod.script())`
# to show the current program at any time during the transformation.

# Step 1. Get blocks
Y = sch.get_sblock("Y", func_name="bmm_relu")
...

# Step 2. Get loops
b, i, j, k = sch.get_loops(Y)
...

# Step 3. Organize the loops
k0, k1 = sch.split(k, ...)
sch.reorder(...)
sch.compute_at/reverse_compute_at(...)
...

# Step 4. decompose reduction
Y_init = sch.decompose_reduction(Y, ...)
...

# Step 5. vectorize / parallel / unroll
sch.vectorize(...)
sch.parallel(...)
sch.unroll(...)
...

IPython.display.Code(sch.mod.script(), language="python")
```

**可选结构等价性校验**：

```python
tvm.ir.assert_structural_equal(sch.mod, TargetModule)
print("Pass")
```

#### 逆向拆解 `TargetModule`：从 AST 结构反推调度序列

要让变换结果严格匹配 `TargetModule`，最系统的方法是先对比**变换前后的循环树拓扑结构**：

```text
[变换前：MyBmmRelu]                          [变换后：TargetModule]
├── for n (16) [serial]                      └── for i0 (16) [parallel]            <-- b 并行化
│   └── for i (128) [serial]                     └── for i1 (128) [serial]         <-- i 保持串行
│       └── for j (128) [serial]                     └── for i2_0 (16) [serial]    <-- j 拆分 128 = 16×8
│           └── for k (128) [serial]                     ├── for ax0_init (8) [vectorized]
│               └── sblock("Y") [init+update]            │   └── sblock("Y_init")   <-- decompose_reduction
└── for n (16) [serial]                                  ├── for ax1_0 (32) [serial] <-- k 拆分 128 = 32×4
    └── for i (128) [serial]                             │   └── for ax1_1 (4) [unroll]
        └── for j (128) [serial]                         │       └── for ax0 (8) [serial]
            └── sblock("C")                              │           └── sblock("Y_update")
                                                         └── for i2_1 (8) [vectorized]
                                                             └── sblock("C")        <-- 算子融合入 i2_0
```

从右图可以精确读出全部 5 项结构决策：
1. **维数拆分因子**：
   - `j` 轴：$128 = 16 \times 8 \implies$ `j0, j1 = sch.split(j, factors=[None, 8])`（`j0` 范围 `16`，`j1` 范围 `8`）；
   - `k` 轴：$128 = 32 \times 4 \implies$ `k0, k1 = sch.split(k, factors=[None, 4])`（`k0` 范围 `32`，`k1` 范围 `4`）。
2. **循环重排（`reorder`）**：
   在 `Y` 块中，把 `j1`（范围 `8`）下沉至 `k0, k1` 内部，顺序变为 `(b, i, j0, k0, k1, j1)`。
3. **生产者-消费者融合（`reverse_compute_at` 或 `compute_at`）**：
   `C` 块与 `Y` 块共享外层三循环 `(b, i, j0)`。因为 `Y` 的全部归约轴 `(k0, k1)` 均位于 `j0` 内部，每完成一次 `j0` 迭代，`Y[b, i, j0*8 : j0*8+8]` 这 8 个元素的归约结果就已完全就绪——因此 `sch.reverse_compute_at(C, j0)` 在语义上完全合法，并自动在 `j0` 内为 `C` 生成一个长度为 `8` 的空间内循环。
4. **归约分解（`decompose_reduction`）**：
   调用 `Y_init = sch.decompose_reduction(Y, k0)`，指定归约分界循环为最外层归约轴 `k0`。调度器会自动把 `Y` 的 `T.init()` 提取到 `k0` 之前、仍然位于 `j0` 内部，并为其复制 `k0` 之下的空间循环 `j1`（长度 `8`），生成 `sblock("Y_init")` 与 `sblock("Y_update")` 两个独立块。
5. **循环标注（`parallel` / `unroll` / `vectorize`）**：
   - 外层批维 `b` $\to$ `sch.parallel(b)`；
   - `Y_init` 的最内层循环（长度 `8`）$\to$ `sch.vectorize(...)`；
   - `Y_update` 的内层归约分块 `k1`（长度 `4`）$\to$ `sch.unroll(k1)`（**特别注意**：`TargetModule` 中 `Y_update` 的最内层 `ax0` 保持 `T.serial(8)`，并未调用 `vectorize`！）；
   - `C` 的最内层循环（长度 `8`）$\to$ `sch.vectorize(...)`。

<div class="callout" markdown="1">
**为什么这一组变换能带来数量级的性能提升？——CPU 硬件微架构剖析**

1. **消除 `B` 矩阵的大跨步访存（Stride-128 $\to$ Stride-1）**：
   在原始 `(n, i, j, k)` 顺序下，最内层 `k` 每递增 1，`B[n, k, j]` 的地址跳跃 $128 \times 4 = 512\text{ B}$（跨越 8 条 64-byte Cache Line），导致严重的 L1 Cache 缺失与硬件预取失效。经过 `reorder(b, i, j0, k0, k1, j1)` 后，最内层 `j1` 递增 1 时：
   - `A[n, i, k]` 与 `j1` 无关，为**循环不变量**（加载一次广播复用 8 次）；
   - `B[n, k, j0*8 + j1]` 步长为 **1 个 `float32`（4 字节连续访存）**，8 个连续元素恰好占 32 字节（半条 Cache Line / 1 个 256-bit AVX2 向量寄存器）；
   - `Y[n, i, j0*8 + j1]` 同样连续访存，并在整个 `k` 归约期间反复命中 L1 缓存或直接驻留寄存器。
2. **算子融合把中间缓冲活跃工作集压缩 $32{,}768\times$**：
   变换前，必须先算完整个 `Y`（$16 \times 128 \times 128 \times 4\text{ B} = 1\text{ MiB}$，远超单核 L1D 缓存 32–48 KiB），全部写回 L2/L3 后再重新读出算 ReLU。融合到 `j0` 后，每次只计算 **8 个 `float32` = 32 字节**的 `Y` 瓦片，立即向量化执行 ReLU 写入 `C`，彻底消除中间结果的内存往返带宽浪费。
3. **归约分解与循环展开释放流水线吞吐**：
   `decompose_reduction` 将原本每次内层循环都要判断的 `if k == 0` 移出热循环，并使 `Y_init` 能用单条 256-bit SIMD 指令完成 8 元素清零；`T.unroll(4)` 在 `k1` 维展开 4 步，既减少循环分支指令，又让 LLVM 能在 4 次独立的 `A` 广播 + `B` 向量加载 + FMA 累加之间进行指令调度，有效隐藏现代 CPU 4–5 周期的 FMA 延迟。
4. **零冲突线程并行**：
   `T.parallel(16)` 将 16 个完全独立的 batch 分发给多个 CPU 核心，零同步、零伪共享（每个 batch 占据 $64\text{ KiB}$，严格按 64-byte Cache Line 对齐）。
</div>

{% details 参考解答与逐行解析（子任务 3.2：严格通过 assert_structural_equal 的两种等价方案） %}

#### 方案 A：遵循题目五步提示（从 `Y` 出发 + `reverse_compute_at`）

```python
sch = tvm.s_tir.Schedule(MyBmmRelu)

# Step 1. Get blocks
Y = sch.get_sblock("Y", func_name="bmm_relu")
C = sch.get_sblock("C", func_name="bmm_relu")

# Step 2. Get loops
b, i, j, k = sch.get_loops(Y)

# Step 3. Organize the loops
j0, j1 = sch.split(j, factors=[None, 8])
k0, k1 = sch.split(k, factors=[None, 4])
sch.reorder(b, i, j0, k0, k1, j1)
sch.reverse_compute_at(C, j0)

# Step 4. decompose reduction
Y_init = sch.decompose_reduction(Y, k0)

# Step 5. vectorize / parallel / unroll
_, _, _, j1_init = sch.get_loops(Y_init)
_, _, _, c_j1 = sch.get_loops(C)
sch.parallel(b)
sch.vectorize(j1_init)
sch.unroll(k1)
sch.vectorize(c_j1)

IPython.display.Code(sch.mod.script(), language="python")

# 结构等价性校验
tvm.ir.assert_structural_equal(sch.mod, TargetModule)
print("Pass")
```

**逐步 AST 演化验证**：
- **Step 3 后**：`Y` 的外层循环为 `(b:16, i:128, j0:16)`，内层归约循环为 `(k0:32, k1:4, j1:8)`；`reverse_compute_at(C, j0)` 将 `C` 移至 `j0` 末尾，并为其生成新的长度 8 的内循环（`sch.get_loops(C)` 返回长度为 4 的元组，末尾即该内循环 `c_j1`）。
- **Step 4 后**：`sch.decompose_reduction(Y, k0)` 在 `k0` 之前插入 `Y_init` 及其空间内循环 `j1_init`（长度 8），`Y` 原位变为 `Y_update`（保留 `k0, k1, j1`）。
- **Step 5 后**：`b` 标记 `parallel`，`j1_init` 标记 `vectorized`，`k1` 标记 `unroll`，`j1` 保持 `serial`，`c_j1` 标记 `vectorized`——与 `TargetModule` 在每个节点、循环范围、标注类型、缓冲区读写区域与表达式树上**100% 结构同构**！

---

#### 方案 B：从消费者 `C` 出发 + `compute_at`（还原 `TargetModule` 的原始变量命名）

如果你仔细观察 `TargetModule` 中的循环变量名——`i0, i1, i2_0, i2_1` 与 `ax0_init, ax1_0, ax1_1, ax0`——会发现这正是从 `C` 出发、使用 `compute_at(Y, i2_0)` 自动命名生成的！写法同样简洁：

```python
sch = tvm.s_tir.Schedule(MyBmmRelu)

Y = sch.get_sblock("Y", func_name="bmm_relu")
C = sch.get_sblock("C", func_name="bmm_relu")

# 从 C 的循环出发拆分 j 维，并把 Y 拉入 i2_0 内
i0, i1, i2 = sch.get_loops(C)
i2_0, i2_1 = sch.split(i2, factors=[None, 8])
sch.compute_at(Y, i2_0)

# 取出 Y 在 i2_0 内部生成的两个循环：ax0 (j 的 8 瓦片), ax1 (k 的 128 归约)
_, _, _, ax0, ax1 = sch.get_loops(Y)
ax1_0, ax1_1 = sch.split(ax1, factors=[None, 4])
sch.reorder(ax1_0, ax1_1, ax0)

# 归约分解与循环标注
Y_init = sch.decompose_reduction(Y, ax1_0)
_, _, _, ax0_init = sch.get_loops(Y_init)

sch.parallel(i0)
sch.vectorize(ax0_init)
sch.unroll(ax1_1)
sch.vectorize(i2_1)

tvm.ir.assert_structural_equal(sch.mod, TargetModule)
print("Pass")
```

**关键洞见**：`tvm.ir.assert_structural_equal` 执行的是 AST 级别的 $\alpha$-等价比较（忽略绑定变量名差异，严格校验循环树结构、迭代范围、块读写语义、表达式与标注种类）。因此**方案 A 与方案 B 均能严格通过 `assert_structural_equal`**，理解这两条对偶路径有助于在面对复杂多算子图时灵活选择 `compute_at`（消费者驱动）或 `reverse_compute_at`（生产者驱动）。

{% enddetails %}

---

### 构建与性能评测

最后，将原始模块 `MyBmmRelu` 与变换后的模块 `sch.mod` 分别编译到 LLVM 后端，并使用 TVM 内置的 `time_evaluator`（自动执行预热并多轮统计以剔除冷启动抖动）对比端到端执行耗时：

```python
before_rt_lib = tvm.compile(MyBmmRelu, target="llvm")
after_rt_lib = tvm.compile(sch.mod, target="llvm")
a_tvm = tvm.runtime.tensor(np.random.rand(16, 128, 128).astype("float32"))
b_tvm = tvm.runtime.tensor(np.random.rand(16, 128, 128).astype("float32"))
c_tvm = tvm.runtime.tensor(np.random.rand(16, 128, 128).astype("float32"))
after_rt_lib["bmm_relu"](a_tvm, b_tvm, c_tvm)
before_timer = before_rt_lib.mod.time_evaluator("bmm_relu", tvm.cpu())
print("Before transformation:")
print(before_timer(a_tvm, b_tvm, c_tvm))

f_timer = after_rt_lib.mod.time_evaluator("bmm_relu", tvm.cpu())
print("After transformation:")
print(f_timer(a_tvm, b_tvm, c_tvm))
```

<div class="callout" markdown="1">
**性能量级与计算量核算**

本次 `bmm_relu` 的浮点乘加总计算量为：
$$\text{FLOPs} = 2 \times 16 \times 128 \times 128 \times 128 = 67{,}108{,}864 \approx 67.1\text{ MFLOPs}$$
在常见多核 x86/ARM CPU 上，原始单线程未优化版本因 `B` 跨步访存与无 SIMD 往往耗时数毫秒至十余毫秒（约 5–15 GFLOP/s 以下）；应用上述变换后通常可获得 **10$\times$–40$\times$ 以上加速**（耗时降至亚毫秒级）。
</div>

{% details 深度推导与自测思考题：为什么 TargetModule 中 ax0 仍是 T.serial(8)？若继续优化还能做什么？ %}

**问题 1**：在 `TargetModule` 中，`Y_init` 和 `C` 的长度 8 内循环都显式标注了 `T.vectorized(8)`，为何 `Y_update` 的最内层 `for ax0 in T.serial(8):` 却是 `serial`？如果给它也加上 `sch.vectorize(j1)` 会怎样？

**解答**：
- `TargetModule` 只是教学中给定的一个特定目标模板，并非该硬件上的理论最优解。
- 对 `Y_update` 的 `j1`（即 `ax0`）而言，由于 `A[n, i, k]` 与 `j1` 无关、`B[n, k, j0*8 + j1]` 和 `Y[n, i, j0*8 + j1]` 均按 `j1` 连续寻址且无循环携带依赖，**显式调用 `sch.vectorize(j1)` 完全合法**，且能把内层 8 次标量乘加直接降低为一条 `<8 x float>` 的 SIMD 广播乘加（如 x86 AVX2 `vbroadcastss` + `vfmadd231ps`），不再依赖 LLVM 自动向量化器（Auto-Vectorizer）的启发式判断，实测往往还能进一步提速。

**问题 2**：当前调度仅在 `j` 维做了 `16 × 8` 的一维分块（每个输出瓦片为 $1 \times 8$），若想进一步提高计算访存比（Arithmetic Intensity），还能从哪些维度改进？

**解答**：
1. **二维寄存器微核分块（Register Blocking on `i` × `j`）**：
   目前每计算 $1 \times 8$ 的输出瓦片，每步 `k` 需加载 $1$ 个 `A` 元素和 $8$ 个 `B` 元素（共 9 次标量加载、8 次 FMA，比例约 $0.89$ FMA/load）。若将 `i` 维也拆分为 `i0, i1`（例如 $i_1 = 4$ 或 $6$），令内层维护 $4 \times 8$ 或 $6 \times 16$ 的累加器寄存器瓦片，每步 `k` 加载 $4$ 个 `A` 元素和 $8$ 个 `B` 元素即可完成 $4 \times 8 = 32$ 次 FMA（比例升至 $2.67$ FMA/load，算术强度提升 $3\times$！）。
2. **输入矩阵打包（Data Packing / `cache_read`）**：
   对于更大的矩阵（例如 $M, N, K \ge 512$），可通过 `sch.cache_read` + `transform_layout` 将 `B` 预先重排为 `[N, K, j0, j1]` 分块连续布局，彻底消除 TLB 缺失和 Cache Set 冲突。
3. **缩减中间缓冲 `Y` 的物理内存占用**：
   融合进 `j0` 后，实际上 `Y` 在任意时刻仅需 8 个 `float32` 的活跃存储，但当前 `Y = T.alloc_buffer([16, 128, 128])` 仍在函数入口分配了完整 $1\text{ MiB}$ 空间；后续结合 `sch.compute_inline` 或存储折叠（`storage_flatten` / 局部缓冲 `cache_write` 下沉至 `j0` 内）可将 `Y` 的实际分配缩减到局部寄存器/栈上的 32 字节。

{% enddetails %}
