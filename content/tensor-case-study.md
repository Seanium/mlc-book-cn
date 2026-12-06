本节通过一个完整的实战案例——融合了矩阵乘法与 ReLU 激活的元张量函数 `mm_relu`——系统介绍 Apache TVM 中的张量程序抽象 **TensorIR**，并演示如何借助增量式调度变换（Schedule）、编译运行与性能剖析，在统一表示下派生出不同硬件局部性特征的实现变体。

## 安装依赖包

在本课程中，我们将使用开源机器学习编译框架 TVM 的最新开发特性。可以通过以下命令安装为 MLC 课程预打包的版本：

```bash
python -m pip install --pre -U -f https://mlc.ai/wheels mlc-ai-nightly-cpu
```

## 引言

![线性层与 ReLU 激活的张量函数变换](/assets/images/tensor_func_linear_relu.png)

在开始本节内容之前，让我们先回顾机器学习编译（MLC）过程的核心原则：绝大多数 MLC 流程都可以被视为**张量函数之间的变换**。我们在后续课程中主要致力于回答以下两个核心问题：

- 有哪些可行的抽象方式可以用来表示张量函数？
- 张量函数之间有哪些可行的变换方式？

今天我们将聚焦于**元张量函数（primitive tensor functions）**，覆盖上述问题中的重要组成部分。

## 学习一种张量程序抽象——TensorIR

此前我们已经了解了元张量函数的概念，并讨论了张量程序抽象的整体思想。

现在，我们准备学习一种具体的张量程序抽象实例——**TensorIR**。TensorIR 是主流机器学习编译框架之一 Apache TVM 中使用的张量程序抽象。

```python
import tvm
from tvm.ir.module import IRModule
from tvm.script import tirx as T
import numpy as np
```

张量程序抽象的主要目的，是表示循环结构以及相应的硬件加速选择，例如多线程并行、专用硬件指令的使用以及内存访问模式。

为了便于阐述，让我们采用以下两步张量计算序列作为引导示例。

具体来说，给定两个 $128 \times 128$ 的矩阵 $A$ 和 $B$，我们执行如下两步张量计算：

- $Y_{i, j} = \sum_k A_{i, k} \times B_{k, j}$
- $C_{i, j} = \mathrm{relu}(Y_{i, j}) = \max(Y_{i, j}, 0)$

上述计算对应神经网络中最常见的一类元张量函数——**带 ReLU 激活的线性层**。作为起点，我们可以先用 NumPy 中的数组计算来实现这两个操作：

```python
dtype = "float32"
a_np = np.random.rand(128, 128).astype(dtype)
b_np = np.random.rand(128, 128).astype(dtype)
# a @ b is equivalent to np.matmul(a, b)
c_mm_relu = np.maximum(a_np @ b_np, 0)
```

在底层，NumPy 会调用外部计算库（如 OpenBLAS）以及自身用底层 C 语言编写的实现来执行这些计算。

从张量程序抽象的视角来看，我们希望穿透这些高层数组运算，看清它们**底层（under the hood）**的实现细节。具体而言，我们要追问：实现这些对应计算究竟有哪些可能的方式？

为了清晰地展示底层细节，我们将使用 NumPy API 的一个受限子集来编写示例——我们称之为**底层 NumPy（low-level NumPy）**，它遵循以下约定：

- 在必要时使用显式循环代替高层数组函数，以展示可能的循环计算形态。
- 在可能的情况下，始终通过 `numpy.empty` 显式分配数组，并将其作为参数传递。

需要注意的是，这并不是日常编写 NumPy 程序的典型风格，但它非常贴近底层真实发生的过程——绝大多数实际部署方案都会将内存分配与计算解耦；而具体的算子库则会采用不同形式的循环与算术运算来完成计算，当然它们通常是用更底层的语言（例如 `C`）实现的。

```python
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
```

上面的程序给出了实现 `mm_relu` 操作的一种方式。该程序包含两个阶段：首先分配一个中间存储缓冲区 $Y$，并将矩阵乘法的结果存入其中；随后在第二组 `for` 循环中计算 ReLU。你可能会立刻注意到，这绝不是实现 `mm_relu` 的唯一方式，甚至很可能也不是你脑海中第一时间想到的写法。

尽管如此，它确实是 `mm_relu` 的一种合法实现。我们可以将其计算结果与最初的高层数组计算结果进行对比，以验证代码正确性。我们会在本节后半部分回过头来探讨其他可能的实现变体。

```python
c_np = np.empty((128, 128), dtype=dtype)
lnumpy_mm_relu(a_np, b_np, c_np)
np.testing.assert_allclose(c_mm_relu, c_np, rtol=1e-5)
```

以上示例代码展示了如何写出 `mm_relu` 的一种**底层实现**。当然，由于 Python 解释器的开销，这段代码本身的运行速度会慢得多；但它已经完整包含了我们在真实世界高性能实现中会用到的全部核心要素：

- 多维缓冲区（数组）。
- 遍历数组维度的循环。
- 在循环体内执行的计算语句。

有了底层 NumPy 的示例作为参照，现在我们就可以正式引入 TensorIR。下面的代码块展示了 `mm_relu` 的 TensorIR 实现。这段代码使用一种名为 **TVMScript** 的语言编写，它是嵌入在 Python 抽象语法树（AST）中的领域特定方言。

```python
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

将 NumPy 代码与 TensorIR 代码并排对照、逐一检查对应元素会非常有帮助。接下来我们将逐项详细剖析。

![TensorIR 与低层 NumPy 实现元素一一对照](/assets/images/tensor_func_and_numpy.png)

我们先从 NumPy 与 TensorIR 之间存在直接对应关系的元素入手，然后再回头剖析那些 NumPy 程序中不存在的附加元素。

### 函数参数与缓冲区

首先观察函数参数。TensorIR 中的函数参数与 NumPy 函数的参数集合一一对应：

```python
# TensorIR
def mm_relu(A: T.Buffer((128, 128), "float32"),
            B: T.Buffer((128, 128), "float32"),
            C: T.Buffer((128, 128), "float32")):
    ...
# numpy
def lnumpy_mm_relu(A: np.ndarray, B: np.ndarray, C: np.ndarray):
    ...
```

在这里，`A`、`B` 和 `C` 均采用了名为 `T.Buffer` 的类型标注，其形状参数为 `(128, 128)`，数据类型为 `float32`。这些附加的静态信息有助于后续 MLC 流程针对特定形状与数据类型生成特化代码。

类似地，TensorIR 在分配中间结果时同样使用缓冲区类型：

```python
# TensorIR
Y = T.alloc_buffer((128, 128), dtype="float32")
# numpy
Y = np.empty((128, 128), dtype="float32")
```

### For 循环迭代

循环迭代结构也存在直接对应关系。`T.grid` 是 TensorIR 提供的语法糖，用于简洁地书写多层嵌套迭代器：

```python
# TensorIR
for i, j, k in T.grid(128, 128, 128):

# numpy
for i in range(128):
    for j in range(128):
        for k in range(128):
```

### 计算块（Computational Block）

两者最主要的差异之一体现在计算语句上：TensorIR 引入了一个额外的结构，称为 `T.sblock`（计算块）。

```python
# TensorIR
with T.sblock("Y"):
    vi = T.axis.spatial(128, i)
    vj = T.axis.spatial(128, j)
    vk = T.axis.reduce(128, k)
    with T.init():
        Y[vi, vj] = T.float32(0)
    Y[vi, vj] = Y[vi, vj] + A[vi, vk] * B[vk, vj]

# coressponding numpy code
vi, vj, vk = i, j, k
if vk == 0:
    Y[vi, vj] = 0
Y[vi, vj] = Y[vi, vj] + A[vi, vk] * B[vk, vj]
```

**计算块（block）**是 TensorIR 中最基本的计算单元。值得注意的是，与普通 NumPy 代码相比，计算块携带了一些额外的元信息：每个块都包含一组**块轴（block axes）**（如 `vi, vj, vk`）以及围绕这些块轴定义的计算语句。

```python
vi = T.axis.spatial(128, i)
vj = T.axis.spatial(128, j)
vk = T.axis.reduce(128, k)
```

上面三行代码按如下语法声明了块轴的**关键属性**：

```text
[block_axis] = T.axis.[axis_type]([axis_range], [mapped_value])
```

这三行声明包含以下三方面信息：

- 它们定义了 `vi`、`vj`、`vk` 应当绑定到何处（在此例中分别绑定到外层循环变量 `i`、`j`、`k`）。
- 它们声明了 `vi`、`vj`、`vk` 原本应覆盖的迭代范围（即 `T.axis.spatial(128, i)` 中的 `128`）。
- 它们声明了迭代器的语义属性（`spatial` 空间轴、`reduce` 规约轴）。

让我们逐一梳理这些属性。首先是绑定关系：`vi = T.axis.spatial(128, i)` 在语义上等价于 `vi = i`。参数 `[axis_range]` 指定了 `[block_axis]` 的预期取值范围，例如 `vi = T.axis.spatial(128, i)` 中的 `128` 表明 `vi` 应当遍历 `range(0, 128)`。

### 块轴属性

现在让我们进一步深入考察块轴属性。这些轴属性标记了迭代轴与所执行计算之间的依赖关系。下图总结了计算块 `Y` 的块（迭代）轴及其读写区域关系。注意，严格来说该计算块是在对 `Y` 执行（规约）更新操作；由于此处并不需要来自其他计算块的 `Y` 值，我们暂时将其标记为“写（write）”。

![TensorIR 计算块（Block）轴属性与读写区域关系](/assets/images/tensor_ir_block_axis.png)

在我们的例子中，计算块 `Y` 通过读取 `A[vi, vk]` 和 `B[vk, vj]` 的值，并对所有可能的 `vk` 求和，最终算出 `Y[vi, vj]`。具体而言，如果我们固定 `vi`、`vj` 为 `(0, 1)`，并对 `vk in range(0, 128)` 执行该块，就能独立于其他位置（即其他 `vi, vj` 取值）完整计算出 `Y[0, 1]`（进而算出对应的 `C[0, 1]`）。

可以看到，对于任意固定的一组 `vi` 和 `vj`，该计算块在 `Y` 的某个空间位置（`Y[vi, vj]`）上产生一个点值，且与 `Y` 中其他位置（不同 `vi, vj` 取值）完全独立。因此，我们称 `vi`、`vj` 为**空间轴（spatial axes）**，因为它们直接对应计算块所写入缓冲区的空间位置索引；而参与归约累加的轴（`vk`）则被称为**规约轴（reduce axes）**。

### 为什么要在计算块中保存额外信息

一个至关重要的洞察是：这些附加信息（块轴范围及其属性）使计算块在迭代语义上实现了**自包含（self-contained）**——也就是说，计算块自身就完整刻画了它需要完成的迭代空间，而不再隐式依赖外层的循环嵌套 `i`、`j`、`k`。

同时，块轴信息还提供了验证机制，帮助我们校验用于驱动该计算的外部循环是否正确。例如，下面这段代码将会触发错误，因为计算块期望一个长度为 `128` 的迭代器，但我们却将其绑定到了长度仅为 `127` 的 `for` 循环上：

```python
# wrong program due to loop and block iteration mismatch
for i in range(127):
    with T.sblock("C"):
        vi = T.axis.spatial(128, i)
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^
        error here due to iterator size mismatch
        ...
```

这些额外信息同样对后续的机器学习编译分析至关重要。例如，我们始终可以安全地在**空间轴**上执行并行化，而在**规约轴**上进行并行化则需要采用专门的策略（如局部累加与归约合并）。

### 块轴绑定的语法糖

当每个块轴都直接一对一映射到某个外层循环迭代器时，我们可以使用 `T.axis.remap` 在一行内简洁地完成块轴声明：

```python
# SSR means the properties of each axes are "spatial", "spatial", "reduce"
vi, vj, vk = T.axis.remap("SSR", [i, j, k])
```

上述语句等价于：

```python
vi = T.axis.spatial(range_of_i, i)
vj = T.axis.spatial(range_of_j, j)
vk = T.axis.reduce(range_of_k, k)
```

因此，我们也可以将整个程序改写如下：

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

### 函数属性与装饰器

至此，我们已经覆盖了 TensorIR 中的大部分要素。接下来，我们来了解脚本中其余的组成部分。

函数属性语句包含了关于该函数的额外元信息：

```python
T.func_attr({"global_symbol": "mm_relu", "tirx.noalias": True})
```

其中，`global_symbol` 对应导出函数的全局符号名称，而 `tirx.noalias`（旧版本中写作 `tir.noalias`）表示该函数的所有缓冲区内存区域互不重叠（无指针别名）。现阶段你可以先放心跳过这些属性，它们不会影响对高层核心概念的理解。

两个装饰器 `@tvm.script.ir_module` 和 `@T.prim_func` 用于指明对应代码块的 IR 类型。

`@tvm.script.ir_module` 表明 `MyModule` 是一个 `IRModule` 对象。在机器学习编译中，`IRModule` 是用于容纳一组张量函数的容器对象。

```python
type(MyModule)
```

```python
type(MyModule["mm_relu"])
```

到目前为止，我们看到的 `IRModule` 都只包含单个张量函数。实际上，MLC 流程中的 `IRModule` 可以同时容纳多个张量函数。以下代码块展示了一个包含两个函数（`mm` 与 `relu`）的 `IRModule` 示例：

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

### 本节小结

目前我们已经完整走读了一个 TensorIR 程序实例，并涵盖了其中最核心的要素，包括：

- 函数参数与中间临时存储的缓冲区声明。
- `for` 循环迭代结构。
- 计算块（Block）以及块轴属性。

本节通过一个具体实例介绍了 MLC 中最常见的 TensorIR 语法构成。TensorIR 实际包含的元素远不止本节所述，但这些核心内容已经足以帮我们开启 MLC 之旅；其余新元素我们将在后续章节遇到时逐一展开。

## 程序变换（Transformation）

上一节我们学习了 TensorIR 及其核心要素。现在，让我们进入所有 MLC 流程的真正核心——**元张量函数的程序变换**。

在上一节中，我们给出了使用底层 NumPy 编写 `mm_relu` 的一个示例。但在实践中，同一功能存在多种不同的实现方式，而每种实现都可能带来截然不同的运行性能。

我们将在后续章节深入探讨性能差异背后的机理，以及如何系统性地利用这些变体。在本节中，我们先聚焦于如何通过程序变换自动派生出不同的实现变体。

```python
def lnumpy_mm_relu_v2(A: np.ndarray, B: np.ndarray, C: np.ndarray):
    Y = np.empty((128, 128), dtype="float32")
    for i in range(128):
        for j0 in range(32):
            for k in range(128):
                for j1 in range(4):
                    j = j0 * 4 + j1
                    if k == 0:
                        Y[i, j] = 0
                    Y[i, j] = Y[i, j] + A[i, k] * B[k, j]
    for i in range(128):
        for j in range(128):
            C[i, j] = max(Y[i, j], 0)

c_np = np.empty((128, 128), dtype=dtype)
lnumpy_mm_relu_v2(a_np, b_np, c_np)
np.testing.assert_allclose(c_mm_relu, c_np, rtol=1e-5)
```

上述代码块展示了 `mm_relu` 的另一个略有差异的实现变体。对比原始程序可以看出两点变化：

- 我们将原来的 `j` 循环拆分为两个循环：`j0` 和 `j1`。
- 循环的迭代顺序发生了轻微调整。

如果使用传统方式要得到 `lnumpy_mm_relu_v2`，我们不得不从头重写一个新函数（或者手动复制粘贴再逐行修改）。而 TensorIR 引入了一个名为 **Schedule** 的辅助工具，使我们能够以编程方式系统地完成这类变换。

为了唤醒记忆，我们先再次查看当前 `MyModule` 的完整脚本内容：

```python
import IPython
IPython.display.Code(MyModule.script(), language="python")
```

现在我们可以开始动手进行代码变换。首先，以 `MyModuleWithAxisRemapSugar` 作为输入创建一个 `Schedule` 辅助类实例：

```python
sch = tvm.s_tir.Schedule(MyModuleWithAxisRemapSugar)
```

接着，我们执行以下操作获取指向计算块 `Y` 及其对应循环的句柄引用：

```python
block_Y = sch.get_sblock("Y", func_name="mm_relu")
i, j, k = sch.get_loops(block_Y)
```

现在可以进行第一步变换：将循环 `j` 拆分为两个循环，使内层循环的长度为 `4`。请注意，Schedule 变换是过程式的（in-place 修改内部状态）；如果你不小心把下面这个单元格执行了两次，将会收到变量 `j` 已不存在的报错。如果遇到这种情况，只需从创建 `sch` 的步骤重新运行即可。

```python
j0, j1 = sch.split(j, factors=[None, 4])
```

我们可以查看存储在 `sch.mod` 中的变换结果：

```python
IPython.display.Code(sch.mod.script(), language="python")
```

经过第一步变换后，我们新生成了两个循环 `j_0` 和 `j_1`，对应的迭代范围分别是 `32` 和 `4`。下一步则是重新排列这些循环的嵌套顺序：

```python
sch.reorder(j0, k, j1)
IPython.display.Code(sch.mod.script(), language="python")
```

可以看到，经过重排后的代码结构已经与 `lnumpy_mm_relu_v2` 非常接近。

### 派生另一个变体

接下来，我们再继续执行两步变换，从而得到又一个新的实现变体。首先，使用名为 `reverse_compute_at` 的调度原语，将计算块 `C` 移动到 `Y` 的某个内层循环之中：

```python
block_C = sch.get_sblock("C", "mm_relu")
sch.reverse_compute_at(block_C, j0)
IPython.display.Code(sch.mod.script(), language="python")
```

到目前为止，我们一直将规约的**初始化步骤**和**累加更新步骤**合并放在同一个计算块内部。这种合并形态为循环变换带来了极大便利（因为初始化与累加更新的外层循环 `i`、`j` 通常需要保持严格同步）。

在完成循环变换之后，我们可以将 `Y` 元素的初始化操作与规约累加更新分离开来。这可以通过 `decompose_reduction` 原语完成。（注：在后续编译流程中 TVM 也会隐式自动执行这一步骤；此处显式调用主要是为了直观观察分离后的最终效果。）

```python
sch.decompose_reduction(block_Y, k)
IPython.display.Code(sch.mod.script(), language="python")
```

最终变换得到的代码等价于以下底层 NumPy 实现：

```python
def lnumpy_mm_relu_v3(A: np.ndarray, B: np.ndarray, C: np.ndarray):
    Y = np.empty((128, 128), dtype="float32")
    for i in range(128):
        for j0 in range(32):
            # Y_init
            for j1 in range(4):
                j = j0 * 4 + j1
                Y[i, j] = 0
            # Y_update
            for k in range(128):
                for j1 in range(4):
                    j = j0 * 4 + j1
                    Y[i, j] = Y[i, j] + A[i, k] * B[k, j]
            # C
            for j1 in range(4):
                j = j0 * 4 + j1
                C[i, j] = max(Y[i, j], 0)

c_np = np.empty((128, 128), dtype=dtype)
lnumpy_mm_relu_v3(a_np, b_np, c_np)
np.testing.assert_allclose(c_mm_relu, c_np, rtol=1e-5)
```

### 本节总结与讨论

本节最核心的收获，是熟悉**增量式代码变换（incremental code transformations）**的编程范式。在我们的示例中，我们借助 `tvm.s_tir.Schedule`（即 TIR Schedule）这一辅助对象来逐步演化代码。

更重要的是，我们彻底免去了手动反复重写同一程序的不同变体（如 `lnumpy_mm_relu`、`lnumpy_mm_relu_v2` 和 `lnumpy_mm_relu_v3`）的繁琐工作。而计算块中保存的附加信息（块轴属性与范围），正是底层能够安全自动完成这些等价变换的根本原因。

## 构建与运行

到目前为止，我们只是在脚本层面观察了变换后的程序。接下来，我们将实际编译并运行 `IRModule` 中的张量函数。

首先，我们调用编译函数将 `IRModule` 转换为 `runtime.Module`（它代表一组可执行函数的集合）。其中，`target` 参数用于指定部署环境的详细信息。在这个例子中，我们指定 `llvm`，以便将程序编译到本地原生 CPU 平台。

当目标部署平台发生变化（例如 Android 手机）或需要启用特定指令集（例如 Intel Skylake 的 AVX-512）时，我们只需相应调整 `target` 参数即可。随着后续章节逐步部署到不同硬件环境，我们将进一步讨论各类 `target` 配置。

```python
rt_lib = tvm.compile(MyModule, target="llvm")
```

接下来，我们创建三个 TVM 张量（NDArray）对象，用于存放输入数据与输出结果：

```python
a_nd = tvm.runtime.tensor(a_np)
b_nd = tvm.runtime.tensor(b_np)
c_nd = tvm.runtime.tensor(np.empty((128, 128), dtype="float32"))
type(c_nd)
```

最后，我们从 `rt_lib` 中取出可执行函数，传入这三个数组参数运行它，并通过数值校验确认结果正确无误：

```python
func_mm_relu = rt_lib["mm_relu"]
func_mm_relu(a_nd, b_nd, c_nd)

np.testing.assert_allclose(c_mm_relu, c_nd.numpy(), rtol=1e-5)
```

我们已经成功编译并运行了原始的 `MyModule`。现在，同样对变换后的程序进行编译、执行与验证：

```python
rt_lib_after = tvm.compile(sch.mod, target="llvm")
rt_lib_after["mm_relu"](a_nd, b_nd, c_nd)
np.testing.assert_allclose(c_mm_relu, c_nd.numpy(), rtol=1e-5)
```

最后，让我们对比两者的运行耗时差异。`time_evaluator` 是 TVM 提供的基准测试辅助工具，可用于精确评测不同生成函数的执行性能：

```python
f_timer_before = rt_lib.mod.time_evaluator("mm_relu", tvm.cpu())
print("Time cost of MyModule %g sec" % f_timer_before(a_nd, b_nd, c_nd).mean)
f_timer_after = rt_lib_after.mod.time_evaluator("mm_relu", tvm.cpu())
print("Time cost of transformed sch.mod %g sec" % f_timer_after(a_nd, b_nd, c_nd).mean)
```

两版代码之间的运行耗时差异十分显著。让我们快速剖析一下导致性能差异的潜在因素。首先，再次回顾这两版代码的具体实现：

```python
import IPython
IPython.display.Code(MyModule.script(), language="python")
```

```python
IPython.display.Code(sch.mod.script(), language="python")
```

![现代计算机体系结构中的多级存储层次](/assets/images/cpu_arch.png)

要理解为何不同的循环变体会带来显著的性能差异，我们需要回顾计算机体系结构中的一个基本事实：访问矩阵 `A` 和 `B` 中不同位置的内存，其速度并不是均匀一致的。现代 CPU 配备了多级缓存（Cache），数据必须先被加载到缓存中，CPU 才能高效访问。

尤为关键的是，访问已经驻留在缓存中的数据要快得多。CPU 采用的一项核心策略是按邻近区域批量抓取数据：当我们读取内存中的某个元素时，硬件会自动把它附近连续的一段数据（正式术语称为**缓存行，cache-line**）一并预取到缓存中。这样一来，当我们紧接着读取下一个相邻元素时，它早已位于缓存之中。因此，具有**连续内存访问模式**的代码通常会显著快于在内存不同区域随机跳跃访问的代码。

![张量函数循环重排后的局部性访存轨迹可视化](/assets/images/tensor_func_loop_order.png)

现在让我们结合上面的迭代可视化图，具体分析循环内部究竟发生了什么。在这项分析中，我们重点聚焦于最内层的两层循环：`k` 和 `j1`。图中的高亮区域标出了在某一个固定的 `k` 下，当我们遍历 `j1` 时，循环在 `Y`、`A` 和 `B` 三个矩阵中所触及的对应元素范围。

可以清晰地看到，`j1` 维度的迭代对矩阵 `B` 产生了**连续内存访问**——具体来说，`j1=0` 和 `j1=1` 所读取的元素在内存中彼此紧邻，从而大幅改善了缓存命中行为。此外，我们还将 `C` 的计算移动到了紧邻 `Y` 产出的位置，进一步提升了中间结果的缓存局部性。

当前的示例主要旨在展示：同一算子的不同代码变体能够带来实实在在的性能变化。进一步施加更多变换步骤还能把性能推向更高水平，这将在后续章节中深入展开。本练习的首要目标是让我们掌握程序变换工具，并切身体验程序变换所能释放的优化潜力。

### 练习

作为动手练习，请尝试不同的 `jfactor`（即 `j_factor`）取值，观察它们如何影响生成代码的运行性能：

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
# display the code below
IPython.display.Code(mod_transformed.script(), language="python")
```

## 创建与交互 TensorIR 的多种方式

在前面几节中，我们学习了 TensorIR 抽象以及对它执行程序变换的方法。TensorIR 引入了名为计算块（block）的附加结构，使我们能够高效分析并变换循环代码。一个自然而然的问题是：在实践中，创建和交互 TensorIR 函数的常见方式有哪些？

### 通过 TVMScript 直接编写 TensorIR

获取 TensorIR 函数的第一种方式，就是直接使用 TVMScript 编写函数，这也是我们在前面章节中所采用的方法。TVMScript 还允许在必要时省略部分冗余信息，例如 `T.axis.remap` 让我们可以省略显式的迭代器长度标注。

此外，TVMScript 也是在变换中途检视张量函数状态的得力工具。在某些调试场景下，我们可以将中间阶段的脚本打印出来，手动修改其中几行代码，再将其重新送回 MLC 流程中快速验证某种手工变换思路的效果，待验证有效后再固化为程序化的 MLC 变换流程。

### 使用张量表达式（Tensor Expression）生成 TensorIR 代码

在很多场景中，我们的开发起点是更高层的抽象，而非直接面向循环层面。因此，另一种获取 TensorIR 的常见方式是通过程序自动生成相应代码。

**张量表达式（Tensor Expression，简称 TE）**是一种领域特定语言，它通过类似数学表达式的 API 来描述一系列张量计算：

```python
from tvm import te
A = te.placeholder((128, 128), "float32", name="A")
B = te.placeholder((128, 128), "float32", name="B")
k = te.reduce_axis((0, 128), "k")
Y = te.compute((128, 128), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name="Y")
C = te.compute((128, 128), lambda i, j: te.max(Y[i, j], 0), name="C")
```

这里 `te.compute` 的函数签名为 `te.compute(output_shape, fcompute)`，其中 `fcompute` 描述了对于给定的输出坐标索引，应当如何计算每个元素 `Y[i, j]` 的值：

```python
lambda i, j: te.sum(A[i, k] * B[k, j], axis=k)
```

上述 lambda 表达式刻画的正是 $Y_{ij} = \sum_k A_{ik} B_{kj}$ 这一数学定义。描述完计算逻辑之后，我们可以传入关心的参数列表来生成对应的 TensorIR 函数。在本例中，我们需要构造一个包含两个输入参数（`A`、`B`）和一个输出参数（`C`）的函数：

```python
te_func = te.create_prim_func([A, B, C]).with_attr({"global_symbol": "mm_relu"})
MyModuleFromTE = tvm.IRModule({"mm_relu": te_func})
IPython.display.Code(MyModuleFromTE.script(), language="python")
```

张量表达式 API 提供了一套便捷的工具，能够根据高层数学描述自动生成规范的 TensorIR 函数。

## 作为变换产物的 TensorIR 函数

在实践中，我们还会把 TensorIR 函数作为**程序变换的产物**来获得。例如，我们可以从两个独立的元张量函数（`mm` 和 `relu`）出发，施加程序化的算子融合变换，将它们“融合（fuse）”为单个元张量函数 `mm_relu`。我们将在后续章节详细介绍这一过程。

## 讨论

在本节末尾，让我们回顾一下目前学到的全部内容。我们已经看到，典型的 MLC 流程遵循一系列有序的程序变换。将基于 TensorIR 变换的流程与基于底层 NumPy 手写参考实现的开发流程做一番对比，颇具启发意义。

![标准软件开发与手动重写变体的流程](/assets/images/standard_process.png)

上图展示了传统的标准开发流程：我们必须不断重复“手动编写不同程序变体 →（对于编译型语言）编译构建 → 在目标平台上运行评测”的循环。

而 MLC 流程的核心差异（如下图所示）在于引入了 **`IRModule`（程序）之间的程序化变换**。因此，我们不仅可以通过直接开发（无论是手写代码还是自动生成代码）构造出初始程序，更能够通过对张量程序施加变换来系统地派生出丰富多样的实现变体。

程序变换是一项极其强大的工具，它显著降低了开发维护成本，并为整个优化流程引入了更高的自动化能力。本节从 TensorIR 的视角剖析了元张量函数这一抽象层级，未来我们还将从更多维度展开探讨。

![基于程序变换的机器学习编译（MLC）流程](/assets/images/mlc_process.png)

值得注意的是，**直接代码开发**与**程序变换**在工程实践中同等重要：我们依然可以充分发挥领域专家知识，手工设计与优化部分关键程序模块，再将其与基于变换的自动化方法有机结合。我们将在后续章节详细讨论如何融合这两种实践方式。

## 总结

- **TensorIR 抽象**
  - 包含循环、多维缓冲区等通用底层程序元素。
  - 引入了新的核心结构——**计算块（Block）**，用于自包含地封装循环计算的语义需求。
  - 可借助 TVMScript 在 Python AST 中直接构建与检视。
- 我们可以利用程序变换（`Schedule`）从同一原始定义派生出多种 TensorIR 实现变体。
- 通用的机器学习编译（MLC）工作流：**开发（Develop）→ 变换（Transform）→ 构建部署（Build）**。
