本节包含针对 TensorIR 的专项编程练习，涵盖两个部分：第一部分练习如何依据高层张量计算语义（如 NumPy 或 PyTorch）手工编写 TensorIR 程序（包括逐元素加法示例、广播加法以及二维卷积）；第二部分练习如何利用调度原语（`parallel`、`vectorize`、`unroll`、`split`、`reorder`、`compute_at`/`reverse_compute_at`、`decompose_reduction` 等）对批量矩阵乘法与 ReLU 融合算子进行程序变换与性能评测。

```python
import tvm
from tvm.ir.module import IRModule
from tvm.script import tirx as T
import numpy as np
import IPython
```

## 第一节：如何编写 TensorIR

在本节中，我们将尝试根据高层计算描述（例如 NumPy 或 PyTorch）手动编写 TensorIR。首先，我们给出一个逐元素加法函数的示例，以展示编写 TensorIR 函数的基本步骤。

### 示例：逐元素加法

首先，我们尝试使用 NumPy 编写一个逐元素加法函数。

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

在直接编写 TensorIR 之前，我们应先将高层计算抽象（例如 `ndarray + ndarray`）翻译为低层 Python 实现（即包含元素访问与基本运算的标准 `for` 循环）。

值得注意的是，输出数组（或缓冲区）的初始值并不总是 `0`。我们需要在实现中显式地对其进行写入或初始化，这一点对于归约算子（例如矩阵乘法 `matmul` 和卷积 `conv`）尤为重要。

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

现在我们更进一步：将低层 NumPy 实现翻译为 TensorIR，并将其计算结果与 NumPy 的结果进行对比验证。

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

至此，我们已经完成了这个 TensorIR 函数。接下来请花些时间完成下面的练习。

### 练习 1：广播加法（Broadcast Add）

请编写一个支持广播（broadcasting）机制的 TensorIR 函数，用于将两个数组相加。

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

请补全以下 `MyAdd` 模块，并运行代码以检验你的实现是否正确。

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

### 练习 2：二维卷积（2D Convolution）

接下来，我们来尝试一个更具挑战性的任务：图像处理中非常常见的二维卷积（2D convolution）。

以下是采用 NCHW 布局的二维卷积的数学定义：

$$\operatorname{Conv}[b, k, i, j] = \sum_{di, dj, q} A[b, q, \text{strides} \cdot i + di, \text{strides} \cdot j + dj] \cdot W[k, q, di, dj]$$

其中，`A` 表示输入张量，`W` 表示权重张量，`b` 是批（batch）索引，`k` 是输出通道索引，`i` 和 `j` 分别是输出图像的高度与宽度索引，`di` 和 `dj` 是卷积核权重的空间索引，`q` 是输入通道索引，`strides` 表示滤波器窗口的步长。

在本练习中，我们选取一个规模较小且简单的情形：`stride=1, padding=0`。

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

请补全以下 `MyConv` 模块，并运行代码以检验你的实现是否正确。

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

## 第二节：如何变换 TensorIR

在前面的课程中，我们学习到 TensorIR 不仅是一种编程语言，更是一种用于程序变换的抽象表示。在本节中，我们来练习对程序进行变换。我们将以 `bmm_relu`（`batched_matmul_relu`，批量矩阵乘法接 ReLU 激活）作为研究对象，它是 Transformer 等模型中常见算子的一种变体。

### `parallel`、`vectorize` 与 `unroll`

首先，我们介绍几个新的调度原语：`parallel`（并行化）、`vectorize`（向量化）和 `unroll`（循环展开）。这三个原语作用于循环之上，用于指示该循环的执行方式。示例如下：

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

### 练习 3：变换批量矩阵乘法程序

现在，让我们回到 `bmm_relu` 练习。首先来看 `bmm` 与 `relu` 的数学定义：

- $Y_{n, i, j} = \sum_k A_{n, i, k} \times B_{n, k, j}$
- $C_{n, i, j} = \operatorname{relu}(Y_{n, i, j}) = \max(Y_{n, i, j}, 0)$

现在轮到你编写 `bmm_relu` 的 TensorIR 实现了。下面提供低层 NumPy 函数作为提示：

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

在本练习中，我们将专注于把原始程序变换为一个特定的目标程序。请注意，由于硬件平台不同，该目标程序未必是最优实现；本练习的核心目的是帮助大家掌握如何通过调度原语将程序精确变换为期望的形式。目标程序如下所示：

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

你的任务是将原始程序变换为上述目标程序。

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

**可选步骤**：如果我们希望确保变换后的程序与给定的目标程序在结构上完全一致，可以使用 `assert_structural_equal` 进行校验。注意，这一步在本练习中是可选的——只要你能把程序**朝着目标结构**进行变换并获得性能提升，就已经达到练习目的。

```python
tvm.ir.assert_structural_equal(sch.mod, TargetModule)
print("Pass")
```

### 构建与性能评测

最后，我们可以编译并评测变换前后程序的执行性能。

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
