本章介绍如何将底层元张量函数（Primitive Tensor Functions）组织并串联为完整的端到端（End-to-End）神经网络模型执行流程，重点引入 TVM Relax 计算图抽象、`call_dps_packed` 目标传递调用构造、Dataflow Block 数据流块、外部运行时库集成以及参数绑定变换。

## 序言

![Linear ReLU 变换示意图](/assets/images/tensor_func_linear_relu.png)

机器学习编译（MLC）的大多数流程都可以看作张量函数（Tensor Function）之间的变换。在接下来的内容中，我们主要希望回答以下两个问题：

- 有哪些可行的抽象（Abstraction）可以用来表示张量函数？
- 在这些张量函数之间存在哪些可行的变换（Transformation）？

在上一讲中，我们聚焦于元张量函数（Primitive Tensor Functions）。在本讲中，我们将探讨如何构建端到端（End-to-End）的模型。

## 准备工作

首先，我们导入必要的依赖库并准备辅助工具。

```python
import tvm
from tvm.ir.module import IRModule
from tvm.script import tirx as T, relax as R
import numpy as np
from tvm import relax
import IPython
```

### 加载数据集

作为一个具体示例，我们将在 FashionMNIST 数据集上使用一个神经网络模型。以下代码从 `torchvision` 下载数据并将其准备为 NumPy 数组格式。

```python
import torchvision
import torch
test_data = torchvision.datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=torchvision.transforms.ToTensor()
)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=True)
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

img, label = next(iter(test_loader))
img = img.reshape(1, 28, 28).numpy()
```

我们可以绘制出待预测的图像样本。

```python
import matplotlib.pyplot as plt

plt.figure()
plt.imshow(img[0])
plt.colorbar()
plt.grid(False)
plt.show()
print("Class:", class_names[label[0]])
```

### 下载模型参数

```python
# Hide outputs
!wget https://github.com/mlc-ai/web-data/raw/main/models/fasionmnist_mlp_params.pkl
```

## 端到端模型集成

在本章中，我们将以下图所示的模型作为示例。这是一个由两个线性层（Linear）和一个 ReLU 激活函数组成的两层神经网络。为了保持简洁，我们省略了最后的 Softmax 层。虽然输出的得分未经归一化，但得分的最大值依然对应概率最高的类别。

![FashionMNIST MLP 模型结构图](/assets/images/e2e_fashionmnist_mlp_model.png)

让我们先回顾该模型的 NumPy 实现。

```python
def numpy_mlp(data, w0, b0, w1, b1):
    lv0 = data @ w0.T + b0
    lv1 = np.maximum(lv0, 0)
    lv2 = lv1 @ w1.T + b1
    return lv2
```

```python
import pickle as pkl
mlp_params = pkl.load(open("fasionmnist_mlp_params.pkl", "rb"))
res = numpy_mlp(img.reshape(1, 784),
                mlp_params["w0"],
                mlp_params["b0"],
                mlp_params["w1"],
                mlp_params["b1"])
print(res)
pred_kind = res.argmax(axis=1)
print(pred_kind)
print("NumPy-MLP Prediction:", class_names[pred_kind[0]])
```

上述示例代码展示了通过高层数组运算执行端到端模型推理的过程。

同样地，从 MLC 的视角出发，我们希望穿透这些高层数组计算的表面，看清其底层执行细节。

为了直观展示底层细节，我们再次使用底层风格（Low-level）的 NumPy 来编写示例：

- 在必要时使用显式循环代替数组算子函数，以展示可能的循环计算过程。
- 尽可能总是通过 `numpy.empty` 显式分配数组，并将它们作为参数传递。

下面的代码块展示了同一个模型的底层 NumPy 实现。

```python
def lnumpy_linear0(X: np.ndarray, W: np.ndarray, B: np.ndarray, Z: np.ndarray):
    Y = np.empty((1, 128), dtype="float32")
    for i in range(1):
        for j in range(128):
            for k in range(784):
                if k == 0:
                    Y[i, j] = 0
                Y[i, j] = Y[i, j] + X[i, k] * W[j, k]

    for i in range(1):
        for j in range(128):
            Z[i, j] = Y[i, j] + B[j]


def lnumpy_relu0(X: np.ndarray, Y: np.ndarray):
     for i in range(1):
        for j in range(128):
            Y[i, j] = np.maximum(X[i, j], 0)

def lnumpy_linear1(X: np.ndarray, W: np.ndarray, B: np.ndarray, Z: np.ndarray):
    Y = np.empty((1, 10), dtype="float32")
    for i in range(1):
        for j in range(10):
            for k in range(128):
                if k == 0:
                    Y[i, j] = 0
                Y[i, j] = Y[i, j] + X[i, k] * W[j, k]

    for i in range(1):
        for j in range(10):
            Z[i, j] = Y[i, j] + B[j]


def lnumpy_mlp(data, w0, b0, w1, b1):
    lv0 = np.empty((1, 128), dtype="float32")
    lnumpy_linear0(data, w0, b0, lv0)

    lv1 = np.empty((1, 128), dtype="float32")
    lnumpy_relu0(lv0, lv1)

    out = np.empty((1, 10), dtype="float32")
    lnumpy_linear1(lv1, w1, b1, out)
    return out

result =lnumpy_mlp(
    img.reshape(1, 784),
    mlp_params["w0"],
    mlp_params["b0"],
    mlp_params["w1"],
    mlp_params["b1"])

pred_kind = result.argmax(axis=1)
print("Low-level Numpy MLP Prediction:", class_names[pred_kind[0]])
```

## 在 TVMScript 中构建端到端 IRModule

有了底层 NumPy 示例作为参照，我们现在可以引入一种用于端到端模型执行的 MLC 抽象。下面的代码块展示了该模型的 TVMScript 实现。

```python
@tvm.script.ir_module
class MyModule:
    @T.prim_func
    def relu0(x: T.handle, y: T.handle):
        n = T.int64()
        X = T.match_buffer(x, (1, n), "float32")
        Y = T.match_buffer(y, (1, n), "float32")
        for i, j in T.grid(1, n):
            with T.sblock("Y"):
                vi, vj = T.axis.remap("SS", [i, j])
                Y[vi, vj] = T.max(X[vi, vj], T.float32(0))

    @T.prim_func
    def linear0(x: T.handle,
                w: T.handle,
                b: T.handle,
                z: T.handle):
        m, n, k = T.int64(), T.int64(), T.int64()
        X = T.match_buffer(x, (1, m), "float32")
        W = T.match_buffer(w, (n, m), "float32")
        B = T.match_buffer(b, (n, ), "float32")
        Z = T.match_buffer(z, (1, n), "float32")
        Y = T.alloc_buffer((1, n), "float32")
        for i, j, k in T.grid(1, n, m):
            with T.sblock("Y"):
                vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                with T.init():
                    Y[vi, vj] = T.float32(0)
                Y[vi, vj] = Y[vi, vj] + X[vi, vk] * W[vj, vk]
        for i, j in T.grid(1, n):
            with T.sblock("Z"):
                vi, vj = T.axis.remap("SS", [i, j])
                Z[vi, vj] = Y[vi, vj] + B[vj]

    @R.function
    def main(x: R.Tensor((1, "m"), "float32"),
             w0: R.Tensor(("n", "m"), "float32"),
             b0: R.Tensor(("n", ), "float32"),
             w1: R.Tensor(("k", "n"), "float32"),
             b1: R.Tensor(("k", ), "float32")):
        m, n, k = T.int64(), T.int64(), T.int64()
        with R.dataflow():
            lv0 = R.call_dps_packed("linear0", (x, w0, b0), R.Tensor((1, n), "float32"))
            lv1 = R.call_dps_packed("relu0", (lv0, ), R.Tensor((1, n), "float32"))
            out = R.call_dps_packed("linear0", (lv1, w1, b1), R.Tensor((1, k), "float32"))
            R.output(out)
        return out
```

上述代码包含两种不同类型的函数：上一讲中见过的元张量函数（`T.prim_func`），以及一种全新的 `R.function`（Relax 函数）。Relax 函数是一种用于表示高层神经网络执行的新型抽象。

同样地，将 TVMScript 代码与底层 NumPy 代码并排对照、逐一检查其中的对应元素会非常有帮助，接下来我们将详细剖析每一个组成要素。由于我们已经学习过元张量函数，因此这里重点关注高层执行部分。

![TVMScript 与底层 NumPy 代码并排对照](/assets/images/e2e_compare_to_lnumpy.png)

### 计算图视图

![TensorIR 计算图视图](/assets/images/e2e_computational_graph_call_tir.png)

使用“图”来可视化高层模型的执行通常非常有帮助。上图即为 `main` 函数的图视图：

- 图中的每个方框对应一个计算操作（Operation）。
- 有向箭头对应中间张量（Intermediate Tensors）的输入与输出流向。

我们在之前的课程中已经见过此类可视化表示。这种图本身就可以被视为一种抽象，在机器学习框架中通常被称为**计算图（Computational Graph）**。

### `call_dps_packed` 构造

你可能已经注意到，计算图中的每一步操作都包含一个 `R.call_dps_packed` 调用。正是这个构造将底层元张量函数引入了高层计算图中：

```python
lv0 = R.call_dps_packed(linear0, (x, w0, b0), (1, 128), dtype="float32")
```

为了解释 `R.call_dps_packed` 的语义，让我们来看它在底层 NumPy 中的等价实现：

```python
def lnumpy_call_dps_packed(prim_func, inputs, shape, dtype):
    res = np.empty(shape, dtype=dtype)
    prim_func(*inputs, res)
    return res
```

具体而言，`call_dps_packed` 接收一个元张量函数（`prim_func`）以及一组输入张量列表。随后它会分配一个输出张量 `res`，并将所有输入和该输出张量一同传递给 `prim_func`。当 `prim_func` 执行完毕、计算结果填充到 `res` 后，再将该结果返回。

需要注意的是，`lnumpy_call_dps_packed` 仅是用于说明 `R.call_dps_packed` 语义的参考实现。在实际系统中，底层可以采用多种不同方式来优化执行。例如，我们可以选择预先统一分配好所有输出张量的内存，然后再启动执行——我们将在后续章节中深入介绍这些内存规划技术。

一个很自然的问题是：为什么我们需要 `call_dps_packed` 构造？这是因为我们的元张量函数遵循如下调用约定（Calling Convention）：

```python
def low_level_prim_func(in0, in1, ..., out):
    # implementations
```

这种约定被称为**目标传递风格（Destination-Passing Style，简称 DPS）**。其核心思想是：输入张量和输出张量都在外部显式分配，再作为参数传入底层元函数。这种风格在底层算子库设计中十分常见，它使得高层框架可以自主掌控内存分配策略。需要注意的是，并非所有张量算子都能以这种风格表示（特别是那些输出形状依赖于输入数据内容的算子）。尽管如此，在工程实践中，只要可行，将底层函数编写为目标传递风格通常都非常有益。

虽然我们也可以通过显式分配中间结果并逐个调用函数的方式，将目标传递风格的函数拼装起来，但要把下面这样的代码直接转化为计算图形式却非常困难：

```python
def lnumpy_mlp(data, w0, b0, w1, b1):
    lv0 = np.empty((1, 128), dtype="float32")
    lnumpy_linear0(data, w0, b0, lv0)

    lv1 = np.empty((1, 128), dtype="float32")
    lnumpy_relu0(lv0, lv1)

    out = np.empty((1, 10), dtype="float32")
    lnumpy_linear1(lv1, w1, b1, out)
    return out
```

![底层 NumPy 直接连线的失败计算图尝试](/assets/images/e2e_computational_graph_numpy.png)

我们当然可以尝试一下。上图展示了一次“失败的尝试”：仅仅简单地把函数参数连到对应函数节点上，试图将 `lnumpy_mlp` 强行画成类似计算图的形式。

我们会发现，这样做丢失了前述计算图的若干优良性质。具体来说，标准计算图通常具备以下性质：

- 指向方框的每一条入边（Input Edge）都对应操作的输入。
- 从方框出发的每一条出边（Outgoing Edge）都对应操作的输出。
- 只要满足有向边的拓扑序（Topological Order），各个操作可以任意重排执行顺序。

当然，我们仍然可以通过区分输入边与输出边来扩展图的定义，但这会让围绕该抽象所编写的图变换（Transformations）变得复杂得多。

因此，回到 `call_dps_packed`，这里的核心洞察在于：我们希望把底层的内存分配以及显式写入细节隐藏起来。用更形式化的术语来说，我们希望计算图中的函数是**纯函数（Pure）**或**无副作用（Side-Effect Free）**的。

一个函数被称为**纯函数**或**无副作用**，当且仅当它只读取其输入并通过输出返回结果，而不会修改程序的其他任何部分（例如递增一个全局计数器或原地修改外部缓冲区）。

**`call_dps_packed`** 正是这样一种机制：它隐藏了调用底层元函数时的内存分配与原地写入细节，从而使这些调用能够以纯函数节点的形式暴露在高层计算图中。

我们同样可以在底层 NumPy 中直观体会 `call_dps_packed` 的作用。既然已经定义了 `lnumpy_call_dps_packed`，我们就可以把底层 NumPy 的执行代码重写如下：

```python
def lnumpy_mlp_with_call_dps_packed(data, w0, b0, w1, b1):
    lv0 = lnumpy_call_dps_packed(lnumpy_linear0, (data, w0, b0), (1, 128), dtype="float32")
    lv1 = lnumpy_call_dps_packed(lnumpy_relu0, (lv0, ), (1, 128), dtype="float32")
    out = lnumpy_call_dps_packed(lnumpy_linear1, (lv1, w1, b1), (1, 10), dtype="float32")
    return out

result = lnumpy_mlp_with_call_dps_packed(
    img.reshape(1, 784),
    mlp_params["w0"],
    mlp_params["b0"],
    mlp_params["w1"],
    mlp_params["b1"])

pred_kind = np.argmax(result, axis=1)
print("Low-level Numpy with CallTIR Prediction:", class_names[pred_kind[0]])
```

在实际部署中，最底层的实现仍然会包含显式内存分配，因此 `call_dps_packed` 的主要目的在于让我们在生成最终底层实现之前，能够继续在计算图层面顺畅地进行各种高层优化与变换。

### Dataflow Block（数据流块）

Relax 函数中的另一个重要元素是 `R.dataflow()` 作用域标注：

```python
with R.dataflow():
    lv0 = R.call_dps_packed("linear0", (x, w0, b0), R.Tensor((1, n), "float32"))
    lv1 = R.call_dps_packed("relu0", (lv0, ), R.Tensor((1, n), "float32"))
    out = R.call_dps_packed("linear0", (lv1, w1, b1), R.Tensor((1, k), "float32"))
    R.output(out)
```

这直接呼应了上一节关于**计算图**的讨论。回顾一下，理想情况下计算图中的每个操作都应当是无副作用的。

那么，如果我们仍然需要在程序中引入包含副作用的操作怎么办？数据流块（Dataflow Block）正是用于标记程序中**计算图区域**的手段。具体而言，在 Dataflow Block 内部，所有操作都必须是无副作用的；而在 Dataflow Block 外部，则允许存在带有副作用的操作。下面的程序展示了一个包含两个 Dataflow Block 的示例。

```python
@R.function
def main(x: R.Tensor((1, "m"), "float32"),
        w0: R.Tensor(("n", "m"), "float32"),
        b0: R.Tensor(("n", ), "float32"),
        w1: R.Tensor(("k", "n"), "float32"),
        b1: R.Tensor(("k", ), "float32")):
    m, n, k = T.int64(), T.int64(), T.int64()

    with R.dataflow():
        lv0 = R.call_dps_packed("linear0", (x, w0, b0), R.Tensor((1, n), "float32"))
        gv0 = R.call_dps_packed("relu0", (lv0, ), R.Tensor((1, n), "float32"))
        R.output(gv0)

    with R.dataflow():
        out = R.call_dps_packed("linear0", (gv0, w1, b1), R.Tensor((1, k), "float32"))
        R.output(out)
    return out
```

本课程的大多数章节都将只处理计算图（即 Dataflow Block 内部），但理解其背后的设计动机同样非常重要。

### 本节小结

到目前为止，我们已经完整走查了一个 Relax 程序的实例，并涵盖了其中大部分核心要素，包括：

- 计算图视图（Computational Graph View）
- `call_dps_packed` 构造
- 数据流块（Dataflow Block）

掌握这些要素足以帮助我们开启端到端模型的执行与编译之旅；在后续章节中遇到新概念时，我们还会继续深入展开。

## 构建并运行模型

在上一节中，我们讨论了用于表示端到端模型执行的抽象。本节介绍如何构建（编译）并运行一个 `IRModule`。让我们先回顾当前的 `IRModule`。

```python
IPython.display.Code(MyModule.script(), language="python")
```

我们调用 `tvm.compile` 来编译这个模块。由于 Relax 仍在持续演进，部分 API 可能会发生变化；但我们的核心目标是熟悉端到端模型的整体 MLC 工作流（构建 Construct → 变换 Transform → 编译 Build）。

```python
target = tvm.target.Target("llvm", host="llvm")
ex = tvm.compile(MyModule, target)
type(ex)
```

编译函数会返回一个可执行对象（Executable）。我们可以初始化一个虚拟机执行器（Virtual Machine Executor）来运行其中的函数。此外，还需要传入第二个参数，指定端到端执行所运行的目标设备。

```python
vm = relax.VirtualMachine(ex, tvm.cpu())
```

现在我们准备好运行模型了。首先构造包含输入数据和模型权重的 TVM NDArray（张量）。

```python
data_nd = tvm.runtime.tensor(img.reshape(1, 784))
nd_params = {k: tvm.runtime.tensor(v) for k, v in mlp_params.items()}
```

接着，通过传入输入参数和权重即可调用 `main` 函数。

```python
nd_res = vm["main"](data_nd,
                    nd_params["w0"],
                    nd_params["b0"],
                    nd_params["w1"],
                    nd_params["b1"])
print(nd_res)
```

`main` 函数返回预测结果，我们可以调用 `nd_res.numpy()` 将其转换为 NumPy 数组，再取 `argmax` 得到预测的类别标签。

```python
pred_kind = np.argmax(nd_res.numpy(), axis=1)
print("MyModule Prediction:", class_names[pred_kind[0]])
```

## 集成环境中的现有库

在上一节中，我们展示了如何构建一个同时包含元张量函数实现和高层计算图的 `IRModule`。在许多实际场景下，我们还希望将运行环境中已有的算子库函数集成到 MLC 流程中。

下面的 `IRModule` 展示了如何实现这一目标。

```python
@tvm.script.ir_module
class MyModuleWithExternCall:
    @R.function
    def main(x: R.Tensor((1, "m"), "float32"),
             w0: R.Tensor(("n", "m"), "float32"),
             b0: R.Tensor(("n", ), "float32"),
             w1: R.Tensor(("k", "n"), "float32"),
             b1: R.Tensor(("k", ), "float32")):
        # block 0
        m, n, k = T.int64(), T.int64(), T.int64()
        with R.dataflow():
            lv0 = R.call_dps_packed("env.linear", (x, w0, b0), R.Tensor((1, n), "float32"))
            lv1 = R.call_dps_packed("env.relu", (lv0, ), R.Tensor((1, n), "float32"))
            out = R.call_dps_packed("env.linear", (lv1, w1, b1), R.Tensor((1, k), "float32"))
            R.output(out)
        return out
```

注意，现在我们在 `call_dps_packed` 中直接传入了字符串名称：

```python
R.call_dps_packed("env.linear", (x, w0, b0), R.Tensor((1, n), "float32"))
```

这些字符串代表我们期望在模型执行期间运行环境中已注册存在的运行时函数名。

### 注册运行时函数

为了能够执行调用外部函数的代码，我们需要先在运行环境中注册对应的函数实现。下面的代码块注册了两个运行时函数实现。

```python
@tvm.register_global_func("env.linear", override=True)
def torch_linear(x: tvm.runtime.Tensor,
                 w: tvm.runtime.Tensor,
                 b: tvm.runtime.Tensor,
                 out: tvm.runtime.Tensor):
    x_torch = torch.from_dlpack(x)
    w_torch = torch.from_dlpack(w)
    b_torch = torch.from_dlpack(b)
    out_torch = torch.from_dlpack(out)
    torch.mm(x_torch, w_torch.T, out=out_torch)
    torch.add(out_torch, b_torch, out=out_torch)

@tvm.register_global_func("env.relu", override=True)
def lnumpy_relu(x: tvm.runtime.Tensor,
                out: tvm.runtime.Tensor):
    x_torch = torch.from_dlpack(x)
    out_torch = torch.from_dlpack(out)
    torch.maximum(x_torch, torch.Tensor([0.0]), out=out_torch)
```

在上面的代码中，我们使用 `from_dlpack` 将 TVM NDArray 转换为 PyTorch 张量。注意这是一个**零拷贝（Zero-Copy）**转换，意味着转换后的 PyTorch 张量与 TVM NDArray 共享同一块底层物理内存。DLPack 是一种通用的张量交换标准，允许不同框架在无需数据拷贝的情况下互换 Tensor / NDArray。`from_dlpack` API 已得到多个主流框架的支持，并且是 Python Array API 标准的组成部分。如果你对此感兴趣，可以在[这里](https://dmlc.github.io/dlpack/latest/python_spec.html)进一步阅读相关规范。

在这个具体示例中，我们直接借用了 PyTorch 的算子实现。在真实的生产环境中，我们可以使用完全相同的机制将调用重定向到特定加速库（例如 cuDNN）或自定义的底层算子库实现。

本例是在 Python 端完成函数注册的。在实际部署中，我们完全可以在其他语言（例如 C++）中注册运行时函数，从而彻底摆脱对 Python 运行环境的依赖。我们将在后续课程中介绍更多相关内容。

### 构建与运行

现在我们可以编译并运行 `MyModuleWithExternCall`，验证其与前述实现给出完全一致的预测结果。

```python
target = tvm.target.Target("llvm", host="llvm")
ex = tvm.compile(MyModuleWithExternCall, target)
vm = relax.VirtualMachine(ex, tvm.cpu())

nd_res = vm["main"](data_nd,
                    nd_params["w0"],
                    nd_params["b0"],
                    nd_params["w1"],
                    nd_params["b1"])

pred_kind = np.argmax(nd_res.numpy(), axis=1)
print("MyModuleWithExternCall Prediction:", class_names[pred_kind[0]])
```

## 混合 TensorIR 代码与外部库

在上一个示例中，我们构建的 `IRModule` 将所有元操作都分派给了外部库函数。而在很多情况下，将 TensorIR 代码与外部库函数混合使用会更加灵活高效。

```python
@tvm.script.ir_module
class MyModuleMixture:
    @T.prim_func
    def linear0(x: T.handle,
                w: T.handle,
                b: T.handle,
                z: T.handle):
        m, n, k = T.int64(), T.int64(), T.int64()
        X = T.match_buffer(x, (1, m), "float32")
        W = T.match_buffer(w, (n, m), "float32")
        B = T.match_buffer(b, (n, ), "float32")
        Z = T.match_buffer(z, (1, n), "float32")
        Y = T.alloc_buffer((1, n), "float32")
        for i, j, k in T.grid(1, n, m):
            with T.sblock("Y"):
                vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                with T.init():
                    Y[vi, vj] = T.float32(0)
                Y[vi, vj] = Y[vi, vj] + X[vi, vk] * W[vj, vk]
        for i, j in T.grid(1, n):
            with T.sblock("Z"):
                vi, vj = T.axis.remap("SS", [i, j])
                Z[vi, vj] = Y[vi, vj] + B[vj]

    @R.function
    def main(x: R.Tensor((1, "m"), "float32"),
             w0: R.Tensor(("n", "m"), "float32"),
             b0: R.Tensor(("n", ), "float32"),
             w1: R.Tensor(("k", "n"), "float32"),
             b1: R.Tensor(("k", ), "float32")):
        m, n, k = T.int64(), T.int64(), T.int64()
        with R.dataflow():
            lv0 = R.call_dps_packed("linear0", (x, w0, b0), R.Tensor((1, n), "float32"))
            lv1 = R.call_dps_packed("env.relu", (lv0, ), R.Tensor((1, n), "float32"))
            out = R.call_dps_packed("env.linear", (lv1, w1, b1), R.Tensor((1, k), "float32"))
            R.output(out)
        return out
```

上述代码块展示了一个混合示例：第一层 `linear0` 依然由 TensorIR 实现，而其余算子则重定向到了外部库函数。我们可以编译并运行它以验证结果。

```python
target = tvm.target.Target("llvm", host="llvm")
ex = tvm.compile(MyModuleMixture, target)
vm = relax.VirtualMachine(ex, tvm.cpu())

nd_res = vm["main"](data_nd,
                    nd_params["w0"],
                    nd_params["b0"],
                    nd_params["w1"],
                    nd_params["b1"])

pred_kind = np.argmax(nd_res.numpy(), axis=1)
print("MyModuleMixture Prediction:", class_names[pred_kind[0]])
```

## 将参数绑定到 IRModule

在迄今为止的所有示例中，我们构建的 `main` 函数都需要显式传入模型权重参数。在许多场景中，将模型参数作为常量绑定并附着到 `IRModule` 上会非常方便。下面的代码通过将函数形参名与 `nd_params` 字典中的键进行匹配，完成了参数绑定。

```python
MyModuleWithParams = relax.transform.BindParams("main", nd_params)(MyModuleMixture)
IPython.display.Code(MyModuleWithParams.script(), language="python")
```

在打印出的脚本中，`meta[relay.Constant][0]` 对应一个隐式存储常量的字典（它不会在脚本正文中直接展开，但依然是 `IRModule` 的组成部分）。如果编译这个变换后的 `IRModule`，现在我们只需传入输入数据即可调用 `main` 函数。

```python
target = tvm.target.Target("llvm", host="llvm")
ex = tvm.compile(MyModuleWithParams, target)
vm = relax.VirtualMachine(ex, tvm.cpu())

nd_res = vm["main"](data_nd)

pred_kind = np.argmax(nd_res.numpy(), axis=1)
print("MyModuleWithParams Prediction:", class_names[pred_kind[0]])
```

## 讨论

在本章中，我们讨论了描述端到端模型执行的多种方式。你可能已经发现，我们再次回到了**抽象与实现（Abstraction and Implementation）**这一核心主题：

- TensorIR 函数与外部库函数遵循完全一致的目标传递风格（Destination-Passing Style）。正因如此，我们在示例中才能轻而易举地将调用目标在二者之间相互替换。
- 在 MLC 流程的不同阶段，我们可以采用不同形式的抽象来表示同一计算。

截至目前，我们已经接触了若干对端到端 `IRModule` 进行变换的方法（例如参数绑定）。让我们再次回顾 MLC 的一贯主题：MLC 流程本质上就是在多种可能的抽象中表示计算执行，并在这些抽象之间进行等价变换。

![MLC 端到端编译流程](/assets/images/mlc_process.png)

端到端执行过程中存在大量可施展的变换。例如，我们可以取出 `MyModuleMixture` 中的 TensorIR 函数，利用上一讲学过的 Schedule 原语对 `linear0` 进行循环优化；在其他场景下，我们也可以把高层模型执行自动变换为外部库调用与 TensorIR 函数的混合形式。

作为一道思考练习，请花点时间想一想：你还能对一个 `IRModule` 执行哪些类型的变换？我们将在后续课程中进一步展开更多变换技术。

在本章中，我们是手工编写 `IRModule` 的。在真实应用中，一个神经网络模型可能包含成百上千层，手动逐行编写显然不可行。尽管如此，TVMScript 文本格式依然是我们透视底层执行机制和进行交互式开发的得力工具。在后续课程中，我们还将学习更多通过编程方式自动构建 `IRModule` 的方法。

## 总结

- 计算图（Computational Graph）抽象能够将元张量函数串联起来，实现端到端模型执行。
- Relax 抽象的关键要素包括：
  - `call_dps_packed` 构造：将目标传递风格（Destination-Passing Style）的元张量函数嵌入高层计算图中；
  - Dataflow Block（数据流块）：界定计算图中严格无副作用的区域。
- 计算图抽象支持在同一 `IRModule` 中无缝调用外部环境库函数与 TensorIR 函数。
