本章系统介绍如何借助 Tensor Expression（TE）、Relax `BlockBuilder` 与 PyTorch FX 计算图捕获机制，将现有机器学习框架中的模型以编程方式转化为统一的 `IRModule`。

## 前言

在过去的章节中，我们已经学习了机器学习编译的抽象表示，以及张量函数之间的程序变换。

本章将讨论如何将现有机器学习框架中的机器学习模型导入到 MLC 编译流程中。

## 准备工作

首先，我们导入所需的依赖包。

```python
import tvm
from tvm.ir.module import IRModule
from tvm.script import tirx as T, relax as R
from tvm import relax
import numpy as np
```

```python
import torch
import torch.nn as nn
from torch import fx
from torch.nn import functional as F
```

## 通过构建器（Builder）构造 IRModule

在前面的章节中，我们一直是通过直接手写 TVMScript 来构造 `IRModule` 的。随着模型规模越来越大，我们需要一种编程式（programmatical）的方法来构建 `IRModule`。在本节中，我们来回顾一些支持这一过程的工具。

### 使用张量表达式（Tensor Expression）创建 TensorIR

首先，我们回顾用于构建 TensorIR 函数的张量表达式（Tensor Expression，简称 TE）领域特定语言（DSL）。

```python
from tvm import te
```

我们从创建一个占位符（placeholder）对象开始，它代表 TensorIR 函数的一个输入。

```python
A = te.placeholder((128, 128), name="A", dtype="float32")
B = te.placeholder((128, 128), name="B", dtype="float32")
```

这里的每个输入和中间结果都表示为一个 `te.Tensor` 对象。

```python
type(A)
```

每个 `te.Tensor` 都具有 `shape` 字段和 `dtype` 字段，用于跟踪计算的形状和数据类型。

```python
A.shape
```

我们可以通过一系列张量表达式计算来描述计算过程。这里 `te.compute` 的签名为 `te.compute(output_shape, fcompute)`，其中 `fcompute` 函数描述了对于给定的索引 `[i, j]`，我们希望如何计算每个元素的值。

下面的 `te_matmul` 函数接收类型为 `te.Tensor` 的对象，并返回矩阵乘法的结果。请注意我们是如何根据 `A` 和 `B` 的输入形状来构造计算的：`te_matmul` 适用于具有不同输入形状的 `A` 和 `B`。

```python
def te_matmul(A: te.Tensor, B: te.Tensor) -> te.Tensor:
    assert A.shape[1] == B.shape[0]
    n = A.shape[0]
    m = B.shape[1]
    k = te.reduce_axis((0, A.shape[1]), name="k")
    return te.compute((n, m), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name="matmul")
```

我们可以通过使用 `A` 和 `B` 调用 `te_matmul` 来创建矩阵乘法的结果。

```python
C = te_matmul(A, B)
```

为了创建 TensorIR 函数，我们可以调用 `te.create_prim_func` 并传入输入和输出值。

```python
te.create_prim_func([A, B, C]).show()
```

我们可以用类似的方式为 ReLU 计算创建张量表达式。这里我们将其写成对任意维度和形状的 `te.Tensor` 都适用的 `te_relu` 函数。

```python
def te_relu(A: te.Tensor) -> te.Tensor:
    return te.compute(A.shape, lambda *i: te.max(A(*i), 0), name="relu")
```

让我们在两种不同形状和维度的输入上试试 `te_relu`。首先是形状为 `(10,)` 的 `X1`。

```python
X1 = te.placeholder((10,), name="X1", dtype="float32")
Y1 = te_relu(X1)
te.create_prim_func([X1, Y1]).show()
```

然后是形状为 `(10, 20)` 的 `X2`。

```python
X2 = te.placeholder((10, 20), name="X1", dtype="float32")
Y2 = te_relu(X2)
te.create_prim_func([X2, Y2]).show()
```

`te` API 允许我们做的最后一件事情是组合多个操作以创建“融合（fused）”算子。例如，我们可以取矩阵乘法的结果，再对其应用 ReLU。

```python
C = te_matmul(A, B)
D = te_relu(C)
```

我们可以只传入关心的输入和输出值来创建 TensorIR 函数，跳过中间值。这样做会使矩阵乘法的结果在 TensorIR 函数内部被分配为临时空间。

```python
te.create_prim_func([A, B, D]).show()
```

我们也可以把中间结果 `C` 传入参数列表中。在这种情况下，TensorIR 函数会要求调用方同时也传入 `C` 的缓冲区（buffer）。通常情况下，我们建议只传入输入和输出，以便在内部实现更高级的算子融合。

```python
te.create_prim_func([A, B, C, D]).show()
```

### 使用 BlockBuilder 创建 IRModule

到目前为止，我们只创建了单个 TensorIR 函数。为了构建端到端的模型执行，我们还需要能够通过计算图将多个 TensorIR 函数连接起来。

首先，我们创建一个块构建器（BlockBuilder），它可以帮助我们以增量方式构建一个 `relax.Function`。

```python
A = relax.Var("A", relax.TensorStructInfo((128, 128), "float32"))
B = relax.Var("B", relax.TensorStructInfo((128, 128), "float32"))
```

我们通过创建一个 `BlockBuilder`，然后依次发射一系列元张量操作（primitive tensor operations）来构造 Relax 函数。

```python
bb = relax.BlockBuilder()

with bb.function("main"):
    with bb.dataflow():
        C = bb.emit_te(te_matmul, A, B)
        D = bb.emit_te(te_relu, C)
        R = bb.emit_output(D)
    bb.emit_func_output(R, params=[A, B])

MyModule = bb.get()
MyModule.show()
```

### 深入理解 BlockBuilder API

现在让我们深入了解每一个 BlockBuilder API。将 BlockBuilder 代码与其生成的模块并排对照着看会非常有帮助。

![BlockBuilder 代码与生成的 IRModule 对照图](/assets/images/integration_block_builder.png)

BlockBuilder 提供了与 Relax 函数中的作用域（scope）相对应的作用域管理接口。例如，`bb.dataflow()` 会创建一个数据流块（dataflow block），在该作用域内所有的 BlockBuilder 调用都属于这个数据流块作用域。

```python
with bb.function("main"):
    with bb.dataflow():
        # every emit call generates a variable inside a dataflow block.
```

每个中间结果都是一个 `relax.Var`，对应于存储计算结果的变量。而 `DataflowVar` 表明该变量是数据流块（计算图）内部的一个中间步骤。

```python
type(C)
```

```python
isinstance(C, relax.Var)
```

Relax 函数中的每一行都是由一次 `emit_te` 调用生成的。例如，

```python
lv = R.call_dps_packed(te_matmul, (A, B), out_sinfo=R.Tensor((128, 128), dtype="float32"))
```

就是由以下代码生成的：

```python
C = bb.emit_te(te_matmul, A, B)
```

在底层，`bb.emit_te` 完成了以下几件事：

- 为 `A` 和 `B` 创建输入 `te.placeholder`。
- 将它们传入 `te_matmul` 函数运行。
- 调用 `te.create_prim_func` 创建一个 TensorIR 函数。
- 通过 `call_dps_packed` 生成对该函数的调用。

我们可以看到，最终结果是一个包含两个中间值的计算图，其中一个节点对应于 `te_matmul` 操作，另一个节点对应于 `te_relu` 操作。

我们可以通过 `bb.emit_output` 来创建每个数据流块的输出变量。

```python
with bb.dataflow():
    ...
    R = bb.emit_output(D)
```

上述代码将 `D` 标记为一个可以在数据流块外部被引用的变量。

最后，函数的输出由 `bb.emit_func_output` 标记。在每个函数作用域中，我们只能调用一次 `emit_func_output`。

值得注意的是，我们可以在输出发射阶段再指定函数的参数列表。这样做在我们一边遍历一边动态收集参数列表的场景下非常有帮助。

```python
with bb.function("main"):
    ...
    # specify parameters in the end
    bb.emit_func_output(R, params=[A, B])
```

或者，我们也可以在函数作用域的开头就指定参数列表。

```python
# specify parameters in the beginning.
with bb.function("main", params=[A, B]):
    ...
    bb.emit_func_output(R)
```

## 从 PyTorch 导入模型

既然我们已经掌握了通过编程方式构造 `IRModule` 的工具，接下来让我们用它们把一个模型从 PyTorch 导入为 `IRModule` 格式。

大多数机器学习框架都自带计算图抽象，其中每个节点对应一个算子（operation），每条边对应算子之间的依赖关系。我们将选取一个 PyTorch 模型，获取其 PyTorch 原生格式的计算图，并将其翻译成 `IRModule`。

我们先在 PyTorch 中定义一个模型。为了与前文示例保持一致，我们将继续使用 `matmul + relu` 的例子。

```python
class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.weight = nn.Parameter(torch.randn(128, 128))

    def forward(self, x):
        x = torch.matmul(x, self.weight)
        x = torch.relu(x)
        return x
```

### 创建 TorchFX GraphModule

我们使用 TorchFX 从该 PyTorch 模块中追踪（trace）出一个计算图。

```python
model = MyModel()
fx_module = fx.symbolic_trace(model)
type(fx_module)
```

`fx_module` 包含一个简洁的计算图视图，可以以表格形式打印出来。我们的目标就是将这张计算图翻译成 `IRModule`。

```python
fx_module.graph.print_tabular()
```

### 创建映射函数

我们来定义整体的高层翻译逻辑。主要流程如下：

- 创建一个 `node_map`，将 `fx.Node` 映射到相应的 `relax.Var`，该变量表示翻译后在 `IRModule` 中的节点。
- 按拓扑顺序遍历 FX 图中的所有节点。
- 根据已经映射好的输入，计算当前节点对应的映射输出。

```python
def map_param(param: nn.Parameter):
    t = param.detach() if hasattr(param, "detach") else param
    arr = t.cpu().numpy().astype("float32")
    return relax.const(arr, "float32")

def fetch_attr(fx_mod, target: str):
    """Helper function to fetch an attr"""
    target_atoms = target.split('.')
    attr_itr = fx_mod
    for i, atom in enumerate(target_atoms):
        if not hasattr(attr_itr, atom):
            raise RuntimeError(f"Node referenced nonexistant target {'.'.join(target_atoms[:i])}")
        attr_itr = getattr(attr_itr, atom)
    return attr_itr

def from_fx(fx_mod, input_shapes, call_function_map, call_module_map):
    input_index = 0
    node_map = {}
    named_modules = dict(fx_mod.named_modules())

    bb = relax.BlockBuilder()

    fn_inputs = []
    fn_output = None
    with bb.function("main"):
        with bb.dataflow():
            for node in fx_mod.graph.nodes:
                if node.op == "placeholder":
                    # create input placeholder
                    shape = input_shapes[input_index]
                    input_index += 1
                    input_var = relax.Var(
                        node.target, relax.TensorStructInfo(shape, "float32")
                    )
                    fn_inputs.append(input_var)
                    node_map[node] = input_var
                elif node.op == "get_attr":
                    node_map[node] = map_param(fetch_attr(fx_mod, node.target))
                elif node.op == "call_function":
                    node_map[node] = call_function_map[node.target](bb, node_map, node)
                elif node.op == "call_module":
                    named_module = named_modules[node.target]
                    node_map[node] = call_module_map[type(named_module)](bb, node_map, node, named_module)
                elif node.op == "output":
                    output = node_map[node.args[0]]
                    assert fn_output is None
                    fn_output = bb.emit_output(output)
        # output and finalize the function
        bb.emit_func_output(output, fn_inputs)
    return bb.get()
```

我们没有把具体的算子映射表硬编码在 `from_fx` 函数内部，而是通过映射字典来提供每个 PyTorch 函数的翻译规则。具体来说，下面的代码块展示了如何借助 `emit_te` API 来完成这一点。

```python
def map_matmul(bb, node_map, node: fx.Node):
    A = node_map[node.args[0]]
    B = node_map[node.args[1]]
    return bb.emit_te(te_matmul, A, B)

def map_relu(bb, node_map, node: fx.Node):
    A = node_map[node.args[0]]
    return bb.emit_te(te_relu, A)

MyModule = from_fx(
    fx_module,
    input_shapes = [(1, 128)],
    call_function_map = {
      torch.matmul: map_matmul,
      torch.relu: map_relu,
    },
    call_module_map={},
)

MyModule.show()
```

## 回到 FashionMNIST 示例

```python
import torch
import torchvision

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

```python
import matplotlib.pyplot as plt

plt.figure()
plt.imshow(img[0])
plt.colorbar()
plt.grid(False)
plt.show()

print("Class:", class_names[label[0]])
```

```python
# Hide outputs
!wget -nc https://github.com/mlc-ai/web-data/raw/main/models/fasionmnist_mlp_params.pkl
```

![FashionMNIST MLP 模型结构图](/assets/images/e2e_fashionmnist_mlp_model.png)

上图就是我们关注的模型，我们可以按如下方式构建对应的 PyTorch 模型。

```python
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.linear0 = nn.Linear(784, 128, bias=True)
        self.relu = nn.ReLU()
        self.linear1 = nn.Linear(128, 10, bias=True)

    def forward(self, x):
        x = self.linear0(x)
        x = self.relu(x)
        x = self.linear1(x)
        return x
```

```python
import pickle as pkl
mlp_model = MLP()

mlp_params = pkl.load(open("fasionmnist_mlp_params.pkl", "rb"))
mlp_model.linear0.weight.data = torch.from_numpy(mlp_params["w0"])
mlp_model.linear0.bias.data = torch.from_numpy(mlp_params["b0"])
mlp_model.linear1.weight.data = torch.from_numpy(mlp_params["w1"])
mlp_model.linear1.bias.data = torch.from_numpy(mlp_params["b1"])
```

```python
torch_res = mlp_model(torch.from_numpy(img.reshape(1, 784)))

pred_kind = np.argmax(torch_res.detach().numpy(), axis=1)
print("Torch Prediction:", class_names[pred_kind[0]])
```

现在，让我们通过为相应的 `nn.Module` 定义映射函数，尝试将这个模型从 FX 图翻译过来。这里我们复用 TVM `topi` 中预定义好的 TE 算子库，而不再手动编写自己的张量表达式。

- `topi.nn.dense(x, w)` 执行带转置的矩阵乘法 `x @ w.T`
- `topi.add` 执行广播加法（broadcast add）。

```python
from tvm import topi

def map_nn_linear(bb, node_map, node, nn_mod):
    x = node_map[node.args[0]]
    w = map_param(nn_mod.weight)
    if nn_mod.bias is not None:
        b = map_param(nn_mod.bias)
    y = bb.emit_te(topi.nn.dense, x, w)
    return bb.emit_te(topi.add, y, b)

def map_nn_relu(bb, node_map, node, nn_mod):
    return map_relu(bb, node_map, node)


MLPModule = from_fx(
    fx.symbolic_trace(mlp_model),
    input_shapes = [(1, 784)],
    call_function_map={
    },
    call_module_map={
        torch.nn.Linear: map_nn_linear,
        torch.nn.ReLU: map_nn_relu,
    },
)

MLPModule.show()
```

```python
target = tvm.target.Target("llvm", host="llvm")
ex = tvm.compile(MLPModule, target)
vm = relax.VirtualMachine(ex, tvm.cpu())
data_nd = tvm.runtime.tensor(img.reshape(1, 784))

nd_res = vm["main"](data_nd)

pred_kind = np.argmax(nd_res.numpy(), axis=1)
print("MLPModule Prediction:", class_names[pred_kind[0]])
```

## 备注：翻译为高层算子（High-level Operators）

在大多数机器学习框架中，先将模型翻译为高层内置元算子（high-level built-in primitive operators）有时会非常有帮助。下面的代码块给出了一个实现该方式的示例。

```python
def map_nn_relu_op(bb, node_map, node, nn_mod):
    A = node_map[node.args[0]]
    return bb.emit(relax.op.nn.relu(A))

def map_nn_linear_op(bb, node_map, node, nn_mod):
    x = node_map[node.args[0]]
    w = map_param(nn_mod.weight)
    b = map_param(nn_mod.bias)
    return bb.emit(relax.op.linear(x, w, b))

MLPModuleHighLevel = from_fx(
    fx.symbolic_trace(mlp_model),
    input_shapes = [(1, 784)],
    call_function_map={
    },
    call_module_map={
        torch.nn.Linear: map_nn_linear_op,
        torch.nn.ReLU: map_nn_relu_op,
    },
)

MLPModuleHighLevel.show()
```

将模型转化为包含这些内置算子调用的 `IRModule` 之后，可以看到这些内置算子是比 TensorIR 函数**更高层级的抽象**。基于这一层抽象，我们就拥有了多种后续下沉（lowering）路径：既可以将这些元算子进一步翻译为外部库调用，也可以将它们下沉为 TensorIR 函数。

在大多数情况下，只要存在对应的高层内置算子，先翻译到高层内置算子往往都是有益的。然而，在许多场景下我们可能找不到对应的高层内置算子，或者希望直接指定底层的 TensorIR 函数。遇到这些情况时，我们可以自定义翻译逻辑或编译变换，以生成 `call_dps_packed` 或直接调用外部库函数。通常来说，将高层算子、TensorIR 以及外部算子库这三种抽象结合使用，才能取得最佳效果。我们将在后续课程中讨论它们之间的权衡（tradeoffs）。

## 讨论

本章聚焦于 MLC 流程中的**开发（develop）**环节。我们学习了将机器学习框架中的模型导入为 `IRModule` 的不同方法，也简要接触了高层元算子。

一旦模型进入 `IRModule`，我们就可以在元张量函数（primitive functions）和计算图函数（computational graph functions）上引入更多种类的变换。一个优秀的 MLC 流程能够将这些变换有机组合起来，最终形成面向目标平台的部署产物。

![MLC 编译流程总览](/assets/images/mlc_process.png)

## 本章小结

- 张量表达式（Tensor Expression）API 允许我们以编程方式创建元张量函数（TensorIR）。
- BlockBuilder API 通过 `emit_te` 等函数增量构造 `IRModule`。
- 通过将现有机器学习框架中的模型转化为 `IRModule`，即可将其无缝集成到 MLC 编译流程中。
