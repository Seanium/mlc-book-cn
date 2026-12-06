本作业将带你完成一个端到端机器学习模型在 MLC（TVM Relax / TensorIR）中的完整执行流程：从准备一个预训练的 PyTorch 图像分类模型开始，依次完成使用 `BlockBuilder` 与 `emit_te` 将模型导入为 `IRModule`、通过外部函数调用集成厂商库（Vendor Library），以及在端到端 `IRModule` 中对 `conv2d` 张量程序实施调度变换与等价性验证。

## 第一节：模型准备

为了让你熟悉使用 MLC 构建与操作端到端模型的完整流程，我们先从一个简单的图像分类模型入手。

首先使用以下命令安装所需的软件包。

```python
!python3 -m pip install --pre -U -f https://mlc.ai/wheels mlc-ai-nightly-cpu
!python3 -m pip install torch torchvision torchaudio torchsummary --extra-index-url https://download.pytorch.org/whl/cpu
```

```python
import numpy as np
import pickle as pkl
import torch
import torch.nn.functional as F
import torchvision
import tvm
import tvm.testing

from matplotlib import pyplot as plt
from torch import nn
from torchvision import transforms
from tvm import topi, relax, te
from tvm.script import tirx as T, relax as R

```

下面是在 PyTorch 中定义的模型。它接收一个批次（batch）的图像作为输入，并依次通过卷积层、激活层、池化层和全连接层。

```python
batch_size = 4
input_shape = (batch_size, 1, 28, 28)  # NCHW layout


def pytorch_model():
    list = []
    list.append(nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(3, 3), bias=True))
    list.append(nn.ReLU())
    list.append(nn.MaxPool2d(kernel_size=(2, 2)))
    list.append(nn.Flatten())
    list.append(nn.Linear(in_features=5408, out_features=100, bias=True))
    list.append(nn.ReLU())
    list.append(nn.Linear(in_features=100, out_features=10, bias=True))
    list.append(nn.Softmax(dim=1))

    model = nn.Sequential(*list).cpu()
    name_map = {
        "0.weight": "conv2d_weight",
        "0.bias": "conv2d_bias",
        "4.weight": "linear0_weight",
        "4.bias": "linear0_bias",
        "6.weight": "linear1_weight",
        "6.bias": "linear1_bias",
    }
    for name, param in model.named_parameters():
        param.data = torch.from_numpy(weight_map[name_map[name]]).cpu()
    return model

```

我们为该模型提供了一份在 Fashion MNIST 数据集上预训练好的权重字典（weight map）。

```python
# Hide outputs
!wget -nc https://github.com/mlc-ai/web-data/raw/main/models/fasionmnist_mlp_assignment_params.pkl
```

可以看到，它在测试集上的准确率约为 84%。

```python
# Load the weight map from file.
# The prediction accuracy of the weight map on test data is around 83.3%.
weight_map = pkl.load(open("fasionmnist_mlp_assignment_params.pkl", "rb"))
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


def test(model, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        print_img = True
        for data, label in test_loader:
            data, label = data.cpu(), label.cpu()
            output = model(data)
            # sum up batch loss
            test_loss += F.nll_loss(output, label, reduction="sum").item()
            # get the index of the max log-probability
            pred = output.argmax(dim=1, keepdim=True)
            if print_img:
                imshow(data[0])
                print("predict: {}, label: {}".format(class_names[pred[0][0]], class_names[label[0]]))
                print_img = False
            correct += pred.eq(label.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)

    print("\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n".format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))


def imshow(img):
    img = img / 2 + 0.5
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()


test_data = torchvision.datasets.FashionMNIST(
    "./data",
    download=True,
    train=False,
    transform=transforms.Compose([transforms.ToTensor()])
)
test_loader = torch.utils.data.DataLoader(
    test_data, batch_size=batch_size, shuffle=False)
test(pytorch_model(), test_loader)

```

## 第二节：从 PyTorch 导入模型

为了查看该端到端模型对应的 MLC 抽象表示，我们需要从 PyTorch 中将其导入并转换为 TVMScript 实现。然而，手工完成这一过程十分困难。正如你在习题 1 中可能已经体会到的那样，为模型的每一层手动编写元张量函数（primitive tensor function）需要大量的工程精力。而且手工编写极易出错——试想当你写完几十行代码后发现实现里潜藏着某个微小 bug 时，排查定位将会非常令人头疼。

幸运的是，TVM 提供了一种简便得多的方法：通过实用工具 `relax.BlockBuilder`，我们可以从一个空的 `IRModule` 出发，逐步构建端到端模型。（回顾第 4 讲中我们介绍过的计算图层级 MLC 抽象 Relax 的数据流块设计；这里的“`BlockBuilder`”中的“Block”指的正是 Relax 函数中的数据流块 dataflow block。）

具体来说，`BlockBuilder` 提供了一个 `emit_te` API，可以将张量表达式（Tensor Expression，第 3 讲中介绍过）形式的算子描述转换为对该算子对应 TensorIR 函数的 `call_tir` 调用（`call_tir` 同样已在第 4 讲中介绍）。相比于手工编写 TensorIR 函数，编写其张量表达式描述只需寥寥数行代码，大幅降低了工程工作量，也不容易出错。

`emit_te` 的函数签名为 `emit_te(func, *input)`，其中 `func` 是一个返回张量表达式算子描述的函数，`*input` 则是传递给 `func` 的输入参数。

我们先来看一个入门示例。在下面的代码块中，`relu` 是一个返回 ReLU 算子张量表达式描述的函数。为了构造一个执行单个 ReLU 算子的 Relax 函数，我们在 `emit_te_example` 中首先创建一个 `BlockBuilder` 实例 `bb`，并定义一个二维 `128x128` 张量变量 `x`，它将作为 ReLU 算子的输入张量（同时也是该 Relax 函数的输入）。

随后，我们使用 `with bb.function(name, [*input])` API 构造一个以 `x` 为输入的 Relax 函数 `main`，接着构建一个数据流块（dataflow block）。在数据流块内部，我们首先通过 `emit_te` 发出一次对 ReLU 算子 TensorIR 实现的 `call_tir` 调用。下面的 `emit_te` 会在 `IRModule` 中生成一个名为 `relu` 的 TensorIR 函数，并在数据流块中添加一条 `call_tir(relu, (x,), out_sinfo=R.Tensor((128, 128), dtype="float32"))` 操作，紧接着是函数返回。

完成上述构造后，`BlockBuilder` 实例 `bb` 中便保存了构建好的 `IRModule`，可以通过 `bb.get()` 获取。

```python
def relu(A):
    B = te.compute(shape=(128, 128), fcompute=lambda i, j: te.max(A[i, j], 0), name="B")
    return B


def emit_te_example():
    bb = relax.BlockBuilder()
    x = relax.Var("x", relax.TensorStructInfo((128, 128), "float32"))
    with bb.function("main", [x]):
        with bb.dataflow():
            lv0 = bb.emit_te(relu, x)
            gv = bb.emit_output(lv0)
        bb.emit_func_output(gv)
    return bb.get()

```

函数 `emit_te_example` 将构造好的 `IRModule` 作为输出返回。为了观察 `BlockBuilder` 构造出的结果，我们将其打印出来。

```python
import IPython

mod = emit_te_example()
IPython.display.Code(mod.script(), language="python")

```

可以看到，`BlockBuilder` 生成的 `IRModule` 确实包含了一个 ReLU 的 TensorIR 实现，以及一个通过 `call_tir` 调用该 ReLU 实现的 Relax 函数。

现在轮到你使用 `BlockBuilder` 和 `emit_te` 来创建一个与上文所定义 PyTorch 模型等价的 `IRModule`。你可以自己为所有算子编写张量表达式描述；此外，TVM 还提供了 TOPI（TVM Operator Inventory 的缩写）算子库，封装了各类常见算子的张量表达式描述。我们也鼓励你查阅 [TOPI 官方文档](https://tvm.apache.org/docs/reference/api/python/topi.html)，探索如何调用它们。下面已经为你准备好了测试函数，可以方便地验证你所构建 `IRModule` 的正确性。

请注意，模型中的每一个 `Conv2d` 层和线性层（`Linear`）都包含偏置加法（bias add），这一点必须在你构造的 `IRModule` 中体现出来。

```python
def create_model_via_emit_te():
    bb = relax.BlockBuilder()
    x = relax.Var("x", relax.TensorStructInfo(input_shape, "float32"))

    conv2d_weight = relax.const(weight_map["conv2d_weight"], "float32")
    conv2d_bias = relax.const(weight_map["conv2d_bias"].reshape(1, 32, 1, 1), "float32")
    linear0_weight = relax.const(weight_map["linear0_weight"], "float32")
    linear0_bias = relax.const(weight_map["linear0_bias"].reshape(1, 100), "float32")
    linear1_weight = relax.const(weight_map["linear1_weight"], "float32")
    linear1_bias = relax.const(weight_map["linear1_bias"].reshape(1, 10), "float32")

    with bb.function("main", [x]):
        with bb.dataflow():
            # TODO
            ...
        bb.emit_func_output(gv)

    return bb.get()


def build_mod(mod):
    target = tvm.target.Target("llvm", host="llvm")
    exec = tvm.compile(mod, target)
    dev = tvm.cpu()
    vm = relax.VirtualMachine(exec, dev)
    return vm


def check_equivalence(mod, torch_model, test_loader):
    torch_model.eval()
    with torch.no_grad():
        rt_mod = build_mod(mod)
        for data, label in test_loader:
            data, label = data.cpu(), label.cpu()
            output_from_pytorch = torch_model(data).numpy()
            output_from_relax = rt_mod["main"](tvm.runtime.tensor(data.numpy())).numpy()
            tvm.testing.assert_allclose(output_from_pytorch, output_from_relax, rtol=1e-4)


test_data = torchvision.datasets.FashionMNIST(
    "./data",
    download=True,
    train=False,
    transform=transforms.Compose([transforms.ToTensor()])
)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)

mod = create_model_via_emit_te()
torch_model = pytorch_model()

check_equivalence(mod, torch_model, test_loader)
IPython.display.Code(mod.script(), language="python")

```

## 第三节：使用厂商库

正如我们在第 4 讲中所讨论的，我们可以将 PyTorch 函数集成到 `IRModule` 中。具体步骤包括：注册一个外部运行时函数（external runtime function），并在 `IRModule` 内部通过 `call_tir` 对其进行调用。

下面是一个使用 PyTorch 矩阵乘法（`torch.mm`）和加法（`torch.add`）实现线性层的示例。你也可以在第 4 讲的笔记中找到相同的例子。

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


@tvm.script.ir_module
class MyModuleWithExternCall:
    @R.function
    def main(x: Tensor((1, 784), "float32"),
             w0: Tensor((128, 784), "float32"),
             b0: Tensor((128,), "float32")):
        # block 0
        with R.dataflow():
            lv0 = R.call_tir("env.linear", (x, w0, b0), out_sinfo=R.Tensor((1, 128), dtype="float32"))
            ...
        return ...
```

请你为第二节中所创建 `IRModule` 里的卷积层注册外部函数。你需要使用 NumPy 或 PyTorch 作为该外部函数的底层实现。

你可以使用 `BlockBuilder.emit` 直接向正在构造的 Relax 函数末尾添加一条 `call_tir` 操作。

```python

def create_model_with_torch_func():
    bb = relax.BlockBuilder()

    x = relax.Var("x", relax.TensorStructInfo(input_shape, "float32"))

    conv2d_weight = relax.const(weight_map["conv2d_weight"], "float32")
    conv2d_bias = relax.const(weight_map["conv2d_bias"].reshape(1, 32, 1, 1), "float32")
    linear0_weight = relax.const(weight_map["linear0_weight"], "float32")
    linear0_bias = relax.const(weight_map["linear0_bias"].reshape(1, 100), "float32")
    linear1_weight = relax.const(weight_map["linear1_weight"], "float32")
    linear1_bias = relax.const(weight_map["linear1_bias"].reshape(1, 10), "float32")

    with bb.function("main", [x]):
        with bb.dataflow():
            # TODO
            ...
        bb.emit_func_output(gv)

    return bb.get()


test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)
mod = create_model_with_torch_func()
check_equivalence(mod, torch_model, test_loader)

```

## 第四节：端到端模型中的程序变换

在习题 1 中，我们学习了如何对单个 TensorIR 函数进行变换。在端到端模型中执行程序变换的过程与此类似。

相比于批量矩阵乘法（batch matmul）程序，这一次我们将聚焦于一个更具挑战性的算子：`conv2d`。

在开始之前，我们先介绍两个新的调度原语：
- `compute_inline`：将一个块（block）内联到另一个消费者块中，从而减少中间内存占用与访存次数。
- `fuse`：`split` 的逆操作，用于将多个循环轴融合为一个轴。此处 `fuse` 常与 `parallel` / `vectorize` / `unroll` 配合使用，以进一步提升并行度。

```python
@T.prim_func
def before_inline(a: T.handle, c: T.handle) -> None:
    A = T.match_buffer(a, (128, 128))
    B = T.alloc_buffer((128, 128))
    C = T.match_buffer(c, (128, 128))
    for i, j in T.grid(128, 128):
        with T.sblock("B"):
            vi, vj = T.axis.remap("SS", [i, j])
            B[vi, vj] = A[vi, vj] * 2.0
    for i, j in T.grid(128, 128):
        with T.sblock("C"):
            vi, vj = T.axis.remap("SS", [i, j])
            C[vi, vj] = B[vi, vj] + 1.0


sch = tvm.s_tir.Schedule(before_inline)
sch.compute_inline(sch.get_sblock("B"))
IPython.display.Code(sch.mod["main"].script(), language="python")

```

```python
@T.prim_func
def before_fuse(a: T.handle, b: T.handle) -> None:
    A = T.match_buffer(a, (128, 128))
    B = T.match_buffer(b, (128, 128))
    for i, j in T.grid(128, 128):
        with T.sblock("B"):
            vi, vj = T.axis.remap("SS", [i, j])
            B[vi, vj] = A[vi, vj] * 2.0


sch = tvm.s_tir.Schedule(before_fuse)
i, j = sch.get_loops(sch.get_sblock("B"))
sch.fuse(i, j)
IPython.display.Code(sch.mod["main"].script(), language="python")

```

现在，我们先为整个 `IRModule` 创建一个调度器（schedule），再对其中的 `conv2d` TensorIR 函数进行变换。与习题 1 类似，我们为你提供了一个目标函数（`target_func`）。但请注意，该目标函数并**不**作为唯一的“标准变换答案”，原因如下：
- 它未必在所有硬件平台上都具备最优性能；
- 原始的 `conv2d` TensorIR 实现本身会因你在第二节中编写的张量表达式描述不同而有所差异：
  - 如果你在张量表达式中将 `conv2d` 计算与偏置（bias）计算描述在一起，那么目标 TensorIR 函数的末尾应当还存在一个用于计算偏置的块；
  - 如果你将 `conv2d` 与偏置计算分开描述，或者使用了 TOPI 提供的 `conv2d`，那么目标函数的末尾就不会包含偏置块。下面的目标函数对应的原始函数正是由 TOPI 的 `conv2d` 生成的。

```python
@T.prim_func
def target_func(rxplaceholder: T.Buffer((4, 1, 28, 28), "float32"), rxplaceholder_1: T.Buffer((32, 1, 3, 3), "float32"), conv2d_nchw: T.Buffer((4, 32, 26, 26), "float32")) -> None:
    T.func_attr({"global_symbol": "conv2d", "tirx.noalias": True})
    # body
    # with T.sblock("root")
    for i0_0_i1_0_i2_0_i3_0_fused in T.parallel(2704):
        for i0_1_i1_1_fused_init in T.unroll(8):
            for i2_1_i3_1_fused_init in T.vectorized(4):
                with T.sblock("conv2d_nchw_init"):
                    nn = T.axis.spatial(
                        4, i0_0_i1_0_i2_0_i3_0_fused // 1352 * 2 + i0_1_i1_1_fused_init // 4)
                    ff = T.axis.spatial(
                        32, i0_0_i1_0_i2_0_i3_0_fused % 1352 // 169 * 4 + i0_1_i1_1_fused_init % 4)
                    yy = T.axis.spatial(
                        26, i0_0_i1_0_i2_0_i3_0_fused % 169 // 13 * 2 + i2_1_i3_1_fused_init // 2)
                    xx = T.axis.spatial(
                        26, i0_0_i1_0_i2_0_i3_0_fused % 13 * 2 + i2_1_i3_1_fused_init % 2)
                    T.reads()
                    T.writes(conv2d_nchw[nn, ff, yy, xx])
                    conv2d_nchw[nn, ff, yy, xx] = T.float32(0)
        for i4, i5, i6 in T.grid(1, 3, 3):
            for i0_1_i1_1_fused in T.unroll(8):
                for i2_1_i3_1_fused in T.vectorized(4):
                    with T.sblock("conv2d_nchw_update"):
                        nn = T.axis.spatial(
                            4, i0_0_i1_0_i2_0_i3_0_fused // 1352 * 2 + i0_1_i1_1_fused // 4)
                        ff = T.axis.spatial(
                            32, i0_0_i1_0_i2_0_i3_0_fused % 1352 // 169 * 4 + i0_1_i1_1_fused % 4)
                        yy = T.axis.spatial(
                            26, i0_0_i1_0_i2_0_i3_0_fused % 169 // 13 * 2 + i2_1_i3_1_fused // 2)
                        xx = T.axis.spatial(
                            26, i0_0_i1_0_i2_0_i3_0_fused % 13 * 2 + i2_1_i3_1_fused % 2)
                        rc, ry, rx = T.axis.remap("RRR", [i4, i5, i6])
                        T.reads(conv2d_nchw[nn, ff, yy, xx], rxplaceholder[nn,
                                rc, yy + ry, xx + rx], rxplaceholder_1[ff, rc, ry, rx])
                        T.writes(conv2d_nchw[nn, ff, yy, xx])
                        conv2d_nchw[nn, ff, yy, xx] = conv2d_nchw[nn, ff, yy, xx] + \
                            rxplaceholder[nn, rc, yy + ry, xx +
                                          rx] * rxplaceholder_1[ff, rc, ry, rx]
```

与习题 1 不同，这一次调度器是针对整个 `IRModule` 而不是单个 TensorIR 函数创建的。因此，在使用 `sch.get_block`（在当前 `s_tir` API 中对应 `sch.get_sblock`）时，必须同时指定具体的函数名，如下所示。

```python
mod = create_model_via_emit_te()
sch = tvm.s_tir.Schedule(mod)
# TODO
# Step 1. Get blocks
# block = sch.get_sblock(name="your_block_name", func_name="your_function_name")

# Step 2. Inline the padding block (if exists)

# Step 3. Get loops

# Step 4. Organize the loops

# Step 5. decompose reduction

# Step 6. fuse + vectorize / fuse + parallel / fuse + unroll

IPython.display.Code(sch.mod.script(), language="python")

```

同样地，我们可以对变换后的 `IRModule` 进行正确性测试。

```python
test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)
check_equivalence(sch.mod, torch_model, test_loader)

```
