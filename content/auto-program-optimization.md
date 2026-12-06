本章介绍机器学习编译中的**自动程序优化（Automatic Program Optimization）**：从回顾手动变换元张量函数与调度轨迹（Trace）出发，逐步引入随机调度变换（Stochastic Schedule Transformation）、基于搜索空间的自动调优（`MetaSchedule` 与默认 AutoScheduling），并最终将自动调优得到的算子无缝回填至端到端模型执行流程。

## 序言

在过去的几章中，我们学习了如何构建元张量函数（primitive tensor function），并将它们连接起来形成端到端的模型执行。到目前为止，我们主要使用了三种核心抽象：

- 驱动高层执行的计算图（computational graph）视图。
- 元张量函数的抽象。
- 通过环境函数注册（environment function registration）实现的库函数调用。

所有这些元素都封装在一个 `IRModule` 中。大多数 MLC 流程都可以被视为张量函数之间的变换。

同一个程序存在许多不同的变换方式。本章将讨论如何自动化其中的部分流程。

## 准备工作

首先，我们导入必要的依赖项并创建辅助函数。

```python
import tvm
from tvm.ir.module import IRModule
from tvm.script import tirx as T, relax as R
import numpy as np
from tvm import relax
```

```python
import IPython

def code2html(code):
    """Helper function to use pygments to turn the code string into highlighted html."""
    import pygments
    from pygments.lexers import Python3Lexer
    from pygments.formatters import HtmlFormatter
    formatter = HtmlFormatter()
    html = pygments.highlight(code, Python3Lexer(), formatter)
    return "<style>%s</style>%s\n" % (formatter.get_style_defs(".highlight"), html)
```

## 回顾：变换一个元张量函数

让我们先回顾前面章节所做的工作——变换单个元张量函数。

```python
@tvm.script.ir_module
class MyModule:
    @T.prim_func
    def main(
        A: T.Buffer((128, 128), "float32"),
        B: T.Buffer((128, 128), "float32"),
        C: T.Buffer((128, 128), "float32"),
    ):
        T.func_attr({"global_symbol": "main", "tirx.noalias": True})
        for i, j, k in T.grid(128, 128, 128):
            with T.sblock("C"):
                vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                with T.init():
                    C[vi, vj] = 0.0
                C[vi, vj] = C[vi, vj] + A[vi, vk] * B[vk, vj]
```

首先，我们定义一组用于评估的输入与输出。

```python
dtype = "float32"
a_np = np.random.rand(128, 128).astype(dtype)
b_np = np.random.rand(128, 128).astype(dtype)
c_mm = a_np @ b_np
```

我们可以按如下方式编译并运行 `MyModule`。

```python
a_nd = tvm.runtime.tensor(a_np)
b_nd = tvm.runtime.tensor(b_np)
c_nd = tvm.runtime.tensor(np.empty((128, 128), dtype="float32"))

lib = tvm.compile(MyModule, target="llvm")
f_timer_before = lib.mod.time_evaluator("main", tvm.cpu())
print("Time cost of MyModule: %.3f ms" % (f_timer_before(a_nd, b_nd, c_nd).mean * 1000))
```

接下来，我们通过重新组织循环访问模式，对 `MyModule` 做一些变换。

```python
def schedule_mm(sch: tvm.s_tir.Schedule, jfactor=4):
    block_C = sch.get_sblock("C", "main")
    i, j, k = sch.get_loops(block=block_C)
    j_0, j_1 = sch.split(loop=j, factors=[None, jfactor])
    sch.reorder(i, j_0, k, j_1)
    sch.decompose_reduction(block_C, k)
    return sch
```

```python
sch = tvm.s_tir.Schedule(MyModule)
sch = schedule_mm(sch)
IPython.display.HTML(code2html(sch.mod.script()))
```

然后我们可以编译并运行重新组织后的程序。

```python
lib = tvm.compile(sch.mod, target="llvm")
f_timer_after = lib.mod.time_evaluator("main", tvm.cpu())
print("Time cost of MyModule=>schedule_mm: %.3f ms" % (f_timer_after(a_nd, b_nd, c_nd).mean * 1000))
```

### 变换轨迹（Transformation Trace）

除了 `sch.mod` 字段之外，`tir.Schedule` 还提供了另一个字段 `trace`，用于展示得到变换后模块所经历的所有步骤。我们可以使用以下代码将其打印出来。

```python
print(sch.trace)
```

```python
def schedule_mm(sch: tvm.s_tir.Schedule, jfactor=4):
    block_C = sch.get_sblock("C", "main")
    i, j, k = sch.get_loops(block=block_C)
    j_0, j_1 = sch.split(loop=j, factors=[None, jfactor])
    sch.reorder(i, j_0, k, j_1)
    sch.decompose_reduction(block_C, k)
    return sch
```

上述轨迹与我们在 `schedule_mm` 中指定的变换完全一致。需要注意的一点是，轨迹（加上原始程序）为我们提供了一种完整重新推导出最终输出程序的方式。请记住这一点；我们将在本章中持续使用轨迹作为检查变换的另一种手段。

## 随机调度变换（Stochastic Schedule Transformation）

到目前为止，我们都在手动指定对原始 TensorIR 程序所做的每一个变换细节。其中许多选择都是基于我们对底层环境（例如缓存与硬件单元）的理解。

然而，在实践中，我们未必能够准确决定每一个细节。与其强行敲定全部细节，我们更希望指定**有哪些可能的程序变换方式，同时留空部分细节**。

实现这一目标的一种自然方法，是在变换中加入一些随机性（stochastic）元素。以下代码展示了这一做法。

```python
def stochastic_schedule_mm(sch: tvm.s_tir.Schedule):
    block_C = sch.get_sblock("C", "main")
    i, j, k = sch.get_loops(block=block_C)
    j_factors = sch.sample_perfect_tile(loop=j, n=2)
    j_0, j_1 = sch.split(loop=j, factors=j_factors)
    sch.reorder(i, j_0, k, j_1)
    sch.decompose_reduction(block_C, k)
    return sch
```

![`stochastic_schedule_mm` 与 `schedule_mm` 对比](/assets/images/auto_prog_optim_stoch_sch_transformation.png)

让我们将 `stochastic_schedule_mm` 与 `schedule_mm` 并排比较。可以发现，唯一的区别在于如何指定 `j_factors`。在 `schedule_mm` 中，`j_factors` 是由我们作为参数显式传入的；而在 `stochastic_schedule_mm` 中，它来自 `sch.sample_perfect_tile`。

顾名思义，`sch.sample_perfect_tile` 会尝试抽取随机数来填充 `j_factors`。它所采样的因子能够**完美拆分（perfectly split）**该循环。例如，当原始循环长度为 `128` 时，可能的拆分方式包括：`[8, 16]`、`[32, 4]`、`[2, 64]`（注意 $8 \times 16 = 32 \times 4 = 2 \times 64 = 128$）。

让我们先运行以下代码块，观察 `stochastic_schedule_mm` 的效果。尝试多次运行该代码块并观察输出结果的变化，你可能会发现每次运行后 `j_1` 的循环上界都在变化。

```python
sch = tvm.s_tir.Schedule(MyModule)
sch = stochastic_schedule_mm(sch)

IPython.display.HTML(code2html(sch.mod.script()))
```

这里发生的事情是：每次运行 `stochastic_schedule_mm` 时，它都会随机抽取一组不同的 `j_factors`。我们可以打印出最近一次运行的轨迹，以查看采样过程中所做的具体决策。

```python
print(sch.trace)
```

查看轨迹时，请重点关注 `sample_perfect_tile` 中的 `decision=[...]` 部分。它对应于我们上一次调用 `stochastic_schedule_mm` 时 `sample_perfect_tile` 所选中的具体数值。

作为观察 `stochastic_schedule_mm` 不同采样结果的另一种方式，我们可以多次运行以下代码块并查看其轨迹。

```python
sch = tvm.s_tir.Schedule(MyModule)
sch = stochastic_schedule_mm(sch)
print(sch.trace)
```

### 深入理解随机变换

现在让我们更深入地剖析随机调度变换内部究竟发生了什么。我们会发现，它只是对原有确定性变换的一种简单推广，额外引入了两个要素：

- 来自 `sample_perfect_tile` 以及本例未涉及的其他采样操作所生成的随机变量。
- 依赖于这些随机变量来采取动作的调度操作。

让我们尝试逐步执行一次随机变换。

```python
sch = tvm.s_tir.Schedule(MyModule)
block_C = sch.get_sblock("C", "main")
i, j, k = sch.get_loops(block=block_C)
j_factors = sch.sample_perfect_tile(loop=j, n=2)
```

```python
type(j_factors[0])
```

`j_factors` 中的元素并不是真正的整数，而是指向被采样随机变量的**符号变量（symbolic variables）**。我们可以将这些变量传递给变换 API，用以指定诸如分块因子之类的选择。

```python
print(sch.trace)
```

调度轨迹会在 `decisions` 字段中记录这些符号变量的具体取值。因此，后续步骤能够查阅这些决策，从而决定如何拆分循环。

```python
IPython.display.HTML(code2html(sch.mod.script()))
```

如果在当前时刻查看代码，我们会发现模块本身保持不变——因为我们目前仅仅采样了随机变量，尚未基于它们执行任何实际的变换动作。

现在让我们执行部分变换动作：

```python
j_0, j_1 = sch.split(loop=j, factors=j_factors)
sch.reorder(i, j_0, k, j_1)
```

这些动作都会被记录在如下轨迹中。

```python
print(sch.trace)
```

如果我们再次查看代码，变换后的模块此时就已经对应于执行上述动作后的更新版本。

```python
IPython.display.HTML(code2html(sch.mod.script()))
```

我们可以继续做进一步的变换，得到最终状态。

```python
sch.reorder(i, j_0, k, j_1)
sch.decompose_reduction(block_C, k)
```

```python
IPython.display.HTML(code2html(sch.mod.script()))
```

## 在随机变换空间中搜索

你可能已经意识到，取决于每个采样步骤所做出的具体决策，`stochastic_schedule_mm` 实际上构建了一个**可能程序的搜索空间（search space of possible programs）**。

![随机变换搜索空间示意图](/assets/images/auto_prog_optim_transformation_search.png)

回到最初的直觉：我们希望能够指定一组**可能的程序**，而不是仅仅指定单一程序。`stochastic_schedule_mm` 正好做到了这一点。当然，接下来的自然问题就是：哪一个选择才是最优的？

我们需要一个搜索算法来回答这个问题。为了展示这里能做什么，我们先在下面的代码块中尝试最直接的搜索算法——随机搜索（random search）。它会反复运行 `stochastic_schedule_mm`，得到变换后的模块，运行基准测试，并记录历史上的最优结果。

```python
def random_search(mod: tvm.IRModule, num_trials=5):
    best_result = None
    best_sch = None

    for i in range(num_trials):
        sch = stochastic_schedule_mm(tvm.s_tir.Schedule(mod))
        lib = tvm.compile(sch.mod, target="llvm")
        f_timer_after = lib.mod.time_evaluator("main", tvm.cpu())
        result = f_timer_after(a_nd, b_nd, c_nd).mean

        print("=====Attempt %d, time-cost: %.3f ms====" % (i, result * 1000))
        print(sch.trace)

        # book keep the best result so far
        if best_result is None or result < best_result:
            best_result = result
            best_sch = sch      
    
    return best_sch

sch = random_search(MyModule)
```

运行该代码后，可以看到它遍历了若干个候选项，并返回 5 次试验中表现最好的那一次。

```python
print(sch.trace)
```

在工程实践中，我们会使用更聪明的算法。同时，如果我们要针对其他目标设备进行优化，还需要提供诸如在远程设备上执行基准测试之类的附加工具。TVM 的 `meta_schedule` API 正好提供了这些增强能力。

`meta_schedule` 是专门用于支持在可能变换空间中进行搜索的命名空间。在幕后，`meta_schedule` 还完成了许多额外工作：

- 跨多进程并行执行基准测试。
- 使用代价模型（cost model）以避免每次都必须上机实测。
- 直接在变换轨迹（trace）上进行演化搜索（evolutionary search），而不是每次都盲目随机采样。

尽管幕后包含这些精妙机制，其核心思想始终不变：**利用随机变换指定由优质程序构成的搜索空间，借助 `tune_tir` API 在该搜索空间内搜索并找到经过优化的解**。

```python
from tvm.s_tir import meta_schedule as ms

database = ms.tune_tir(
    mod=MyModule,
    target=tvm.target.Target({"kind": "llvm", "num-cores": 1}),
    max_trials_global=64,
    num_trials_per_iter=64,
    space=ms.space_generator.ScheduleFn(stochastic_schedule_mm),
    work_dir="./tune_tmp",
)

sch = ms.tir_integration.compile_tir(database, MyModule, tvm.target.Target({"kind": "llvm", "num-cores": 1}))
```

`tune_tir` 函数会返回在调优过程中找到的优化调度方案。

```python
sch.trace.show()
```

```python
IPython.display.HTML(code2html(sch.mod.script()))
```

```python
lib = tvm.compile(sch.mod, target="llvm")
f_timer_after = lib.mod.time_evaluator("main", tvm.cpu())
print("Time cost of MyModule after tuning: %.3f ms" % (f_timer_after(a_nd, b_nd, c_nd).mean * 1000))
```

### 利用默认的自动调度（AutoScheduling）

在上一节中，我们展示了如何使用自己手工编写的随机变换来调优工作负载。`MetaSchedule` 还自带了一套内置的通用随机变换集合，适用于广泛的 TensorIR 计算。由于搜索空间由系统自动生成，这种方法也被称为**自动调度（auto-scheduling）**。我们只需删去 `space=ms.space_generator.ScheduleFn(stochastic_schedule_mm)` 这一行即可运行它。

在底层，元调度器（meta-scheduler）会分析每个 Block 的数据访问模式与循环模式，并据此向程序提议随机变换。本章不会深入展开这些通用变换的内部实现，但需要指出的是，它们本质上同样是“代码分析 + 随机变换”的结合体。我们可以运用上一节学到的相同机制来增强自动调度能力，后续章节将进一步探讨这一主题。

```python
database = ms.tune_tir(
    mod=MyModule,
    target=tvm.target.Target({"kind": "llvm", "num-cores": 1}),
    max_trials_global=64,
    num_trials_per_iter=64,
    work_dir="./tune_tmp",
)
sch = ms.tir_integration.compile_tir(database, MyModule, tvm.target.Target({"kind": "llvm", "num-cores": 1}))
```

```python
lib = tvm.compile(sch.mod, target="llvm")
f_timer_after = lib.mod.time_evaluator("main", tvm.cpu())
print("Time cost of MyModule after tuning: %.3f ms" % (f_timer_after(a_nd, b_nd, c_nd).mean * 1000))
```

调优后的运行速度比我们最初的代码快得多。我们可以粗略查看其轨迹与最终代码。就本章目标而言，你不需要理解其中的所有变换。从高层次看，该轨迹主要包含：

- 更多层级的循环分块（loop tiling）变换。
- 中间计算的向量化（vectorization）。
- 循环的并行化（parallelization）与展开（unrolling）。

```python
sch.trace.show()
```

```python
IPython.display.HTML(code2html(sch.mod.script()))
```

### 阶段小结

让我们先对目前学到的内容做一个阶段检查：

- 随机调度使我们能够表达“有哪些可能的变换”。
- `MetaSchedule` 的 `tune_tir` API 帮助我们在搜索空间中找到高性能解。
- `MetaSchedule` 内置了一套默认的通用随机变换集合，覆盖广泛的搜索空间。

## 将优化结果放回端到端模型执行

至此，我们已经学会了如何对单个元张量函数实施自动程序优化。那么，如何将其放回并提升端到端模型的执行性能呢？

从 MLC 的视角来看，自动搜索是一个模块化的步骤：我们只需要用调优得到的新实现替换原来的元张量函数实现即可。

我们将复用上一章中的两层 MLP 示例。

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

```python
import matplotlib.pyplot as plt

plt.figure()
plt.imshow(img[0])
plt.colorbar()
plt.grid(False)
plt.show()

print("Class:", class_names[label[0]])
```

我们同样下载本例将使用的预打包模型参数。

```python
# Hide outputs
!wget -nc https://github.com/mlc-ai/web-data/raw/main/models/fasionmnist_mlp_params.pkl
```

![FashionMNIST MLP 模型结构](/assets/images/e2e_fashionmnist_mlp_model.png)

作为提醒，上图展示了我们关注的模型结构。

```python
import pickle as pkl
mlp_params = pkl.load(open("fasionmnist_mlp_params.pkl", "rb"))

data_nd = tvm.runtime.tensor(img.reshape(1, 784))
nd_params = {k: tvm.runtime.tensor(v) for k, v in mlp_params.items()}
```

我们使用一个混合模块（mixture module）：其中大部分组件调用外部环境函数，同时包含一个 TensorIR 函数 `linear0`。

```python
@tvm.script.ir_module
class MyModuleMixture: 
    @T.prim_func
    def linear0(X: T.Buffer((1, 784), "float32"), 
                W: T.Buffer((128, 784), "float32"), 
                B: T.Buffer((128,), "float32"), 
                Z: T.Buffer((1, 128), "float32")):
        T.func_attr({"global_symbol": "linear0", "tirx.noalias": True})
        Y = T.alloc_buffer((1, 128), "float32")
        for i, j, k in T.grid(1, 128, 784):
            with T.sblock("Y"):
                vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                with T.init():
                    Y[vi, vj] = T.float32(0)
                Y[vi, vj] = Y[vi, vj] + X[vi, vk] * W[vj, vk]
    
        for i, j in T.grid(1, 128):
            with T.sblock("Z"):
                vi, vj = T.axis.remap("SS", [i, j])
                Z[vi, vj] =  Y[vi, vj] + B[vj]

    @R.function
    def main(x: R.Tensor((1, 784), "float32"), 
             w0: R.Tensor((128, 784), "float32"), 
             b0: R.Tensor((128,), "float32"), 
             w1: R.Tensor((10, 128), "float32"), 
             b1: R.Tensor((10,), "float32")):
        with R.dataflow():
            lv0 = R.call_dps_packed("linear0", (x, w0, b0), R.Tensor((1, 128), dtype="float32"))
            lv1 = R.call_dps_packed("env.relu", (lv0,), R.Tensor((1, 128), dtype="float32"))
            out = R.call_dps_packed("env.linear", (lv1, w1, b1), R.Tensor((1, 10), dtype="float32"))
            R.output(out)
        return out
```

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

我们可以绑定模型参数并检查它是否能给出正确的预测结果。

```python
MyModuleWithParams = relax.transform.BindParams("main", nd_params)(MyModuleMixture)
```

```python
target = tvm.target.Target("llvm", host="llvm")
ex = tvm.compile(MyModuleWithParams, target)
vm = relax.VirtualMachine(ex, tvm.cpu())

nd_res = vm["main"](data_nd)

pred_kind = np.argmax(nd_res.numpy(), axis=1)
print("MyModuleWithParams Prediction:", class_names[pred_kind[0]])
```

下面的代码用于评估变换前模块的运行时开销。需要注意，由于这是一个较小的模型，不同运行之间的测量数值可能会略有波动，因此我们只需关注整体量级即可。

```python
ftimer = vm.module.time_evaluator("main", tvm.cpu(), number=100)

print("MyModuleWithParams time-cost: %g ms" % (ftimer(data_nd).mean * 1000))
```

现在我们已经准备好对 `linear0` 进行调优。整体流程总结如下图所示。

![端到端模型自动程序优化流程](/assets/images/auto_prog_optim_optim_flow.png)

目前调优 API 只接受包含单个 `main` 函数的 `IRModule`，因此我们先将 `linear0` 提取出来，作为另一个模块的 `main` 函数传入调优流程。

```python
mod_linear = tvm.IRModule.from_expr(MyModuleMixture["linear0"].with_attr("global_symbol", "main"))
IPython.display.HTML(code2html(mod_linear.script()))
```

```python
database = ms.tune_tir(
    mod=mod_linear,
    target=tvm.target.Target({"kind": "llvm", "num-cores": 1}),
    max_trials_global=64,
    num_trials_per_iter=64,
    work_dir="./tune_tmp",
)
sch = ms.tir_integration.compile_tir(database, mod_linear, tvm.target.Target({"kind": "llvm", "num-cores": 1}))
```

现在，我们需要用调优后的新函数替换原始的 `linear0`。具体做法是先获取 `global_var`——它是 `IRModule` 内部函数的“指针（pointer）”引用，然后调用 `update_func` 将原函数替换为新函数。

```python
MyModuleWithParams2 = relax.transform.BindParams("main", nd_params)(MyModuleMixture)
new_func = sch.mod["main"].with_attr("global_symbol", "linear0")
gv = MyModuleWithParams2.get_global_var("linear0")
MyModuleWithParams2.update_func(gv, new_func)
IPython.display.HTML(code2html(MyModuleWithParams2.script()))
```

从上面的代码中可以看到，`linear0` 已经被成功替换。

```python
target = tvm.target.Target("llvm", host="llvm")
ex = tvm.compile(MyModuleWithParams2, target)
vm = relax.VirtualMachine(ex, tvm.cpu())

nd_res = vm["main"](data_nd)

pred_kind = np.argmax(nd_res.numpy(), axis=1)
print("MyModuleWithParams2 Prediction:", class_names[pred_kind[0]])
```

再次运行计时代码，可以发现执行耗时出现了可观的下降，这主要得益于调优后的新 `linear0` 函数。

```python
ftimer = vm.module.time_evaluator("main", tvm.cpu(), number=50)

print("MyModuleWithParams2 time-cost: %g ms" % (ftimer(data_nd).mean * 1000))
```

## 讨论

你可能已经注意到，前面两章聚焦于**抽象（abstraction）**，而从本章开始，我们的重心转向了**变换（transformation）**。随机变换用于表达“哪些方面可能值得优化”，而无需提前钉死所有具体选择；`meta_schedule` API 则帮助我们在可能变换组成的空间中搜索并挑出最优方案。

同样重要的是，将搜索结果重新放回端到端执行流的过程，本质上只是用调优得到的新实现去替换原有函数的实现。

由此我们再次印证了如下图所示的通用 MLC 流程。在后续课程中，我们将介绍更多针对元张量函数与计算图函数的变换手段。一个优秀的 MLC 流程正是将这些变换有机组合起来，最终生成高效的部署形态。

![通用 MLC 编译流程](/assets/images/mlc_process.png)

## 总结

- 随机变换帮助我们声明由可能程序构成的搜索空间。
- `MetaSchedule` 在搜索空间内进行搜索并找出优化后的程序。
- 我们可以借助另一次变换，将原始元张量函数替换为优化后的版本，从而更新整个端到端执行流程。
