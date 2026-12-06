## 序言

机器学习编译（MLC）中的大多数流程都可以视为张量函数（tensor function）之间的变换。在前面的章节中，我们学习了如何单独对每个元张量函数（primitive tensor function）进行变换。在本章中，我们将讨论计算图（computational graph）层面的高层变换。

![以张量函数变换视角看典型的 MLC 流程。](/assets/images/mlc-elem-transform.png)

## 准备工作

首先，我们导入所需的依赖库。

```python
# This is needed for deferring annotation parsing in TVMScript
import tvm
from tvm.ir.module import IRModule
from tvm.script import tirx as T, relax as R
from tvm import relax, topi
import numpy as np
```

## 模式匹配与重写

首先，让我们从下面这个例子开始。

```python
@tvm.script.ir_module
class MyModule:
    @R.function
    def main(x: R.Tensor((3, 4), "float32"), y: R.Tensor((3, 4), "float32")):
        with R.dataflow():
            lv0 = relax.op.multiply(x, y)
            gv0 = relax.op.add(lv0, y)
            R.output(gv0)
        return gv0
```

`MyModule` 包含一个 Relax 函数，其中有两个高层算子：`relax.op.multiply` 和 `relax.op.add`。我们的目标是找到这两个算子，并将它们替换为对 `relax.op.ewise_fma` 算子的调用。

在深入具体实现方法之前，让我们先检视构成 `MyModule` 的数据结构。每个 `IRModule` 包含一组函数，而函数体由一组称为抽象语法树（Abstract Syntax Tree, AST）的数据结构组成。

```python
relax_func = MyModule["main"]
```

每个函数都由一个 `relax.expr.Function` 节点表示。

```python
type(relax_func)
```

函数包含一个参数列表：

```python
relax_func.params
```

函数还包含一个 `body` 字段，用于表示函数的返回值以及函数中的一组绑定块（binding block）。

```python
func_body = relax_func.body
type(func_body)
```

函数体 `SeqExpr` 包含一个（绑定）块序列：

```python
func_body.blocks
```

```python
dataflow_block = func_body.blocks[0]
```

在这个具体例子中，我们只有一个数据流块（dataflow block），其中包含两条绑定（binding）。每条绑定分别对应以下两行代码之一：

```python
lv0 = relax.op.multiply(x, y)
gv0 = relax.op.add(lv0, y)
```

```python
dataflow_block.bindings
```

```python
binding = dataflow_block.bindings[0]
```

每条绑定都有一个 `var` 字段，对应绑定语句左侧的变量（`lv0`、`gv0`）。

```python
binding.var
```

而它的 `value` 字段对应绑定语句的右侧。每个 `value` 字段都是一个 `relax.Call` 节点，表示对某个元函数的调用。

```python
binding.value
```

![Relax 函数的数据结构](/assets/images/relax_func_data_structure.png)

上图总结了该特定函数所涉及的完整数据结构。

重写程序的一种方法是递归遍历 `MyModule` 的 AST 并生成变换后的 AST。我们当然可以直接用现有的 Python API 来手写递归遍历，不过借助额外的工具支持可以大幅简化这一过程。下面的代码块遵循一种称为**访问者模式（visitor pattern）**的设计模式，它允许我们访问每一个 AST 节点并将其重写为变换后的版本。

```python
@relax.expr_functor.mutator
class EwiseFMARewriter(relax.PyExprMutator):
    def visit_call_(self, call):
        call = self.visit_expr_post_order(call)
        add_op = tvm.ir.Op.get("relax.add")
        multiply_op = tvm.ir.Op.get("relax.multiply")
        ewise_fma_op = tvm.ir.Op.get("relax.ewise_fma")

        if call.op != add_op:
            return call

        value = self.lookup_binding(call.args[0])
        if not isinstance(value, relax.Call) or value.op != multiply_op:
            return call

        fma_call = relax.Call(
            ewise_fma_op, [value.args[0], value.args[1], call.args[1]], None, None
        )
        return fma_call


updated_fn = EwiseFMARewriter().visit_expr(MyModule["main"])
updated_fn.show()
```

现在可以运行上述代码。注意，重写结果将 `gv0` 替换为了融合算子，但代码中仍然保留了 `lv0`。我们可以使用 `remove_all_unused` 来进一步化简代码块。

```python
relax.analysis.remove_all_unused(updated_fn).show()
```

## 融合线性层与 ReLU

现在我们对计算图重写有了初步体会，接下来在一个端到端模型上尝试这一技术。

```python
# Hide outputs
!wget https://github.com/mlc-ai/web-data/raw/main/models/fasionmnist_mlp_params.pkl
```

```python
import pickle as pkl
mlp_params = pkl.load(open("fasionmnist_mlp_params.pkl", "rb"))
```

下面的代码重构了我们在前面章节中使用过的 FashionMNIST MLP 模型。为了简化说明，我们直接使用高层算子（例如 `relax.op.add` 和 `relax.op.matmul`）来构建模型。

```python
def create_model():
    bb = relax.BlockBuilder()
    x = relax.Var("x", relax.TensorStructInfo((1, 784), "float32"))
    w0 = relax.const(mlp_params["w0"], "float32")
    b0 = relax.const(mlp_params["b0"], "float32")
    w1 = relax.const(mlp_params["w1"], "float32")
    b1 = relax.const(mlp_params["b1"], "float32")
    with bb.function("main", [x]):
        with bb.dataflow():
            lv0 = bb.emit(relax.op.matmul(x, relax.op.permute_dims(w0)))
            lv1 = bb.emit(relax.op.add(lv0, b0))
            lv2 = bb.emit(relax.op.nn.relu(lv1))
            lv3 = bb.emit(relax.op.matmul(lv2, relax.op.permute_dims(w1)))
            lv4 = bb.emit(relax.op.add(lv3, b1))
            gv = bb.emit_output(lv4)
        bb.emit_func_output(gv)

    return bb.get()

MLPModel = create_model()
MLPModel.show()
```

我们的目标是将线性层（`matmul`）和加法（`add`）操作“融合（fuse）”到一个分组中。下面的代码通过以下步骤实现这一目标：

- 识别 `matmul` 和 `add` 模式。
- 生成一个新的融合子函数（fused sub-function），在其内部调用 `matmul` 和 `add` 算子。
- 将原本的 `matmul` 和 `add` 替换为对该融合子函数的调用。

```python
@relax.expr_functor.mutator
class MatmulAddFusor(relax.PyExprMutator):
    def __init__(self, mod: IRModule) -> None:
        super().__init__()
        self.mod_ = mod
        # cache pre-defined ops
        self.add_op = tvm.ir.Op.get("relax.add")
        self.matmul_op = tvm.ir.Op.get("relax.matmul")
        self.counter = 0

    def transform(self) -> IRModule:
        for global_var, func in self.mod_.functions.items():
            if not isinstance(func, relax.Function):
                continue
            # avoid already fused primitive functions
            if func.attrs is not None and "Primitive" in func.attrs.keys() and func.attrs["Primitive"] != 0:
                continue
            updated_func = self.visit_expr(func)
            updated_func = relax.analysis.remove_all_unused(updated_func)
            self.builder_.update_func(global_var, updated_func)

        return self.builder_.get()

    def visit_call_(self, call):
        call = self.visit_expr_post_order(call)

        def match_call(node, op):
            if not isinstance(node, relax.Call):
                return False
            return node.op == op

        # pattern match matmul => add
        if not match_call(call, self.add_op):
            return call

        value = self.lookup_binding(call.args[0])
        if value is None:
            return call

        if not match_call(value, self.matmul_op):
            return call

        x = value.args[0]
        w = value.args[1]
        b = call.args[1]

        # construct a new fused primitive function
        param_x = relax.Var("x" ,relax.TensorStructInfo(x.struct_info.shape, x.struct_info.dtype))
        param_w = relax.Var("w" ,relax.TensorStructInfo(w.struct_info.shape, w.struct_info.dtype))
        param_b = relax.Var("b" ,relax.TensorStructInfo(b.struct_info.shape, b.struct_info.dtype))

        bb = relax.BlockBuilder()

        fn_name = "fused_matmul_add%d" % (self.counter)
        self.counter += 1
        with bb.function(fn_name, [param_x, param_w, param_b]):
            with bb.dataflow():
                lv0 = bb.emit(relax.op.matmul(param_x, param_w))
                gv = bb.emit_output(relax.op.add(lv0, param_b))
            bb.emit_func_output(gv)

        # Add Primitive attribute to the fused funtions
        fused_fn = bb.get()[fn_name].with_attr("Primitive", 1)
        global_var = self.builder_.add_func(fused_fn, fn_name)

        # construct call into the fused function
        return relax.Call(global_var, [x, w, b], None, None)

@tvm.ir.transform.module_pass(opt_level=2, name="MatmulAddFuse")
class FuseDenseAddPass:
    """The wrapper for the LowerTensorIR pass."""
    def transform_module(self, mod, ctx):
        return MatmulAddFusor(mod).transform()


MLPFused = FuseDenseAddPass()(MLPModel)
MLPFused.show()
```

### 为什么要创建子函数

在上面的例子中，我们创建了两个以前缀 `fused_matmul_add` 命名的子函数。这些子函数的函数体保留了融合算子所要执行运算的完整信息。该重写的另一种替代方案是直接为融合算子创建一个单独的元算子（例如 `ewise_fma`）。然而，当我们需要融合更多算子时，可能出现的算子组合数量会呈指数级增长。通过子函数将融合后的运算组织在一起，既能为后续的代码降级（lowering）提供同等充分的信息，又无需为每一种融合模式都引入一个专用的高层算子。

## 映射到 TensorIR 调用

融合后的 `IRModule` 仅包含对高层算子的调用。为了进行进一步的底层优化与代码生成，我们需要将这些高层元算子翻译为对应的 TensorIR 函数（或环境库函数）。

下面的代码将高层算子重新映射为对应的 TensorIR 函数。这里我们利用了每个 `Mutator` 内部的块构建器（block builder），并通过 `call_te` 返回变换后的值。

```python
@relax.expr_functor.mutator
class LowerToTensorIR(relax.PyExprMutator):
    def __init__(self, mod: IRModule, op_map) -> None:
        super().__init__()
        self.mod_ = mod
        self.op_map = {
            tvm.ir.Op.get(k): v for k, v in op_map.items()
        }


    def visit_call_(self, call):
        call = self.visit_expr_post_order(call)

        if call.op in self.op_map:
            return self.op_map[call.op](self.builder_, call)
        return call

    def transform(self) -> IRModule:
        for global_var, func in self.mod_.functions.items():
            if not isinstance(func, relax.Function):
                continue
            updated_func = self.visit_expr(func)
            self.builder_.update_func(global_var, updated_func)

        return self.builder_.get()


def map_matmul(bb, call):
    x, w = call.args
    return bb.call_te(topi.nn.matmul, x, w)

def map_add(bb, call):
    a, b = call.args
    return bb.call_te(topi.add, a, b)

def map_relu(bb, call):
    return bb.call_te(topi.nn.relu, call.args[0])

def map_transpose(bb, call):
    return bb.call_te(topi.transpose, call.args[0], )

op_map = {
  "relax.matmul": map_matmul,
  "relax.add": map_add,
  "relax.nn.relu": map_relu,
  "relax.permute_dims": map_transpose
}

@tvm.ir.transform.module_pass(opt_level=0, name="LowerToTensorIR")
class LowerToTensorIRPass:
    """The wrapper for the LowerTensorIR pass."""
    def transform_module(self, mod, ctx):
        return LowerToTensorIR(mod, op_map).transform()


MLPModelTIR = LowerToTensorIRPass()(MLPFused)
MLPModelTIR.show()
```

注意，在上面的代码中，`fused_matmul_add0` 和 `fused_matmul_add1` 仍然是高层 Relax 函数，它们内部调用了对应的 TensorIR `matmul` 和 `add` 函数。我们可以将它们合并为单个 TensorIR 函数，随后便可用于后续的底层优化与代码生成阶段。

```python
MLPModelFinal = relax.transform.FuseTIR()(MLPModelTIR)
MLPModelFinal.show()
```

## 构建并运行

现在我们可以构建最终的模块，并用一张示例图片来测试运行效果。

```python
# Hide outputs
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
target = tvm.target.Target("llvm", host="llvm")
ex = tvm.compile(MLPModelFinal, target)
vm = relax.VirtualMachine(ex, tvm.cpu())
data_nd = tvm.runtime.tensor(img.reshape(1, 784))

nd_res = vm["main"](data_nd)

pred_kind = np.argmax(nd_res.numpy(), axis=1)
print("MLPModule Prediction:", class_names[pred_kind[0]])
```

## 讨论

本节再次回到了我们在整门课程中反复强调的主题——计算图之间的**变换（transformation）**。尽管示例非常精简，这一系列变换却完整涵盖了 MLC 流程中两项至关重要的优化：算子融合（fusion）与循环级代码降级（loop-level code lowering）。

真实世界中的 MLC 流程包含更为强大且健壮的变换。例如，我们刚才实现的融合 Pass 在遇到某个 `dense`/`matmul` 算子同时被两个后续 `add` 算子引用时，可能会产生重复的矩阵乘计算；而健壮的融合 Pass 会检测这种多扇出（multi-fanout）情况并选择跳过。此外，我们也不希望为每一种算子组合手工编写匹配规则；相反，TVM 内置的融合器会直接分析 TensorIR 函数的循环模式，并据此自动做出融合决策。

值得注意的是，这些变换彼此之间都是可组合（composable）的。例如，我们可以先运行自定义融合器来支持想要探索的新融合模式，然后再将其结果送入内置的融合器来完成其余步骤。

![MLC 编译流程](/assets/images/mlc_process.png)

## 总结

- 我们可以通过重写计算图数据结构来优化张量程序。
- 可以利用访问者模式（visitor pattern）来重写调用（`Call`）节点。
- 我们可以执行多种计算图变换，例如算子融合以及循环级程序降级。
