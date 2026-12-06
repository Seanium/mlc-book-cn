前面各章聚焦于单个元张量函数（TensorIR `PrimFunc`）内部的循环变换、线程映射与访存优化；本章将视野上移至**计算图层（Relax Graph Level）**，系统剖析机器学习编译器如何通过 **AST 访问者模式（Visitor Pattern）**、`DataflowBlock` 纯度不变量、**子函数分组融合（`FuseOps`）**以及 **TensorIR 函数合并（`FuseTIR`）**，将离散的高层算子流逐步降级并融合为高算术强度的底层融合内核。

![以张量函数变换视角看典型的 MLC 流程：从高层计算图变换到元张量函数优化](/assets/images/mlc-elem-transform.png)

## 一、Relax 计算图的 AST 层级与 `DataflowBlock` 纯度保证

在实施任何计算图优化之前，必须先明确编译器的操作对象：Relax 并非扁平的邻接表，而是采用 **A-Normal Form（ANF）** 风格的嵌套抽象语法树（AST）。以如下最简的乘加模块为例：

```python
import tvm
from tvm.ir.module import IRModule
from tvm.script import tirx as T, relax as R
from tvm import relax, topi
import numpy as np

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

我们可以通过 Python API 逐层拆解 `MyModule["main"]` 的内存对象结构：

```python
relax_func = MyModule["main"]       # relax.expr.Function
relax_func.params                   # [x, y]
func_body = relax_func.body         # relax.expr.SeqExpr
dataflow_block = func_body.blocks[0]# relax.expr.DataflowBlock
binding = dataflow_block.bindings[0]# relax.expr.VarBinding(var=lv0, value=relax.Call(...))
```

![Relax 函数内部的 AST 数据结构层级：Function → SeqExpr → DataflowBlock → VarBinding → Call](/assets/images/relax_func_data_structure.png)

### 为什么需要 `DataflowBlock`？纯度不变量与图变换的合法性前提

在通用编程语言的 IR 中，随意重排、删除或融合两条函数调用语句极易破坏程序语义（例如函数内部存在全局状态修改、原地张量覆写或异常控制流）。Relax 引入 `DataflowBlock` 的核心目的，就是在**类型与语法层面划定一块严格无副作用的纯数据流子区域（Pure Dataflow Region）**，从而使计算图优化 Pass 无需执行昂贵的跨过程别名分析即可保证变换正确性。

| 语义维度 | `DataflowBlock`（`with R.dataflow():`） | 普通 `BindingBlock` |
| :--- | :--- | :--- |
| **纯度要求（Purity）** | 块内每条绑定必须为**纯函数操作**（无全局状态读写、无原地覆写 / in-place mutation、无 I/O） | 允许含副作用的调用（如 `R.call_dps_packed`、原地更新 KV-Cache、`print` 等） |
| **控制流限制** | 块内不允许分支（`If`）与循环，严格形成单入口单出口的纯 DAG | 允许分支跳转、嵌套 `SeqExpr` 与动态控制流 |
| **变量作用域与逃逸规则** | 内部中间变量为 `DataflowVar`（如 `lv0`），**禁止逃逸出当前块**；只有经 `R.output(gv0)` 显式导出的普通 `Var` 才能被块外引用 | 所有 `Var` 均可在后续块或返回值中直接引用 |
| **支持的合法变换** | 死代码消除（DCE）、公共子表达式消除（CSE）、拓扑重排、算子融合（`FuseOps` / `FuseTIR`） | 必须严格保持原始求值顺序，仅允许保守变换 |

<div class="callout" markdown="1">
<strong>工程核心洞察：<code>DataflowVar</code> 是死代码消除与算子融合的“安全护栏”</strong><br>
由于编译器在 IR 校验阶段即强制保证 <code>DataflowVar</code>（如 <code>lv0</code>）不能在 <code>DataflowBlock</code> 外部被引用，当我们将 <code>gv0 = add(lv0, y)</code> 重写为 <code>gv0 = ewise_fma(x, y, y)</code> 后，只要在当前 <code>DataflowBlock</code> 局部范围内确认 <code>lv0</code> 的使用计数（use-count）降为 0，且 <code>multiply</code> 属于纯算子，即可在 $O(|V|+|E|)$ 线性时间内安全删除 <code>lv0</code> 的绑定，而无需担心外部代码块或外部指针持有其引用。
</div>

## 二、基于访问者模式（Visitor Pattern）的模式匹配与图重写

对 Relax AST 执行改写时，直接手写递归不仅繁琐，还容易遗漏变量作用域绑定与结构信息（`StructInfo`）推导。TVM 提供了 `relax.PyExprMutator` 基类，内部封装了：

1. **自动 SSA 绑定环境追踪**：在遍历每个 `VarBinding(var, value)` 时，自动将 `var -> value` 存入内部哈希表，供 `self.lookup_binding(var)` 在 $O(1)$ 时间内反查任意操作数的定义表达式。
2. **内部 `BlockBuilder`（`self.builder_`）**：负责规范化（normalize）新生成的表达式、重新推导 `TensorStructInfo` 并发射到新的绑定块。
3. **后序遍历接口（`self.visit_expr_post_order(call)`）**：先递归改写 `call` 的所有实参子树，再对当前 `call` 节点执行模式匹配。

下面完整展示了将 `multiply` + `add` 融合为单个高层算子 `relax.ewise_fma` 的重写器：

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

### 为什么必须追加 `remove_all_unused`？

上述 `EwiseFMARewriter` 按前向顺序访问 `DataflowBlock` 中的绑定：
1. 先访问 `lv0 = multiply(x, y)`：不匹配 `add_op`，原样保留并发射到新块。
2. 再访问 `gv0 = add(lv0, y)`：匹配成功，通过 `lookup_binding(lv0)` 找到 `multiply(x, y)`，将 `gv0` 的右值改写为 `ewise_fma(x, y, y)`。

此时，新生成的 `DataflowBlock` 中仍残留一条无人使用的死绑定 `lv0 = multiply(x, y)`。调用 `relax.analysis.remove_all_unused(updated_fn)` 会从函数返回值与 `R.output` 出发执行**反向活跃性分析（Backward Liveness Analysis）**，标记所有可达绑定，并清除不可达的纯 `DataflowVar` 绑定：

```python
relax.analysis.remove_all_unused(updated_fn).show()
```

## 三、算子融合的硬件收益推导：HBM 访存流量与 Roofline 算术强度

从体系结构视角看，算子融合的核心收益并非减少算术指令数（FLOPs 通常完全不变，仅在 FMA 融合时将 `MUL` + `ADD` 合并为单条硬件 `FFMA` 指令），而是**消除中间张量在片外显存/主存（HBM / DRAM）上的“落盘写回 + 重新读取”往返流量**，并减少 Kernel Launch 调度开销。

### 推导 1：逐元素乘加融合（`multiply` + `add` → `ewise_fma`）

设张量 $x, y \in \mathbb{R}^{N}$，数据类型为 `float32`（每元素 $b = 4\text{ B}$），忽略缓存容量的极限大张量场景：

- **未融合（2 次独立 Kernel 启动）**：
  - Kernel 1 (`lv0 = multiply(x, y)`)：读 `x`（$Nb$）、读 `y`（$Nb$）、写 `lv0`（$Nb$）$\Rightarrow 3Nb$ 字节。
  - Kernel 2 (`gv0 = add(lv0, y)`)：读 `lv0`（$Nb$）、读 `y`（$Nb$）、写 `gv0`（$Nb$）$\Rightarrow 3Nb$ 字节。
  - 总访存字节与算术强度（Arithmetic Intensity, AI）：

$$
\text{Bytes}_{\text{unfused}} = 6Nb = 24N\text{ B}, \qquad \text{FLOPs} = 2N, \qquad \mathrm{AI}_{\text{unfused}} = \frac{2N}{24N} = \frac{1}{12} \approx 0.083\text{ FLOP/B}
$$

- **融合后（单次 `ewise_fma(x, y, y)` Kernel）**：
  - 每个线程将 `x[i]`、`y[i]` 一次载入寄存器，在寄存器内完成 `x[i] * y[i] + y[i]` 后直接写回 `gv0[i]`；中间张量 `lv0` **完全驻留于寄存器，零字节写入 HBM**。
  - 总访存字节与算术强度：

$$
\text{Bytes}_{\text{fused}} = 3Nb = 12N\text{ B}, \qquad \mathrm{AI}_{\text{fused}} = \frac{2N}{12N} = \frac{1}{6} \approx 0.167\text{ FLOP/B}
$$

结论：在内存带宽受限区（Memory-Bound Regime），`ewise_fma` 将总访存量**精确减半（节省 $50\%$ HBM 流量）**，理论端到端吞吐直接提升 **$2.0\times$**（若三个输入张量 $x, y, z$ 互不相同，则访存由 $6Nb$ 降至 $4Nb$，节省 $33.3\%$，提速 $1.5\times$）。

### 推导 2：矩阵乘与尾声算子融合（`Matmul + Add + ReLU`）

考虑通用线性层及其尾声（Epilogue）：$X \in \mathbb{R}^{M \times K}$，$W \in \mathbb{R}^{K \times N}$，$B \in \mathbb{R}^{N}$，数据类型字节宽为 $b$：

$$
Y_0 = X W \in \mathbb{R}^{M \times N}, \qquad Y_1 = Y_0 + B \in \mathbb{R}^{M \times N}, \qquad Y_2 = \mathrm{ReLU}(Y_1) \in \mathbb{R}^{M \times N}
$$

- **总计算量**：矩阵乘 $2MNK$ FLOPs + 偏置加 $MN$ FLOPs + ReLU 比较 $MN$ FLOPs $\approx 2MNK$ FLOPs。
- **未融合总 HBM 流量**（假设每次 Kernel 均从 HBM 读入并写回完整张量）：

$$
\text{Bytes}_{\text{unfused}} = \underbrace{(MK + KN + MN)b}_{\text{Matmul}} + \underbrace{(MN + N + MN)b}_{\text{Add}} + \underbrace{(MN + MN)b}_{\text{ReLU}} = (MK + KN + 5MN + N)b
$$

- **融合后总 HBM 流量**（`Add` 与 `ReLU` 在 `Matmul` 累加器寄存器写回 HBM 前就地完成）：

$$
\text{Bytes}_{\text{fused}} = (MK + KN + N + MN)b
$$

- **节省的 HBM 流量与相对带宽缩减比**：

$$
\Delta \text{Bytes} = 4MNb \quad (\text{每融合 1 个逐元素尾声算子，精确消除 } 2MNb \text{ 的中间读写})
$$

$$
\text{流量节省比例} = \frac{4MN}{MK + KN + 5MN + N}
$$

| 典型负载场景（FP32, $b=4\text{ B}$） | 维度 $(M, K, N)$ | 未融合访存 | 融合后访存 | 消除的中间流量 | 瓶颈与加速机理分析 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **逐元素乘加** (`mul+add`) | $N = 10^6$ | $24.0\text{ MB}$ | $12.0\text{ MB}$ | **$50.0\%$** | 纯内存带宽受限，端到端接近 $2\times$ 提速 |
| **FashionMNIST MLP 首层（单样本）** | $(1, 784, 128)$ | $404.5\text{ KB}$ | $402.4\text{ KB}$ | $0.5\%$ | $M=1$ 时权重 $W$（$401.4\text{ KB}$）占主导，融合主要收益在于**减少 Kernel Launch 延迟** |
| **大 Batch 线性层 + Add + ReLU** | $(1024, 784, 1024)$ | $27.2\text{ MB}$ | $10.4\text{ MB}$ | **$61.7\%$** | $MN$ 激活张量庞大，消除 2 次完整读写后，尾声从内存瓶颈彻底隐身于 GEMM 算力之后 |

## 四、端到端 FashionMNIST MLP 融合与“子函数分组”设计哲学

下面先加载预训练的 FashionMNIST MLP 参数，并用 `relax.BlockBuilder` 构造包含两层线性变换（`matmul` + `add`）与一层 `relu` 的高层 Relax 模型：

```python
# 下载模型参数
!wget https://github.com/mlc-ai/web-data/raw/main/models/fasionmnist_mlp_params.pkl
```

```python
import pickle as pkl
mlp_params = pkl.load(open("fasionmnist_mlp_params.pkl", "rb"))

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

### 为什么不直接发明一个 `relax.op.matmul_add` 算子，而是创建 `Primitive=1` 子函数？

假设基础算子库包含 $m$ 种高层算子，任意长度不超过 $L$ 的融合链就会催生 $O(m^L)$ 种组合（例如 `matmul+add`、`matmul+add+relu`、`matmul+add+gelu+dropout`、`conv2d+bn+silu+residual_add`……）。若为每种模式单独在编译器前端注册一个新算子，会导致**算子集合组合爆炸**，且每个后端降级规则都要重复维护。

Relax 采用**子函数封装（Sub-function Partitioning）**策略彻底化解该问题：
1. 将匹配到的子图抽取为一个独立的 `relax.Function`（如 `fused_matmul_add0`），函数体内部依然保留标准的 `matmul` + `add` 组合语义。
2. 给该子函数附加属性 `Primitive=1`（表示它是一个不可再分的融合原语边界）。
3. 将主函数 `main` 中原有的两个调用替换为对该子函数 `GlobalVar` 的单次调用。

以下是完整的 `MatmulAddFusor` 与 `FuseDenseAddPass` 实现：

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

<div class="callout" markdown="1">
<strong>关键代码细节剖析：<code>Primitive=1</code> 标记的双重作用</strong><br>
1. <strong>防重复匹配守卫</strong>：在 <code>transform()</code> 中检查 <code>func.attrs["Primitive"] != 0</code> 并跳过，确保已融合生成的子函数不会被再次递归改写（如果二次运行该 Pass）。<br>
2. <strong>下游 <code>FuseTIR</code> 的触发契约</strong>：TVM 内置的 <code>relax.transform.FuseTIR()</code> 正是通过扫描模块中带有 <code>Primitive=1</code> 属性的 Relax 子函数，识别出哪些子函数体应当被合并为单个 TensorIR <code>PrimFunc</code>！
</div>

## 五、降级到 TensorIR 与 `FuseOps` / `FuseTIR` 内部机制全解析

至此，`MLPFused` 仍完全停留在高层 Relax 算子层。要生成可运行、可调度的机器代码，需要走完从 **Relax 高层算子 → 独立 TensorIR 函数 → 融合单一 TensorIR 函数** 的完整降级流水线：

```text
[阶段 1: MLPModel]             高层 Relax 算子流 (matmul, add, relu, permute_dims)
        │
        ▼  FuseDenseAddPass (或生产级 relax.transform.FuseOps)
[阶段 2: MLPFused]             main 调用 Primitive=1 子函数 fused_matmul_add0/1
        │
        ▼  LowerToTensorIRPass (或生产级 relax.transform.LegalizeOps)
[阶段 3: MLPModelTIR]          fused_matmul_add0 内部变为 R.call_tir(matmul) + R.call_tir(add)
        │
        ▼  relax.transform.FuseTIR()
[阶段 4: MLPModelFinal]        fused_matmul_add0 变为单一 T.prim_func（含 T_matmul 与 T_add 两个 Block）
        │
        ▼  TensorIR Schedule / MetaSchedule + tvm.compile
[阶段 5: 可执行 VM 模块]        循环内联消除中间缓冲，生成 LLVM / CUDA 机器码
```

### 阶段 3：`LowerToTensorIR` 将高层算子映射为 `call_te` / `R.call_tir`

利用 `PyExprMutator` 内置的 `self.builder_.call_te(topi_func, *args)`，每遇到一个在 `op_map` 中注册的高层算子，BlockBuilder 会自动：
1. 调用 TOPI 构造张量表达式（TE）计算图并降级为对应的 TensorIR `PrimFunc`；
2. 将该 `PrimFunc` 注册进当前 `IRModule`；
3. 返回一条面向该 `PrimFunc` 的 `R.call_tir(...)` 调用节点。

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

### 阶段 4：`relax.transform.FuseTIR()` 的底层合并机制

运行 `LowerToTensorIRPass` 后，`fused_matmul_add0` 虽然内部已经调用了 TensorIR 函数，但它本身仍是一个包含两次独立 `R.call_tir` 的 Relax 函数——这意味着运行时仍会先后启动两个独立 Kernel 并分配完整中间张量。

调用 `relax.transform.FuseTIR()` 会执行以下四步核心变换：

```python
MLPModelFinal = relax.transform.FuseTIR()(MLPModelTIR)
MLPModelFinal.show()
```

1. **定位融合组**：扫描 `IRModule` 中所有带 `Primitive=1` 属性的 Relax 函数（例如 `fused_matmul_add0`），检查其 `DataflowBlock` 内是否全部由 `R.call_tir` 构成。
2. **合并函数签名与中间缓冲**：提取该子函数的所有外部输入张量与最终输出张量作为新 `PrimFunc` 的 `T.Buffer` 参数；对于子函数内部产生、仅被后续 `R.call_tir` 消费的 `DataflowVar`（即 `matmul` 的输出 `lv0`），在合并后的 `PrimFunc` 函数体内分配一个局部缓冲 `T.alloc_buffer(...)`。
3. **符号化拼接（Buffer Substitution & Block Stitching）**：依次拷贝每个被调用 `PrimFunc` 的循环体与 `T.block`，将它们的形参缓冲映射到新函数的外部输入、输出或局部 `alloc_buffer` 上，并做变量名去重与符号形状对齐。
4. **替换调用点**：将 `IRModule` 中原来的 Relax 子函数 `fused_matmul_add0` 替换为刚生成的单一 TensorIR `PrimFunc`，同时把 `main` 中的 `fused_matmul_add0(x, w, b)` 改写为单个 `R.call_tir(fused_matmul_add0, (x, w, b), out_sinfo=...)`。

### 进阶对比：手工规则 vs. TVM 生产级 `AnnotateTIROpPattern` + `FuseOps` 引擎

正如本章讨论所指出的，真实编译器不可能为每种算子组合手写模式匹配器。TVM Relax 的通用自动融合流水线采用**基于循环模式分析 + 支配树（Dominator Tree）的图划分算法**：

1. **`AnnotateTIROpPattern`**：直接分析每个 TensorIR `PrimFunc` 的循环迭代空间（Spatial / Reduction）与索引仿射映射关系，自动为每个算子标注 `OpPatternKind` 等级：

| `OpPatternKind` 枚举值 | 数值优先级 | 典型算子 | 融合规则含义 |
| :--- | :--- | :--- | :--- |
| `kElemWise` | `0` | `add`, `relu`, `exp`, `multiply` | 一对一逐元素映射，可与任意上游可融合算子自由合并 |
| `kBroadcast` | `1` | 广播 `add`（偏置加） | 输出轴映射到输入轴子集或常量，可作为尾声融合进上游 |
| `kInjective` | `2` | `transpose`, `reshape`, `slice`, `concat` | 每个输出元素仅依赖输入中单点（或常数个点），可向后传播融合 |
| `kCommReduce` | `3` | `sum`, `max`, `softmax` 规约 | 含规约轴，可吸收上游 `kInjective`，但不可合并到另一个规约之后 |
| `kOutEWiseFusable` | `4` | `matmul`, `conv2d` | 复杂计算密集型主算子（主干），**禁止两个此类算子互融**，但可在其输出端吸收任意 `kElemWise` / `kBroadcast` 尾声 |
| `kOpaque` | `8` | `sort`, `nms`, 外部库黑盒 | 不可融合边界，强制切断融合组 |

2. **`FuseOps`（支配树划分）**：在 `DataflowBlock` 构建的有向无环图（DAG）上构造**后向支配树（Post-Dominator Tree）**。对于任意节点 $u$，只有当从 $u$ 到其所有后继消费者的最近公共后向支配点 $d = \mathrm{LCA}(u.\text{consumers})$ 路径上的所有算子都满足 `OpPatternKind` 融合约束（且不跨越 `kOutEWiseFusable` 双重主干或 `kOpaque` 边界）时，才将 $u$ 并入 $d$ 所在的融合组。该机制从根本上杜绝了多扇出子图中的重复计算！

{% details 深度推导：为什么 FuseTIR 生成的单一 PrimFunc 仍需配合 reverse_compute_inline 才能消除中间访存？ %}
调用 `relax.transform.FuseTIR()` 后，生成的 `fused_matmul_add0` `PrimFunc` 在结构上包含两个**顺序排列的 Block**（示意如下）：

```python
@T.prim_func
def fused_matmul_add0(
    x: T.Buffer((1, 784), "float32"),
    w: T.Buffer((784, 128), "float32"),
    b: T.Buffer((128,), "float32"),
    T_add: T.Buffer((1, 128), "float32"),
):
    T_matmul = T.alloc_buffer((1, 128), "float32")
    # Block 1: 完整计算 matmul 并写入中间缓冲 T_matmul
    for i0, i1, k in T.grid(1, 128, 784):
        with T.block("T_matmul"):
            vi0, vi1, vk = T.axis.remap("SSR", [i0, i1, k])
            with T.init():
                T_matmul[vi0, vi1] = T.float32(0)
            T_matmul[vi0, vi1] += x[vi0, vk] * w[vk, vi1]
    # Block 2: 从 T_matmul 读出并加上偏置 b
    for i0, i1 in T.grid(1, 128):
        with T.block("T_add"):
            vi0, vi1 = T.axis.remap("SS", [i0, i1])
            T_add[vi0, vi1] = T_matmul[vi0, vi1] + b[vi1]
```

**关键观察**：
1. 仅经过 `FuseTIR` 后，虽然已经把 2 次 Kernel 启动合二为一，但 `T_matmul = T.alloc_buffer((1, 128))` 仍然是一块显式中间缓冲——如果不做底层调度，GPU 上它仍可能落盘到全局/局部内存。
2. 正是因为 `FuseTIR` 把两个 Block 放进了**同一个 TensorIR `PrimFunc`**，后续的 TensorIR Schedule 或 MetaSchedule 才可以施加 **`sch.reverse_compute_inline(block_add)`**（或 `sch.reverse_compute_at(block_add, write_back_loop)`）：
   - 将 `T_add` 的 `+ b[vi1]` 直接内联到 `T_matmul` 的写回位置；
   - 中间缓冲 `T_matmul` 被彻底消除，累加器寄存器在完成 `k` 维规约后直接执行 `reg += b[vi1]` 并写入最终输出 `T_add[vi0, vi1]`！
   - 这就是图级 `FuseOps + FuseTIR` 与循环级 TensorIR Schedule 协同工作的核心机制。
{% enddetails %}

{% details 工程自测题：多扇出（Multi-Fanout）DAG 中的重复计算陷阱与支配树判定 %}
**问题**：假设一个 `DataflowBlock` 包含如下多扇出计算图：

```text
          x, w
           │
           ▼
    lv0 = matmul(x, w)
        ╱        ╲
       ▼          ▼
lv1 = add(lv0,b1) lv2 = add(lv0,b2)
       │          │
       ▼          ▼
     R.output(lv1, lv2)
```

1. 如果直接对上述模块运行本章手写的 `MatmulAddFusor`，最终生成的 `IRModule` 会发生什么？计算量（FLOPs）变化了多少？
2. 在生产级 `FuseOps` 中，应如何判定 `lv0` 是否能与 `lv1`、`lv2` 融合？

**解答与分析**：
1. **重复计算陷阱**：`MatmulAddFusor` 在访问 `lv1 = add(lv0, b1)` 时，通过 `lookup_binding(lv0)` 匹配成功，会生成 `fused_matmul_add0(x, w, b1)`；随后在访问 `lv2 = add(lv0, b2)` 时，再次通过 `lookup_binding(lv0)` 匹配成功，又会生成 `fused_matmul_add1(x, w, b2)`！虽然 `remove_all_unused` 会把原来的 `lv0` 删掉，但原本只需执行一次的 $O(MNK)$ 矩阵乘被**复制执行了两次**，总计算量翻倍（$2\times$ FLOPs），严重劣化性能！
2. **修复与生产级判定准则**：
   - **保守单扇出守卫**：在简单模式匹配器中，先统计 `DataflowBlock` 内每个 `Var` 的引用次数（use-count），仅当 `use_count[lv0] == 1` 时才允许将其吞并进消费者融合子函数。
   - **支配树多输出融合（Tuple Fusion）**：在 TVM `FuseOps` 中，如果 `lv1` 与 `lv2` 均为 `kBroadcast` 且汇合到同一后向支配节点（或允许形成多输出融合组），`FuseOps` 可将三者整体划入**同一个**子函数 `fused_matmul_add_add(x, w, b1, b2) -> (lv1, lv2)`，从而只计算一次 `matmul`，同时直接输出两个偏置加结果；若两条分支后续包含不兼容算子（如其中一个分支连向 `kOpaque`），支配树检查会判定无法共同融合，从而保守地跳过融合，避免重复计算。
{% enddetails %}

## 六、端到端编译构建、推理验证与 Pass 可组合性

完成 `FuseTIR` 之后，即可针对目标硬件（此处为 `llvm` CPU 后端，在 GPU 场景下可替换为 `cuda` 并结合前章的 MetaSchedule 调优）执行 `tvm.compile`，并通过 `relax.VirtualMachine` 加载运行，在 FashionMNIST 测试集上验证端到端推理结果：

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
target = tvm.target.Target("llvm", host="llvm")
ex = tvm.compile(MLPModelFinal, target)
vm = relax.VirtualMachine(ex, tvm.cpu())
data_nd = tvm.runtime.tensor(img.reshape(1, 784))

nd_res = vm["main"](data_nd)

pred_kind = np.argmax(nd_res.numpy(), axis=1)
print("MLPModule Prediction:", class_names[pred_kind[0]])
```

### Pass 流水线的可组合性（Composability）

本章所构建的 `FuseDenseAddPass`、`LowerToTensorIRPass` 与 TVM 内置的 `FuseTIR`、`FuseOps`、`MetaSchedule` 全部遵循统一的 `IRModule -> IRModule` 变换接口（`tvm.ir.transform.Pass`）。这种设计带来极强的工程扩展性：

- **自定义优先 + 内置兜底**：当硬件引入专用融合指令或模型出现新型算子结构（如 FlashAttention / RMSNorm+SwiGLU）时，可以先运行自定义融合 Pass 精确捕获特定子图（或 offload 至 cuBLAS/CUTLASS/FlashInfer 外部库），再将剩余子图交给通用的 `LegalizeOps -> AnnotateTIROpPattern -> FuseOps -> FuseTIR` 流水线自动处理。
- **跨层统一优化**：图优化（Relax）与循环优化（TensorIR）同处于一个 `IRModule` 容器中，无需在不同编译器框架间来回序列化 IR。

![MLC 端到端编译流程总览：前端模型导入、跨层 IRModule 变换、自动调度优化与目标代码生成](/assets/images/mlc_process.png)

{% details 实战推演：如何扩展 MatmulAddFusor 实现 Matmul + Add + ReLU 三算子融合？ %}
**思考**：在 `MLPModel` 中，第一层实际上是 `lv0 = matmul(x, w0_T)` → `lv1 = add(lv0, b0)` → `lv2 = nn.relu(lv1)`，而第二层只有 `lv3 = matmul(...)` → `lv4 = add(lv3, b1)`。如果希望把第一层直接融合为 `fused_matmul_add_relu`，同时保留第二层的 `fused_matmul_add`，在 `visit_call_` 中编写模式匹配时需要注意什么？

**推导与关键要点**：
1. **后序遍历顺序（Post-order）决定匹配优先级**：
   - 当 `visit_expr_post_order(call)` 遍历 `lv2 = relu(lv1)` 时，**子节点 `lv1 = add(lv0, b0)` 会先于父节点 `lv2` 被访问**！
   - 如果先在 `add` 节点就把 `matmul + add` 替换成了 `fused_matmul_add0(x, w, b)`，那么接下来访问 `relu(lv1)` 时，通过 `lookup_binding(call.args[0])` 查到的就不再是 `relax.add`，而是对 `GlobalVar("fused_matmul_add0")` 的调用！
2. **两种标准工程写法**：
   - **方案 A（两阶段顺序 Pass，推荐，高可组合性）**：
     - Pass 1 专门匹配 `relu(add(matmul(x, w), b))`（自顶向下从 `relu` 连续两步 `lookup_binding`），先融合三算子模式；
     - Pass 2 再运行 `MatmulAddFusor`，处理剩余未被融合的两算子 `add(matmul(x, w), b)`。
   - **方案 B（基于 `relax.dpl` 数据流模式语言 / `FuseOpsByPattern`）**：
     - 在 TVM Relax 中使用声明式模式匹配 API（`is_op("relax.nn.relu")(is_op("relax.add")(is_op("relax.matmul")(wildcard(), wildcard()), wildcard()))`），按模式从长到短（最长优先）注册列表，由 `relax.transform.FuseOpsByPattern(patterns)` 自动处理匹配优先级、多扇出校验与 `Primitive=1` 子函数构造，避免手写脆弱的遍历顺序耦合。
{% enddetails %}

## 七、本章核心要点总结

1. **计算图即 AST 数据结构**：Relax 通过 `IRModule → Function → SeqExpr → DataflowBlock → VarBinding → Call` 表达高层计算图，其中 `DataflowBlock` 的纯度与 `DataflowVar` 不逃逸约束是安全执行 DCE 与算子融合的数学基础。
2. **访问者模式与死代码消除**：继承 `relax.PyExprMutator` 结合 `visit_expr_post_order` 与 `lookup_binding` 可简洁实现局部子图重写，并必须配合 `relax.analysis.remove_all_unused` 清理被架空的中间绑定。
3. **子函数分组与两阶段融合**：用 `Primitive=1` Relax 子函数表达融合边界避免了算子组合爆炸；经 `LowerToTensorIR`（或 `LegalizeOps`）降级后，`relax.transform.FuseTIR` 将子函数内多个 TensorIR `PrimFunc` 拼接为单一 `PrimFunc`，最终交由 TensorIR 循环调度内联消除中间缓冲的 HBM 读写，实现从计算图到硬件执行器的完整 MLC 闭环。
