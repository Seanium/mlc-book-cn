在前面几章中，我们分别掌握了张量程序变换（TensorIR）与端到端图表示（Relax `IRModule`），但这些 IR 都是靠手写 TVMScript 构造的。真实生产环境中的神经网络往往包含数百乃至上千个算子，不可能靠人工逐行编写。本章聚焦机器学习编译（MLC）流程最前端的**开发与接入（Develop & Import）**阶段，系统拆解三大核心机制：**Tensor Expression（TE）编程式生成 TensorIR**、**Relax `BlockBuilder` 构造 SSA 数据流图**，以及**从 PyTorch FX 捕获计算图并走向 High-Level IR / TensorIR / cuBLAS & CUTLASS BYOC 混合派发**的完整工程闭环。

## 全局编译地图：从框架前端到混合后端派发

要把 PyTorch 等动态图框架中的模型高效映射到 CPU/GPU 硬件，现代 ML 编译器不会走“一刀切”的单一下沉路径，而是采用**分层 IR + 混合派发（Hybrid Dispatch）**架构：

```text
PyTorch nn.Module (Python / Eager)
   │
   ▼  [1] 图捕获 (Graph Capture): fx.symbolic_trace (Proxy 对象符号执行)
fx.GraphModule (拓扑有序 DAG: placeholder / get_attr / call_function / call_module / output)
   │
   ▼  [2] 前端翻译 (Frontend Importer): from_fx + Relax BlockBuilder
Relax IRModule (SSA 形式 + DataflowBlock + StructInfo 静态/符号形状推导)
   │
   ├── 路径 A：直接下沉 TE/TOPI ────► bb.emit_te(te_matmul / topi.nn.dense)
   │                                  └─► 生成 TensorIR PrimFunc + R.call_dps_packed
   │
   └── 路径 B：保留高层语义算子 ────► bb.emit(relax.op.linear / relax.op.nn.relu)
                                      │
          ┌───────────────────────────┴───────────────────────────┐
          ▼                                                       ▼
  [3a] BYOC 模式匹配与外部库卸载                          [3b] LegalizeOps 兜底编译
  FuseOpsByPattern (如 linear + relu)                     将剩余高层算子下沉为 TensorIR
  MergeCompositeFunctions + RunCodegen                    (TOPI / TE 生成 PrimFunc)
          │                                                       │
          ▼                                                       ▼
  cuBLAS / cuBLASLt / CUTLASS 外部核函数                   MetaSchedule 自动调优 +
  (Tensor Core / Epilogue Fusion)                         通用算子融合 (FuseOps + FuseTIR)
          │                                                       │
          └───────────────────────────┬───────────────────────────┘
                                      ▼
                    [4] 统一运行时执行: Relax VM (call_dps_packed / call_packed)
```

<div class="callout" markdown="1">
<strong>核心工程直觉：为什么需要高层算子作为中间跳板？</strong>
如果在前端导入阶段直接把所有 PyTorch 算子打散为 TensorIR 循环（路径 A），计算图就丢失了“这是一个线性层接 ReLU”的高层代数语义，编译器后续极难再从三层嵌套 `for` 循环中反向识别出它能调用 `cuBLASLt` 或 `CUTLASS` 的 `GEMM + Bias + ReLU` 融合核函数。因此，工业级编译流通常先借由路径 B 保留高层 Relax 算子语义，先做**图级模式匹配卸载（BYOC）**，再对剩余的非常规/自定义算子执行 `LegalizeOps` 下沉为 TensorIR 进行编译优化。
</div>

---

## 一、Tensor Expression（TE）：以数学声明编程式生成 TensorIR

在构造大规模模型之前，我们首先需要一种**与输入形状解耦**的方法，用简洁的数学索引表达式自动生成 TensorIR 元张量函数（`PrimFunc`）。这就是 TVM 的张量表达式（Tensor Expression，简称 TE）DSL。

### 1.1 从声明式索引方程到 TensorIR 循环体

TE 的核心抽象只有三个原语：`te.placeholder`、`te.reduce_axis` 和 `te.compute`。每个中间与输入对象均表示为携带 `.shape` 与 `.dtype` 元数据的 `te.Tensor`：

- **输入占位符**：`A = te.placeholder((128, 128), name="A", dtype="float32")`，定义计算图的叶子节点（外部输入缓冲）。
- **规约轴声明**：`k = te.reduce_axis((0, A.shape[1]), name="k")`，显式指明求和维度的迭代区间 $[0, K)$。
- **计算公式绑定**：`te.compute(output_shape, fcompute, name=...)` 将输出坐标索引映射为标量表达式。

对于矩阵乘法 $C_{i,j} = \sum_{k=0}^{K-1} A_{i,k} \cdot B_{k,j}$，TE 声明写法与维度完全参数化，不写死任何具体尺寸：

```python
from tvm import te

def te_matmul(A: te.Tensor, B: te.Tensor) -> te.Tensor:
    assert A.shape[1] == B.shape[0]
    n = A.shape[0]
    m = B.shape[1]
    k = te.reduce_axis((0, A.shape[1]), name="k")
    return te.compute((n, m), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name="matmul")

def te_relu(A: te.Tensor) -> te.Tensor:
    return te.compute(A.shape, lambda *i: te.max(A(*i), 0), name="relu")
```

注意 `te_relu` 中 `lambda *i: te.max(A(*i), 0)` 的变参解包技巧：无论输入张量是 1D `(10,)` 还是 2D `(10, 20)` 乃至 4D `(N, C, H, W)`，`*i` 都会自动展开为对应秩（rank）的空间循环变量。

调用 `te.create_prim_func([A, B, C])` 时，TVM 编译器在底层自动完成了如下 **4 步 lowering**：

| 步骤 | TE 声明要素 | 生成的 TensorIR 结构 |
| --- | --- | --- |
| 1. 缓冲区绑定 | `[A, B, C]` 参数列表 | 生成 `T.match_buffer` 将函数参数绑定到 `Buffer` |
| 2. 循环嵌套展开 | `output_shape` 与 `reduce_axis` | `i, j` 转为空间轴 `T.axis.spatial`；`k` 转为规约轴 `T.axis.reduce` |
| 3. 读写区域推导 | 表达式体 `A[i, k] * B[k, j]` | 自动推导 `T.reads(A[v_i, v_k], B[v_k, v_j])` 与 `T.writes(matmul[v_i, v_j])` |
| 4. 规约初始化拆分 | `te.sum(..., axis=k)` | 自动插入 `with T.init(): matmul[v_i, v_j] = T.float32(0)` |

### 1.2 算子组合与中间缓冲区（Buffer）的生命周期控制

TE 天然支持函数式组合，例如将 `matmul` 与 `relu` 串联构造融合算子：

```python
C = te_matmul(A, B)
D = te_relu(C)
```

此时调用 `te.create_prim_func` 传入的参数列表决定了中间张量 `C` 的内存归属与后续融合潜力——这是 TensorIR 性能优化的关键分水岭：

| 调用方式 | 生成的 PrimFunc 签名 | 中间张量 `C` 的内存位置 | 对后续算子融合的影响 |
| --- | --- | --- | --- |
| `te.create_prim_func([A, B, D])`（**推荐**） | `main(A, B, relu)`（3 参） | 函数内部 `T.alloc_buffer((128, 128))` | 编译器拥有 `C` 的完全所有权：可通过 `compute_at` / `reverse_compute_inline` 将 ReLU 融进 Matmul 寄存器写回阶段，彻底消除全局内存读写 |
| `te.create_prim_func([A, B, C, D])` | `main(A, B, matmul, relu)`（4 参） | 由外部调用方显式分配并传入 | `C` 成为可观测的外部副作用输出，编译器**不得消除**对 `C` 的全局写回，严重限制片上（SRAM/寄存器）融合优化 |

{% details 深度推导：为什么隐藏中间张量 C 能将 Matmul + ReLU 的访存量直接削减？ %}
设 $A, B, C, D \in \mathbb{R}^{N \times N}$（FP32，每元素 4 字节）：

1. **未融合 / 暴露中间缓冲 `[A, B, C, D]`**：
   - `matmul` 阶段必须把 $N^2$ 个元素的 $C$ 写回全局内存（$4N^2$ 字节写）。
   - `relu` 阶段必须再把 $C$ 从全局内存读回（$4N^2$ 字节读），计算 $\max(C_{i,j}, 0)$ 后写出 $D$（$4N^2$ 字节写）。
   - 仅就中间结果而言，多产生了 $8N^2$ 字节的冗余 DRAM 流量和一次额外的 kernel 启动开销。
2. **内部临时缓冲 `[A, B, D]` + Schedule 融合**：
   - `C` 在 PrimFunc 内为 `T.alloc_buffer`，无外部引用。
   - 在 TensorIR Schedule 中对 `relu` 执行 `reverse_compute_inline`，将 $\max(\cdot, 0)$ 直接折叠到 `matmul` 累加器写回 $D$ 的前一条指令上（即 Epilogue Fusion）。
   - 原本的 `T.alloc_buffer` 空间降为 0 字节，冗余 DRAM 流量降至 **0**！
{% enddetails %}

---

## 二、Relax `BlockBuilder`：增量式构造跨层 `IRModule`

单个 `PrimFunc` 只能表示局部的元张量计算，端到端模型需要一张计算图把多个元张量函数按数据依赖串联起来。Relax 提供的 `BlockBuilder` 就是连接 Python 前端逻辑与底层 `IRModule` 的编程式编译器构造器。

```python
A = relax.Var("A", relax.TensorStructInfo((128, 128), "float32"))
B = relax.Var("B", relax.TensorStructInfo((128, 128), "float32"))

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

下面这张架构对照图清晰展示了 `BlockBuilder` 的 Python 上下文作用域与最终生成的 TVMScript `IRModule` 之间的一一对应关系：

![BlockBuilder 代码与生成的 IRModule 对照图](/assets/images/integration_block_builder.png)

### 2.1 四大核心 API 的底层 IR 语义剖析

1. **作用域映射：`bb.function()` 与 `bb.dataflow()`**
   - `with bb.function("main"):` 在 `IRModule` 中开启一个 Relax 函数体。
   - `with bb.dataflow():` 开启一个**无副作用（pure）的数据流块（`DataflowBlock`）**。块内所有通过 `emit` / `emit_te` 产生的绑定都是静态单赋值（SSA）形式，便于编译器安全地执行死代码消除（DCE）、公共子表达式消除（CSE）以及算子融合，而无需担心外部内存别名或副作用干扰。

2. **变量分级：`DataflowVar` vs 普通 `relax.Var`**
   - 在 `bb.dataflow()` 内部，`C = bb.emit_te(...)` 返回的对象类型是 `relax.DataflowVar`（它是 `relax.Var` 的子类，因此 `isinstance(C, relax.Var)` 为 `True`）。
   - **关键约束**：`DataflowVar` 只能在其所属的 `DataflowBlock` 内部被消费，禁止逃逸到块外；只有经由 `R = bb.emit_output(D)` 显式导出的变量才会变成普通的 `relax.Var`，从而能在 `DataflowBlock` 之外被返回或传入控制流语句。

3. **`bb.emit_te` 与目标传递风格（Destination-Passing Style, DPS）**
   一行简洁的 `C = bb.emit_te(te_matmul, A, B)` 会在底层自动触发完整的跨层桥接流程：
   - **Step 1**：根据 Relax `Var`（`A, B`）上挂载的 `TensorStructInfo`（形状 `(128, 128)`、数据类型 `float32`），自动构造对应的 `te.placeholder`。
   - **Step 2**：执行 Python 函数 `te_matmul`，得到输出 `te.Tensor` 及其推导出的输出形状 `out_sinfo`。
   - **Step 3**：调用 `te.create_prim_func` 生成对应的 TensorIR `PrimFunc`，并自动注册到当前 `IRModule` 中（同时完成同名去重与结构哈希去重）。
   - **Step 4**：在当前 `DataflowBlock` 中发射一条 `R.call_dps_packed` 指令：

```python
lv = R.call_dps_packed(te_matmul, (A, B), out_sinfo=R.Tensor((128, 128), dtype="float32"))
```

   - **为什么需要 `call_dps_packed`？** 因为 Relax 计算图遵循**纯函数式值语义**（不原地修改输入，直接返回新张量 `lv`），而底层 TensorIR `PrimFunc` 遵循**命令式缓冲区修改语义**（接收预先分配好的输出缓冲 `out_buf` 并向内写入）。`call_dps_packed` 正是这两层抽象之间的内存契约：编译器的内存规划 Pass（`StaticPlanBlockMemory`）在后续阶段会依据 `out_sinfo` 静态或动态分配 `lv` 的存储，并将 `lv` 的指针作为最后一个输出参数传给底层 `PrimFunc`。

4. **延迟参数绑定：`bb.emit_func_output(R, params=...)`**
   `BlockBuilder` 支持两种参数指定时机：
   - **前置绑定**：`with bb.function("main", params=[A, B]): ... bb.emit_func_output(R)`，适合编写已知签名的模型。
   - **后置绑定**：`with bb.function("main"): ... bb.emit_func_output(R, params=[A, B])`，在编写通用框架导入器（如遍历 PyTorch FX 图动态发现 `placeholder` 节点）时极其关键，因为遍历图之前往往并不知道模型究竟有多少个输入参数。

---

## 三、PyTorch FX 计算图捕获与 `from_fx` 翻译器原理

PyTorch 默认以急切执行（Eager Mode）运行：Python 解释器逐行调度算子，执行完即丢弃调用历史。为了让编译器看到完整的全局计算图，我们借助 **TorchFX（`torch.fx`）** 完成符号追踪（Symbolic Tracing）。

### 3.1 `fx.symbolic_trace` 的工作机制与六类标准节点

当你执行 `fx_module = fx.symbolic_trace(model)` 时，TorchFX 会把输入张量替换为轻量级的 **`fx.Proxy` 代理对象**并运行一遍 `model.forward`。每次 `Proxy` 遇到算子调用（如 `torch.matmul`、`torch.relu` 或子模块 `self.linear0`），它不会真的执行数值计算，而是向内部的 `fx.Graph` 双向链表追加一个拓扑有序的 `fx.Node`，并返回一个新的 `Proxy`。

对于 `MyModel`（`matmul` + `relu`），`fx_module.graph.print_tabular()` 输出的图节点拓扑如下：

| `opcode`（节点类型） | `name`（SSA 变量名） | `target`（目标引用） | `args`（依赖输入） | 在 Relax 中的翻译动作 |
| --- | --- | --- | --- | --- |
| `placeholder` | `x` | `x` | `()` | 创建函数输入 `relax.Var`，记入 `fn_inputs` |
| `get_attr` | `weight` | `weight` | `()` | 通过 `fetch_attr` 读取参数并转为 `relax.const` |
| `call_function` | `matmul` | `<built-in function matmul>` | `(x, weight)` | 查 `call_function_map` 发射 `emit_te` / `emit` |
| `call_function` | `relu` | `<built-in function relu>` | `(matmul,)` | 查 `call_function_map` 发射 `emit_te` / `emit` |
| `output` | `output` | `output` | `(relu,)` | 调用 `bb.emit_output` 导出数据流块输出 |

> **补充**：完整 PyTorch 模型还会出现 `call_module`（调用 `nn.Linear`、`nn.ReLU` 等子模块，通过 `named_modules[node.target]` 获取实例后按 `type(named_module)` 查表）以及 `call_method`（调用张量方法如 `x.view(...)`、`x.transpose(...)`）。

### 3.2 通用翻译器 `from_fx` 的 SSA 映射模式

整个前端导入器的本质是**一次线性的拓扑序抽象解释（Abstract Interpretation）**：维护一个字典 `node_map: Dict[fx.Node, relax.Expr]`，保证遍历到任意节点时，其所有前驱 `node.args` 都已完成翻译并存在于 `node_map` 中：

```python
def map_param(param: nn.Parameter):
    t = param.detach() if hasattr(param, "detach") else param
    arr = t.cpu().numpy().astype("float32")
    return relax.const(arr, "float32")

def fetch_attr(fx_mod, target: str):
    """按点分路径递归获取嵌套子模块属性（如 'encoder.layer0.weight'）"""
    target_atoms = target.split('.')
    attr_itr = fx_mod
    for i, atom in enumerate(target_atoms):
        if not hasattr(attr_itr, atom):
            raise RuntimeError(f"Node referenced nonexistant target {'.'.join(target_atoms[:i])}")
        attr_itr = getattr(attr_itr, atom)
    return attr_itr
```

在 `from_fx` 主循环中，每个 `node.op` 分发到对应的翻译规则，最终把整个 `fx.GraphModule` 无缝转成 `IRModule`。

<div class="callout" markdown="1">
<strong>工程排坑指南：审视教学版 <code>from_fx</code> 中的 3 个生产级边界条件</strong>
<ol>
<li><strong><code>DataflowVar</code> 逃逸细节</strong>：课程原型代码中最后一行写了 <code>bb.emit_func_output(output, fn_inputs)</code>，而非 <code>bb.emit_func_output(fn_output, fn_inputs)</code>。虽然某些 Relax 构建器路径会自动归一化，但从严格 SSA 规范出发，<code>output</code> 是块内 <code>DataflowVar</code>，<code>fn_output = bb.emit_output(output)</code> 才是跨出 <code>bb.dataflow()</code> 作用域的合法 <code>relax.Var</code>。工程代码中务必传 <code>fn_output</code>，否则在 <code>relax.analysis.well_formed(mod)</code> 静态校验中可能触发非法引用报错。</li>
<li><strong>无偏置线性层（<code>bias=None</code>）</strong>：<code>map_nn_linear</code> 中若遇到 <code>nn.Linear(..., bias=False)</code>，<code>b</code> 未定义而直接调用 <code>topi.add(y, b)</code> 会抛出 <code>UnboundLocalError</code>；生产实现需在 <code>if nn_mod.bias is not None:</code> 分支内条件发射加法。</li>
<li><strong>动态控制流局限</strong>：<code>fx.symbolic_trace</code> 无法追踪依赖张量运行期数值的 Python <code>if/for</code> 分支（因为 <code>Proxy</code> 不能求布尔值）。在现代 PyTorch 2.x 生态中，工业界通过 <code>torch.export.export()</code>（基于 TorchDynamo 字节码捕获 + AOTAutograd）替代裸 <code>fx.symbolic_trace</code>，再输入 TVM 的 <code>from_exported_program</code> 导入器。</li>
</ol>
</div>

---

## 四、FashionMNIST MLP 端到端实战：TOPI 算子库复用与 VM 执行

把上述理论落到熟悉的 FashionMNIST 多层感知机（MLP）案例上，我们首先回顾该模型的拓扑结构：`Linear(784 -> 128) -> ReLU -> Linear(128 -> 10)`：

![FashionMNIST MLP 模型结构图](/assets/images/e2e_fashionmnist_mlp_model.png)

### 4.1 从手写 TE 到复用 TVM `topi` 算子库

真实模型包含卷积、归一化、转置矩阵乘等上百种算子，不可能每次手写 `te.compute`。TVM 提供了标准张量算子库 **`tvm.topi`**（Tensor Operator Inventory）：

- `topi.nn.dense(x, w)`：精确匹配 `torch.nn.Linear` 的权重布局 $W \in \mathbb{R}^{O \times I}$，计算 $Y = X W^\top$，无需先显式转置权重。
- `topi.add(y, b)`：支持 NumPy 风格的自动广播，将形状为 `(128,)` 的偏置 `b` 广播加到 `(1, 128)` 的激活张量 `y` 上。

在 `call_module_map` 中注册 `torch.nn.Linear` 和 `torch.nn.ReLU` 后，只需 4 行代码即可完成整个模型的编译与推理验证：

```python
target = tvm.target.Target("llvm", host="llvm")
ex = tvm.compile(MLPModule, target)
vm = relax.VirtualMachine(ex, tvm.cpu())
data_nd = tvm.runtime.tensor(img.reshape(1, 784))
nd_res = vm["main"](data_nd)
```

此时，PyTorch 模型输出的分类结果与编译后 Relax VM 的推理结果在数值上完全一致，标志着模型正式跨过了“框架 $\rightarrow$ 编译器”的边界。

---

## 五、深度扩展：从高层 Relax 算子到 cuBLAS / CUTLASS BYOC 混合派发

课程最后引入了一个极具战略意义的转折：**不要急着在前端导入阶段就把算子全部 `emit_te` 成 TensorIR，而是优先翻译为高层 Relax 内置算子（High-Level Operators）**！

```python
def map_nn_relu_op(bb, node_map, node, nn_mod):
    A = node_map[node.args[0]]
    return bb.emit(relax.op.nn.relu(A))

def map_nn_linear_op(bb, node_map, node, nn_mod):
    x = node_map[node.args[0]]
    w = map_param(nn_mod.weight)
    b = map_param(nn_mod.bias)
    return bb.emit(relax.op.linear(x, w, b))
```

对比两次导入产生的 `IRModule`：
- **`emit_te` 版本（低层）**：`IRModule` 中立刻塞满了 `dense`、`add`、`relu` 等多个 `PrimFunc`，`main` 函数里全是 `R.call_dps_packed(cls.dense, ...)`。此时 `dense` 与 `add` 已被提前物理拆开。
- **`bb.emit(relax.op.*)` 版本（高层）**：`main` 函数中保留了高度凝练的代数语义 `R.linear(x, w, b)` 与 `R.nn.relu(lv)`，尚未绑定任何特定硬件实现！

### 5.1 为什么现代 GPU 编译必须走“高层 IR $\rightarrow$ BYOC + TensorIR 混合派发”？

在 NVIDIA GPU（如 Ampere / Hopper / Blackwell）上，不同算子对硬件特性的诉求截然不同：

- **计算密集型核心算子（GEMM / Linear / Attention / Conv2D）**：高度依赖 Tensor Core（WMMA / WGMMA / tcgen05）、异步共享内存拷贝（`cp.async` / TMA）、软件流水线（Software Pipelining）与 Epilogue 融合。厂商高度调优库 **cuBLAS / cuBLASLt** 和模板库 **CUTLASS** 往往能瞬间达到硬件峰值算力的 85%–95%。
- **访存密集型 / 长尾 / 自定义算子（RMSNorm、RoPE、SwiGLU、自定义量化反量化）**：难以被现成库全部覆盖，但通过 **TensorIR 算子融合 + 自动调优（MetaSchedule / DLight）** 将多个逐元素/规约操作融合成单个 GPU Kernel，可以彻底打通内存带宽瓶颈。

**BYOC（Bring Your Own Codegen）**机制让 Relax 能够在同一张 `IRModule` 内无缝混合这两种世界！

### 5.2 PyTorch FX $\rightarrow$ Relax High-Level IR $\rightarrow$ cuBLAS / CUTLASS BYOC 完整 Pass 流水线

下面展示在 TVM Relax 中，如何把 `MLPModuleHighLevel` 经由 **模式匹配 $\rightarrow$ 算子分区 $\rightarrow$ 外部库代码生成 $\rightarrow$ 剩余算子 Legalize 下沉** 转换为混合执行模块：

```python
from tvm.relax.backend import contrib  # cuBLAS / CUTLASS 等 BYOC 后端模式注册

# 假设 mod 是通过 bb.emit(relax.op.*) 导出的高层 Relax IRModule
# 第一阶段：根据目标外部库（如 CUTLASS 或 cuBLAS）支持的融合模板，进行子图模式匹配
# 例如 CUTLASS 支持将 matmul + bias_add + relu 融合成单个 GEMM Epilogue Kernel
mod = relax.transform.FuseOpsByPattern(
    patterns=[
        # 优先匹配带 ReLU 激活的线性层融合模板 -> 卸载至 CUTLASS
        ("cutlass.dense_bias_relu", pattern_dense_bias_relu),
        # 其余无激活的线性层（如输出层 linear1）-> 卸载至 cuBLAS
        ("cublas.matmul_bias", pattern_matmul_bias),
    ],
    bind_constants=False,
    annotate_codegen=True,
)(mod)

# 第二阶段：将带 Codegen 标注的复合函数提升为独立外部函数（@R.function(..., attrs={"Codegen": "cutlass"})）
mod = relax.transform.MergeCompositeFunctions()(mod)

# 第三阶段：调用对应外部后端代码生成器（生成 C++/CUDA 源码并链接 cuBLAS/CUTLASS 运行时）
mod = relax.transform.RunCodegen()(mod)

# 第四阶段：对于未被 BYOC 匹配的剩余算子（如自定义激活、LayerNorm 等），
# 统一通过 LegalizeOps 下沉为 TensorIR PrimFunc，并执行通用算子融合与调度优化！
mod = relax.transform.LegalizeOps()(mod)
mod = relax.transform.AnnotateTIROpPattern()(mod)
mod = relax.transform.FuseOps()(mod)
mod = relax.transform.FuseTIR()(mod)
```

以我们的 FashionMNIST MLP 为例，经过上述 4 阶段混合编译流水线后，原始的 `linear0 -> relu -> linear1` 会被智能拆解为最高效的混合执行计划：

```text
输入 x (1, 784)
  │
  ├──► [BYOC: CUTLASS 融合核函数] fused_relax_linear_relu_cutlass(x, w0, b0)
  │       └─► 单次 Tensor Core GEMM + 寄存器内 Bias 加法 + ReLU 截断，零中间显存读写
  │
  ├──► [BYOC: cuBLAS 库调用] fused_relax_linear_cublas(lv0, w1, b1)
  │       └─► 调用 cublasLtMatmul 加速输出层投影
  │
  └──► (若后续还有未支持算子，如 CustomPostProcess)
       [TensorIR PrimFunc] call_dps_packed(custom_postprocess, ...)
          └─► 经 LegalizeOps + MetaSchedule 编译为定制化 CUDA Kernel
```

### 5.3 三种前端下沉策略的工程权衡矩阵

| 维度 | 路径 1：高层 Relax 内置算子 (`bb.emit`) | 路径 2：直接下沉 TE / TOPI (`bb.emit_te`) | 路径 3：直接外部库调用 (`call_dps_packed` / BYOC) |
| --- | --- | --- | --- |
| **抽象层级** | 高（代数算子语义完整） | 中低（已固化为循环级 TensorIR） | 外部黑盒（C++ / CUDA / PTX 库函数） |
| **图级模式匹配 / BYOC 卸载** | **完全支持**（可灵活切换 cuBLAS / CUTLASS / TensorRT / TensorIR） | 极难（需从循环反向恢复语义） | 已硬编码绑定特定外部库 |
| **算子融合能力** | 支持先 BYOC 融合，剩余走 `FuseOps + FuseTIR` | 支持 `FuseTIR` 跨 PrimFunc 融合 | 仅限库内部预定义的 Epilogue 融合模板 |
| **硬件适配成本** | 最低（跨平台可移植，后端按 Target 自动切换） | 中（需配合 Schedule / MetaSchedule 调优） | 依赖厂商库（仅限特定架构如 NVIDIA GPU / x86 oneDNN） |
| **适用场景** | **标准模型默认首选**（Linear / Conv / Attention / Norm） | 框架无对应内置算子、前沿自定义算子 | 极致手写 Kernel（如 FlashAttention-3 / 定制量化 GEMM） |

---

## 六、放眼完整 MLC 闭环

将模型从 PyTorch 导入 `IRModule` 只是 MLC 旅程的第一步。一旦模型以统一 `IRModule` 的形态进入编译器，前端框架的差异就被彻底抹平，接下来就可以在统一表示上串联图级优化（BYOC 卸载、算子融合、内存复用）与张量程序级优化（循环变换、自动搜索、GPU 硬件映射），最终生成轻量、高性能的部署产物：

![MLC 编译流程总览](/assets/images/mlc_process.png)

---

## 七、深度自测与工程演练

{% details 自测思考题 1：追踪 from_fx 的执行细节并修复两个真实 Bug %}
**题目**：回到本章的 `from_fx` 与 `map_nn_linear` 实现，如果我们要导入下面这个 PyTorch 模块：
```python
class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(64, 32, bias=False)
    def forward(self, x):
        return self.fc(x).relu()
```
直接运行本章的 `from_fx` 会遇到哪 **3 个问题**？请给出完整的修复方案。

**完整解析**：
1. **`bias=False` 导致 `UnboundLocalError`**：在 `map_nn_linear` 中，当 `nn_mod.bias is None` 时变量 `b` 未被赋值，但最后一行无条件执行 `bb.emit_te(topi.add, y, b)`。修复方式为仅在 `nn_mod.bias is not None` 时发射 `topi.add`：

```python
def map_nn_linear(bb, node_map, node, nn_mod):
    x = node_map[node.args[0]]
    w = map_param(nn_mod.weight)
    y = bb.emit_te(topi.nn.dense, x, w)
    if nn_mod.bias is not None:
        b = map_param(nn_mod.bias)
        y = bb.emit_te(topi.add, y, b)
    return y
```

2. **未处理 `node.op == "call_method"`**：`self.fc(x).relu()` 是张量方法调用，TorchFX 会生成 `opcode="call_method", target="relu"` 的节点（而非 `call_function` 或 `call_module`）。原 `from_fx` 循环会静默跳过该节点，导致后续 `output` 节点在 `node_map` 中查不到键而抛出 `KeyError`。修复方式为在 `from_fx` 中新增 `call_method_map` 分支并注册 `"relu": map_relu`：

```python
elif node.op == "call_method":
    node_map[node] = call_method_map[node.target](bb, node_map, node)
```
3. **`DataflowVar` 逃逸隐患**：在 `from_fx` 结尾应将 `bb.emit_func_output(output, fn_inputs)` 修正为 `bb.emit_func_output(fn_output, fn_inputs)`，确保函数返回的是经由 `bb.emit_output` 导出的普通 `relax.Var`，严格满足 Relax SSA `well_formed` 校验。
{% enddetails %}

{% details 自测思考题 2：在混合编译架构下，如何设计 Transformer MLP（Linear + SiLU + Elementwise Mul + Linear）的派发策略？ %}
**题目**：大语言模型（如 LLaMA）的 SwiGLU FFN 块包含计算：
$$Y = \left(\text{SiLU}(X W_{\text{gate}}^\top) \odot (X W_{\text{up}}^\top)\right) W_{\text{down}}^\top$$
假设目标硬件为 NVIDIA GPU，若通过 PyTorch FX 导入为 Relax `IRModule`，应如何组合高层算子、BYOC 与 TensorIR 实现接近硬件极限的性能？

**完整解析**：
1. **前端导入（保留高层语义）**：
   - 将三个 `nn.Linear` 映射为 `bb.emit(relax.op.linear(...))`（或合并权重做 `gate_up` 联合投影）。
   - 将 `F.silu` 与逐元素乘 `*` 映射为 `relax.op.nn.silu` 与 `relax.op.multiply`。
2. **图级权重合并与 BYOC 卸载**：
   - `W_gate` 与 `W_up` 共享同一输入 $X$，图优化 Pass 可先在静态图上将二者沿输出维拼接为单个大矩阵 $W_{\text{gate\_up}}$，把两次小 GEMM 合并为一次大 GEMM，提升 GPU SM 利用率与 Tensor Core 算术强度。
   - 通过 `FuseOpsByPattern` + `RunCodegen` 将合并后的 `gate_up` 投影与最终 `down` 投影卸载至 **cuBLAS / CUTLASS**（充分利用 Tensor Core 与 FP16/BF16/FP8 硬件加速）。
3. **中间访存密集型算子走 TensorIR 融合**：
   - 对切分后的 `SiLU(gate) * up`，执行 `LegalizeOps` 下沉为 TensorIR，再经 `FuseOps` + `FuseTIR` 融合成单个逐元素 GPU Kernel：一次读入 `gate` 和 `up`，在寄存器内完成 $\frac{g}{1 + e^{-g}} \cdot u$ 并写出，彻底消除 `SiLU` 中间结果的显存往返流量。
{% enddetails %}

{% details 自测思考题 3：为什么 `bb.emit_te` 要求传入的 Relax 变量必须携带完整的 `TensorStructInfo`？ %}
**题目**：如果我们在 `BlockBuilder` 中创建的输入变量写成 `A = relax.Var("A", relax.ObjectStructInfo())`（缺失形状和 dtype 信息），再调用 `bb.emit_te(te_matmul, A, B)` 会发生什么？为什么？

**完整解析**：
调用会在构建阶段直接报错。原因在于 `bb.emit_te` 的核心职责是将**计算图级变量桥接到 TensorIR 循环级函数**：
1. 构造 `te.placeholder(shape, dtype)` 必须知道输入张量的维度数目（rank）、各维形状表达式（静态整数或符号变量 `tir.Var`，如 `(batch_size, 128)`）以及元素数据类型 `dtype`。
2. 只有在获知 `TensorStructInfo` 后，`te_matmul` 才能通过 `A.shape[1] == B.shape[0]` 校验矩阵乘法契约，并推导出输出张量的 `out_sinfo = R.Tensor((n, m), dtype)`，进而为 `R.call_dps_packed` 填写准确的输出内存描述。
3. 值得一提的是，Relax 的 `TensorStructInfo` 支持**符号动态形状（Symbolic Shape）**（例如 `(tir.Var("n", "int64"), 128)`），因此即便 Batch Size 或序列长度在编译期未知，`bb.emit_te` 依然能够借助符号维度生成支持动态形状的 TensorIR `PrimFunc`！
{% enddetails %}

## 本章核心要点回顾

- **TE 编程式建核**：通过 `te.placeholder` / `te.reduce_axis` / `te.compute` + `te.create_prim_func` 自动生成与形状解耦的 TensorIR；尽量隐藏中间张量以保留内部算子融合空间。
- **BlockBuilder 构建 SSA 数据流图**：借助 `bb.function`、`bb.dataflow`、`bb.emit_te`（底层封装 `R.call_dps_packed`）、`bb.emit_output`（跨越 `DataflowVar` 边界）与 `bb.emit_func_output` 以编程方式组装 `IRModule`。
- **PyTorch FX 拓扑翻译**：利用 `fx.symbolic_trace` 捕获无控制流计算图，以 `node_map` 字典按拓扑序将 `placeholder` / `get_attr` / `call_function` / `call_module` 映射为 Relax 节点，并可复用 `tvm.topi` 算子库。
- **高层语义 + 混合派发**：优先翻译为高层 Relax 内置算子（`bb.emit(relax.op.*)`），让编译器先完成 BYOC（cuBLAS / CUTLASS）模式匹配卸载，再借由 `LegalizeOps` + TensorIR 融合/调优兜底处理长尾与自定义算子，达成最佳端到端性能。
