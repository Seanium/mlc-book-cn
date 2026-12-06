本精学指南围绕 **MLC 作业 1：端到端模型执行（End-to-End Model Execution）** 展开，串联了前四讲的核心编译抽象：从 PyTorch 模型数值基准出发，依次深入 **计算图层级 `relax.BlockBuilder` 与 `emit_te` / TOPI 算子导入**、**基于 DLPack 与目标传递风格（DPS）的厂商库外部调用**，以及 **多函数 `IRModule` 中针对 `conv2d` 的 TensorIR 调度变换与索引代数逆向推导**。每个编程任务均配有折叠式的完整参考解答与逐步 `IRModule` 排错清单。

## 端到端作业全景架构

作业 1 的四个小节构成一条完整的机器学习编译（MLC）闭环流水线：

```text
[Section 1: PyTorch 基准]
  nn.Sequential (Conv2d -> ReLU -> MaxPool2d -> Flatten -> Linear -> ReLU -> Linear -> Softmax)
  FashionMNIST Test Set (batch_size=4, 1x28x28), 预训练权重准确率 ~83.3%-84%
           │
           ▼  (Section 2: 模型导入)
[Section 2: Relax + TensorIR IRModule]
  relax.BlockBuilder + bb.emit_te(topi.*)
  自动把 TE 描述降级为 @T.prim_func，并在 @R.function main 的 DataflowBlock 中插入 R.call_tir
           │
           ▼  (Section 3: 混合厂商库)
[Section 3: Relax + External PackedFunc (DLPack)]
  @tvm.register_global_func("env.conv2d") + bb.emit(relax.call_tir("env.conv2d", ...))
  通过零拷贝 DLPack 视图与目标传递风格（DPS）无缝混合 PyTorch/NumPy 算子与 TensorIR
           │
           ▼  (Section 4: 端到端程序变换)
[Section 4: Multi-Function Schedule on conv2d]
  tvm.s_tir.Schedule(mod) -> compute_inline(pad_temp) -> split/reorder -> decompose_reduction -> fuse + parallel/unroll/vectorize
  最终经 tvm.compile(sch.mod, "llvm") + relax.VirtualMachine 执行，并通过 rtol=1e-4 全量等价性校验
```

---

## 第一节精解：模型拓扑、张量形状与数值基准

### 1.1 逐层张量形状与计算量推导

在编写任何 `emit_te` 或 `call_tir` 代码之前，必须把每一层的输入形状、权重/偏置形状与输出形状精确算清。输入张量采用 `NCHW` 布局，批次大小 $N = 4$，形状为 $(4, 1, 28, 28)$，数据类型为 `float32`。

对于二维卷积与池化层，输出空间尺寸遵循标准公式：

$$
H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - d(K - 1) - 1}{s} + 1 \right\rfloor
$$

- **Conv2d**（默认 `stride=1, padding=0, dilation=1, kernel_size=(3, 3)`）：
  $$H_{\text{out}} = W_{\text{out}} = \frac{28 + 0 - 1 \times (3 - 1) - 1}{1} + 1 = 26$$
- **MaxPool2d**（`kernel_size=(2, 2)`，PyTorch 默认 `stride = kernel_size = (2, 2)`, `padding=0`）：
  $$H_{\text{out}} = W_{\text{out}} = \left\lfloor \frac{26 - 2}{2} + 1 \right\rfloor = 13$$
- **Flatten**（`start_dim=1` 展平 $C \times H \times W$）：
  $$32 \times 13 \times 13 = 32 \times 169 = 5408$$
  恰好与 `nn.Linear(in_features=5408, out_features=100)` 的输入维度完全匹配。

完整 8 层结构与参数/形状对照如下：

| 层序号 | PyTorch 算子 | 输入形状 | 权重 / 偏置原始形状 | 作业脚手架中偏置形状 | 输出形状 | 核心 MACs（单 batch $N=4$） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | `Conv2d(1, 32, 3x3)` | `(4, 1, 28, 28)` | `W: (32, 1, 3, 3)`, `b: (32,)` | `(1, 32, 1, 1)` | `(4, 32, 26, 26)` | $4 \times 32 \times 26^2 \times 1 \times 9 = 778{,}752$ |
| 1 | `ReLU` | `(4, 32, 26, 26)` | — | — | `(4, 32, 26, 26)` | 逐元素比较 |
| 2 | `MaxPool2d(2x2)` | `(4, 32, 26, 26)` | — | — | `(4, 32, 13, 13)` | $2 \times 2$ 窗口取最大 |
| 3 | `Flatten` | `(4, 32, 13, 13)` | — | — | `(4, 5408)` | 纯视图/重排 |
| 4 | `Linear(5408, 100)` | `(4, 5408)` | `W: (100, 5408)`, `b: (100,)` | `(1, 100)` | `(4, 100)` | $4 \times 5408 \times 100 = 2{,}163{,}200$ |
| 5 | `ReLU` | `(4, 100)` | — | — | `(4, 100)` | 逐元素比较 |
| 6 | `Linear(100, 10)` | `(4, 100)` | `W: (10, 100)`, `b: (10,)` | `(1, 10)` | `(4, 10)` | $4 \times 100 \times 10 = 4{,}000$ |
| 7 | `Softmax(dim=1)` | `(4, 10)` | — | — | `(4, 10)` | 沿 `axis=1` 归一化 |

<div class="callout" markdown="1">
<strong>工程细节提示：</strong>
1. `pytorch_model()` 中使用 `name_map` 将 `nn.Sequential` 自动生成的层索引键（如 `"0.weight"`, `"4.weight"`, `"6.weight"`）映射到 `fasionmnist_mlp_assignment_params.pkl` 中的语义名称。注意层 `1`（ReLU）、`2`（MaxPool2d）、`3`（Flatten）、`5`（ReLU）、`7`（Softmax）均无训练参数，因此索引跳号为 `0 -> 4 -> 6`。<br>
2. 验证函数 `check_equivalence` 会遍历整个 FashionMNIST 测试集（10,000 张图，共 2,500 个 batch），逐 batch 断言 `tvm.testing.assert_allclose(output_from_pytorch, output_from_relax, rtol=1e-4)`。因为最终输出经过 `Softmax`，任何中间层的微小算子语义差异（例如偏置广播维度错误、池化步长错误、权重未转置）都会立即触发校验失败。
</div>

---

## 第二节精解：`relax.BlockBuilder` 与 `emit_te` 导入机制

### 2.1 `BlockBuilder` 构造 `IRModule` 的内部机制

手工为 8 层网络逐一编写 `@T.prim_func` 不仅工作量巨大，而且极易出现缓冲区边界或归约轴错误。`relax.BlockBuilder` 将 **张量表达式（TE）的声明式简洁性** 与 **Relax + TensorIR 的可变换 IR 表达力** 结合起来：

1. **`with bb.function("main", [x]):`**：在内部 `IRModule` 中开启一个 Relax 函数作用域，注册形参 `x: R.Tensor((4, 1, 28, 28), "float32")`。
2. **`with bb.dataflow():`**：开启数据流块作用域。数据流块满足两条严格不变量：
   - **纯函数性（No Side Effects）**：块内所有绑定均为无副作用的纯张量计算；
   - **SSA（静态单赋值）**：所有局部中间结果均为 `DataflowVar`（打印为 `lv0, lv1, ...`），不能直接跨越数据流块边界逃逸。
3. <strong><code>lv = bb.emit_te(func, *args, **kwargs)</code></strong>：
   - 将输入的 Relax `Expr`（含 `TensorStructInfo`）转为占位 `te.Tensor`；
   - 调用 `func(*te_args, **kwargs)` 生成 TE 计算图（`te.Tensor`）；
   - 调用 `te.create_prim_func(...)` 自动生成对应的 `@T.prim_func` 并将其加入当前 `IRModule`；
   - 根据输出 `te.Tensor` 的 shape 与 dtype 推导 `out_sinfo`，在当前数据流块中生成一条 `R.call_tir(prim_func_gv, args, out_sinfo=...)` 并绑定到新的 `DataflowVar`。
4. **`gv = bb.emit_output(lv)`**：将最后一个 `DataflowVar` 导出为数据流块外部可见的普通变量 `Var`（`gv`）。
5. **`bb.emit_func_output(gv)`**：结束当前 Relax 函数并声明返回值。
6. **`bb.get()`**：提取构建完成的 `IRModule`（其中同时包含 `main` Relax 函数与所有由 `emit_te` 自动生成的 TensorIR `PrimFunc`）。

### 2.2 PyTorch 算子 → TOPI 算子精确映射与高频陷阱

在脚手架代码 `create_model_via_emit_te()` 中，作业已经预先将所有权重和偏置封装成了 `relax.const` 常量：

```python
conv2d_weight = relax.const(weight_map["conv2d_weight"], "float32")                       # (32, 1, 3, 3)
conv2d_bias = relax.const(weight_map["conv2d_bias"].reshape(1, 32, 1, 1), "float32")      # (1, 32, 1, 1)
linear0_weight = relax.const(weight_map["linear0_weight"], "float32")                     # (100, 5408)
linear0_bias = relax.const(weight_map["linear0_bias"].reshape(1, 100), "float32")         # (1, 100)
linear1_weight = relax.const(weight_map["linear1_weight"], "float32")                     # (10, 100)
linear1_bias = relax.const(weight_map["linear1_bias"].reshape(1, 10), "float32")          # (1, 10)
```

请注意这里**脚手架特意把偏置 reshape 成了 4D `(1, 32, 1, 1)` 与 2D `(1, 100)`、`(1, 10)`**，这决定了 TOPI 调用的正确姿势：

| 模型层 | 推荐 TOPI 调用 | 关键参数与语义说明 |
| :--- | :--- | :--- |
| `Conv2d`（无 bias） | `topi.nn.conv2d_nchw(x, conv2d_weight, 1, 0, 1)` 或 `topi.nn.conv2d(x, conv2d_weight, strides=1, padding=0, dilation=1)` | `conv2d` 在默认 `data_layout="NCHW"` 下内部直接分派给 `conv2d_nchw`；生成的块名为 `conv2d_nchw`（且附带一个 `pad_temp` 块），与第四节 `target_func` 完美对应。 |
| `Conv2d` Bias Add | `topi.add(lv0, conv2d_bias)` | `(4, 32, 26, 26) + (1, 32, 1, 1)` 触发标准 NumPy 风格广播。 |
| `ReLU` | `topi.nn.relu(lv)` | 逐元素 $\max(x, 0)$，也可用手写 `te.compute`。 |
| `MaxPool2d(2, 2)` | `topi.nn.pool2d(lv2, kernel=(2, 2), stride=(2, 2), dilation=(1, 1), padding=(0, 0, 0, 0), pool_type="max")` | **陷阱**：`topi.nn.pool2d` 的 `padding` 要求 4 元组 `(pad_top, pad_left, pad_bottom, pad_right)`，传入 2 元组会直接报错！ |
| `Flatten` | `topi.nn.batch_flatten(lv3)` 或 `topi.reshape(lv3, (batch_size, 5408))` | 保持第 0 维 `batch_size=4` 不变，将其余维度展平为 `5408`。 |
| `Linear` 矩阵乘 | `topi.nn.dense(lv4, linear0_weight)` 或 `topi.matmul(lv4, linear0_weight, transpose_b=True)` | PyTorch 线性层权重布局为 $(O, I)$，前向计算 $Y = X W^T$。`topi.nn.dense(data, weight)` 原生计算 `data @ weight.T`，无需手工转置。 |
| `Linear` Bias Add | `topi.add(lv5, linear0_bias)` | **陷阱**：`topi.nn.dense(data, weight, bias)` 期望 1D `bias`（形状 `(O,)`），而脚手架给的是 2D `(1, 100)`！直接传给 `dense` 会导致索引维数不匹配，必须分开使用 `topi.add` 做广播加法！ |
| `Softmax(dim=1)` | `topi.nn.softmax(lv9, axis=1)` | 沿类别维 `axis=1` 计算 $\frac{e^{z_i - m}}{\sum_j e^{z_j - m}}$，数值稳定。 |

<div class="callout" markdown="1">
<strong>为什么脚手架把 <code>conv2d_bias</code> / <code>linear0_bias</code> / <code>linear1_bias</code> 预先 reshape 为 <code>(1, 32, 1, 1)</code>、<code>(1, 100)</code>、<code>(1, 10)</code>？</strong><br>
这是因为作业设计者预期你使用独立的 <code>topi.add(tensor, bias)</code>（或自定义广播 TE）来完成偏置加法，同时让 <code>conv2d</code> 单独成为一个不含 bias 块的纯卷积 <code>PrimFunc</code>——这样在第四节对 <code>conv2d</code> 做调度变换时，其原始 TensorIR 结构才能与 <code>target_func</code> 完全对齐。
</div>

{% details 完整参考解答：Section 2 (`create_model_via_emit_te` — TOPI 完整实现) %}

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
            # Layer 0: Conv2d(1 -> 32, 3x3) + Bias
            lv0 = bb.emit_te(
                topi.nn.conv2d, x, conv2d_weight, strides=1, padding=0, dilation=1
            )
            lv1 = bb.emit_te(topi.add, lv0, conv2d_bias)
            # Layer 1: ReLU
            lv2 = bb.emit_te(topi.nn.relu, lv1)
            # Layer 2: MaxPool2d(2x2, stride=2)
            lv3 = bb.emit_te(
                topi.nn.pool2d,
                lv2,
                kernel=(2, 2),
                stride=(2, 2),
                dilation=(1, 1),
                padding=(0, 0, 0, 0),
                pool_type="max",
            )
            # Layer 3: Flatten (4, 32, 13, 13) -> (4, 5408)
            lv4 = bb.emit_te(topi.nn.batch_flatten, lv3)
            # Layer 4: Linear(5408 -> 100) + Bias
            lv5 = bb.emit_te(topi.nn.dense, lv4, linear0_weight)
            lv6 = bb.emit_te(topi.add, lv5, linear0_bias)
            # Layer 5: ReLU
            lv7 = bb.emit_te(topi.nn.relu, lv6)
            # Layer 6: Linear(100 -> 10) + Bias
            lv8 = bb.emit_te(topi.nn.dense, lv7, linear1_weight)
            lv9 = bb.emit_te(topi.add, lv8, linear1_bias)
            # Layer 7: Softmax(dim=1)
            lv10 = bb.emit_te(topi.nn.softmax, lv9, axis=1)
            gv = bb.emit_output(lv10)
        bb.emit_func_output(gv)

    return bb.get()
```

**补充说明（若想手写部分 TE 算子）**：例如手动编写 `linear`（不含 bias）的 TE 描述可写作：

```python
def te_linear(X, W):
    k = te.reduce_axis((0, X.shape[1]), name="k")
    return te.compute(
        (X.shape[0], W.shape[0]),
        lambda i, j: te.sum(X[i, k] * W[j, k], axis=k),
        name="matmul",
    )
```

调用 `bb.emit_te(te_linear, lv4, linear0_weight)` 与 `topi.nn.dense` 数学完全等价。此外，由于上方调用了 `topi.nn.conv2d`，`BlockBuilder` 生成的卷积 TensorIR 函数名通常为 `conv2d`（若直接调用 `topi.nn.conv2d_nchw`，则函数名为 `conv2d_nchw`），且内部包含 `pad_temp` 与 `conv2d_nchw` 两个块，可在调用 `mod.script()` 时直接确认。

{% enddetails %}

{% details IRModule 排错清单（Section 2 常见报错逐项排查） %}

1. **检查 1：是否遗漏 `gv = bb.emit_output(...)`？**
   - **现象**：报错 `DataflowVar ... is used outside the dataflow block` 或 `NameError: name 'gv' is not defined`。
   - **根因**：数据流块内部由 `emit_te` 返回的是 `DataflowVar`，必须先在 `with bb.dataflow():` 内部调用 `gv = bb.emit_output(lv10)` 导出为普通 `Var`，再在数据流块外调用 `bb.emit_func_output(gv)`。
2. **检查 2：`topi.nn.pool2d` 报错维度/长度不合法？**
   - **现象**：`ValueError` 或 `AssertionError` 指向 `padding`。
   - **修复**：确认传入 4 元组 `padding=(0, 0, 0, 0)`，并且 `stride=(2, 2)`、`dilation=(1, 1)`、`pool_type="max"` 均已显式指定。
3. **检查 3：`topi.nn.dense` 传入了 `linear0_bias` 导致索引越界？**
   - **现象**：`IndexError` 或生成维度为 `(4, 1, 100)` 的畸形张量。
   - **修复**：不要把已 reshape 为 `(1, 100)` 的 `linear0_bias` 直接传给 `topi.nn.dense(..., bias=...)`，而是拆分为 `topi.nn.dense(lv4, linear0_weight)` + `topi.add(lv5, linear0_bias)`。
4. **检查 4：编译通过但 `assert_allclose(..., rtol=1e-4)` 失败？**
   - **逐层二分定位法**：
     1. 打印 `mod.script()`，核对 `main` 函数中每一条 `R.call_tir` 的 `out_sinfo` 形状是否与本文 1.1 节表格逐行一致（特别是 `(4, 32, 26, 26)` → `(4, 32, 13, 13)` → `(4, 5408)` → `(4, 100)` → `(4, 10)`）。
     2. 重点核查 `topi.nn.softmax` 是否漏写 `axis=1`（默认 `axis=-1` 在 2D 张量上等价于 `1`，但若前序输出形状不对就会算错轴）。
     3. 若仍无法定位，可临时将 `gv = bb.emit_output(lv_k)` 改为第 $k$ 层输出，并与 PyTorch `torch_model[:idx](data)` 的输出做 `np.max(np.abs(...))` 逐层比对，10 秒内即可精确锁定出错算子。

{% enddetails %}

---

## 第三节精解：通过 DLPack 与目标传递风格集成厂商库

### 3.1 `call_tir` 调用外部函数的数据流与内存所有权

在实际部署中，并非所有算子都需要由编译器生成代码——我们常常需要将高度优化的厂商库（如 cuDNN、oneDNN、PyTorch ATen、BLAS）无缝嵌入 `IRModule`。TVM Relax 通过 **全局 PackedFunc 注册 + 目标传递风格（Destination-Passing Style, DPS）+ DLPack 零拷贝互操作** 实现这一点：

```text
Relax IR (纯函数视角):
  lv0 = R.call_tir("env.conv2d", (x, w, b), out_sinfo=R.Tensor((4, 32, 26, 26), "float32"))
                        │
                        ▼  Relax VM 运行时降级（DPS 变换）
1. Relax VM 根据 out_sinfo 预分配输出缓冲区 out: tvm.runtime.Tensor((4, 32, 26, 26), "float32")
2. 查找全局函数表 "env.conv2d"，以 4 个参数调用: torch_conv2d(x, w, b, out)
3. torch.from_dlpack(...) 将 TVM Tensor 零拷贝包装为 PyTorch Tensor（共享同一块物理内存地址）
4. PyTorch 执行 F.conv2d(x_torch, w_torch, b_torch)，并通过 out_torch.copy_(res) 原地写回 out 的内存
5. 返回后 Relax VM 直接将 out 绑定给 lv0，供后续 TensorIR 算子消费
```

### 3.2 `bb.emit_te` vs `bb.emit(relax.call_tir(...))` 的本质区别

| 对比维度 | `bb.emit_te(te_func, *args)` | `bb.emit(relax.call_tir(extern_name, args, out_sinfo))` |
| :--- | :--- | :--- |
| 目标被调函数 | 自动生成并注册新的 `@T.prim_func` 到 `IRModule` | 直接引用全局字符串标识的外部函数（`relax.ExternFunc`） |
| 输出形状推导 | 由 TE 计算图自动推导 `out_sinfo` | 必须由开发者**手动声明**准确的 `out_sinfo=relax.TensorStructInfo(...)` |
| 后续调度变换 | 可通过 `tvm.s_tir.Schedule(mod)` 做循环变换 | 对编译器是黑盒（不可做 TensorIR 调度），依赖外部库自身优化 |
| 典型场景 | 自定义融合算子、跨硬件代码生成 | 快速接入 PyTorch/NumPy 原型、调用 cuBLAS/cuDNN 等厂商库 |

<div class="callout" markdown="1">
<strong>Section 3 两大高频“静默/崩溃”陷阱：</strong><br>
1. <strong>原地写回陷阱（Pointer Rebinding vs In-place Copy）</strong>：在 `torch_conv2d(..., out)` 中，<code>out_torch = torch.from_dlpack(out)</code> 指向 VM 预分配的缓冲区。如果误写成 <code>out_torch = F.conv2d(...)</code>，只是把 Python 局部变量重绑定到了一个新分配的 PyTorch 张量，VM 持有的 <code>out</code> 内存根本没被写入（全为未初始化垃圾值）！必须使用 <code>out_torch.copy_(res)</code>（或支持 `out=` 参数的算子如 `torch.mm(..., out=out_torch)`）。<br>
2. <strong>Bias 维度陷阱</strong>：脚手架中的 <code>conv2d_bias</code> 形状是 <code>(1, 32, 1, 1)</code>，但 <code>torch.nn.functional.conv2d(input, weight, bias)</code> 严格要求 <code>bias</code> 为一维张量 <code>(out_channels,) = (32,)</code>！直接传入 4D bias 会立刻抛出 <code>RuntimeError: expected 1D bias</code>。解决方法是在外部函数内部执行 <code>b_torch = torch.from_dlpack(b).reshape(-1)</code>，或者让 <code>env.conv2d</code> 仅做无偏置卷积、随后再接 <code>bb.emit_te(topi.add, lv0, conv2d_bias)</code>。
</div>

{% details 完整参考解答：Section 3 (`torch_conv2d` 与 `create_model_with_torch_func`) %}

**方案 A（推荐）：在 `env.conv2d` 中同时完成 Conv2d + Bias（一次外部调用替代两层）**

```python
@tvm.register_global_func("env.conv2d", override=True)
def torch_conv2d(
    x: tvm.runtime.Tensor,
    w: tvm.runtime.Tensor,
    b: tvm.runtime.Tensor,
    out: tvm.runtime.Tensor,
):
    x_torch = torch.from_dlpack(x)
    w_torch = torch.from_dlpack(w)
    # 关键：脚手架中的 conv2d_bias 形状为 (1, 32, 1, 1)，F.conv2d 要求 1D (32,)
    b_torch = torch.from_dlpack(b).reshape(-1)
    out_torch = torch.from_dlpack(out)
    res = F.conv2d(x_torch, w_torch, b_torch)
    # 关键：必须原地拷贝进 DLPack 绑定的输出缓冲区
    out_torch.copy_(res)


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
            # 通过 bb.emit 直接发射对外部函数 "env.conv2d" 的 call_tir
            lv0 = bb.emit(
                relax.call_tir(
                    relax.ExternFunc("env.conv2d"),
                    (x, conv2d_weight, conv2d_bias),
                    out_sinfo=relax.TensorStructInfo((batch_size, 32, 26, 26), "float32"),
                )
            )
            lv1 = bb.emit_te(topi.nn.relu, lv0)
            lv2 = bb.emit_te(
                topi.nn.pool2d,
                lv1,
                kernel=(2, 2),
                stride=(2, 2),
                dilation=(1, 1),
                padding=(0, 0, 0, 0),
                pool_type="max",
            )
            lv3 = bb.emit_te(topi.nn.batch_flatten, lv2)
            lv4 = bb.emit_te(topi.nn.dense, lv3, linear0_weight)
            lv5 = bb.emit_te(topi.add, lv4, linear0_bias)
            lv6 = bb.emit_te(topi.nn.relu, lv5)
            lv7 = bb.emit_te(topi.nn.dense, lv6, linear1_weight)
            lv8 = bb.emit_te(topi.add, lv7, linear1_bias)
            lv9 = bb.emit_te(topi.nn.softmax, lv8, axis=1)
            gv = bb.emit_output(lv9)
        bb.emit_func_output(gv)

    return bb.get()
```

**方案 B（等价备选）：`env.conv2d` 仅计算无偏置卷积，偏置仍由 `topi.add` 完成**

```python
@tvm.register_global_func("env.conv2d_no_bias", override=True)
def torch_conv2d_no_bias(
    x: tvm.runtime.Tensor,
    w: tvm.runtime.Tensor,
    out: tvm.runtime.Tensor,
):
    x_torch = torch.from_dlpack(x)
    w_torch = torch.from_dlpack(w)
    out_torch = torch.from_dlpack(out)
    out_torch.copy_(F.conv2d(x_torch, w_torch))
```

在 `bb.dataflow()` 中调用：
```python
lv0 = bb.emit(
    relax.call_tir(
        relax.ExternFunc("env.conv2d_no_bias"),
        (x, conv2d_weight),
        out_sinfo=relax.TensorStructInfo((batch_size, 32, 26, 26), "float32"),
    )
)
lv1 = bb.emit_te(topi.add, lv0, conv2d_bias)
```
注：在较新版本 TVM 中，`relax.call_tir("env.conv2d", ...)` 与 `relax.call_tir(relax.ExternFunc("env.conv2d"), ...)` 均可工作；显式使用 `relax.ExternFunc(...)` 在不同版本间兼容性最好。

{% enddetails %}

{% details IRModule 排错清单（Section 3 外部函数集成排查） %}

1. **检查 1：`TVMError: Check failed: ... env.conv2d is not registered`**
   - 确认包含 `@tvm.register_global_func("env.conv2d", override=True)` 的代码单元已在 `check_equivalence` 之前运行，且注册名字符串与 `call_tir` 中的名称逐字符一致。
   - 加上 `override=True`，否则在 Notebook 中重复运行修改后的单元格会报重复注册错误。
2. **检查 2：`TypeError: torch_conv2d() takes 3 positional arguments but 4 were given`**
   - 忘记在外部函数签名末尾添加 DPS 输出参数 `out: tvm.runtime.Tensor`！`call_tir` 的参数元组有 $k$ 个输入，实际被调用的外部函数必须接收 $k + 1$ 个参数（最后 1 个是预分配的 `out`）。
3. **检查 3：`RuntimeError: expected 1D bias`**
   - 检查是否将 `(1, 32, 1, 1)` 形状的 `b_torch` 直接传给了 `F.conv2d`；改为 `b_torch = torch.from_dlpack(b).reshape(-1)`。
4. **检查 4：结果全为 0 或随机 NaN，导致 `assert_allclose` 失败**
   - 检查是否在外部函数中误写了 `out_torch = F.conv2d(...)` 而非 `out_torch.copy_(F.conv2d(...))`。
5. **检查 5：`out_sinfo` 形状或 dtype 写错**
   - 检查 `out_sinfo=relax.TensorStructInfo((batch_size, 32, 26, 26), "float32")`。若写错输出尺寸，`out_torch.copy_(res)` 会因形状广播/不匹配直接抛异常，或下游 `pool2d` 形状校验失败。

{% enddetails %}

---

## 第四节精解：端到端 `IRModule` 中的 `conv2d` 调度变换

### 4.1 新调度原语原理：`compute_inline` 与 `fuse`

#### 1. `compute_inline`（计算内联）

在 `before_inline` 示例中，原始程序先完整计算中间缓冲 `B[128, 128]`，再遍历一次读取 `B` 计算 `C`：
- **内联前**：需要额外分配 $128 \times 128 \times 4\text{ B} = 64\text{ KB}$ 的缓冲区 `B`，产生额外的 `B` 写回与重读访存流量。
- **内联后**（`sch.compute_inline(sch.get_sblock("B"))`）：块 `B` 与其分配语句 `alloc_buffer` 被完全消除，表达式 `A[vi, vj] * 2.0` 直接替换进消费者块 `C` 中：
  $$C[v_i, v_j] = (A[v_i, v_j] \times 2.0) + 1.0$$
- **在 `conv2d` 中的作用**：`topi.nn.conv2d` 默认会先生成一个名为 `pad_temp` 的前置拷贝块（即使 `padding=0`）。调用 `sch.compute_inline(block_pad)` 可彻底消除 `pad_temp` 的中间缓冲区和多余内存拷贝，使 `conv2d_nchw` 直接索引输入张量 `rxplaceholder[nn, rc, yy + ry, xx + rx]`。

#### 2. `fuse`（循环融合）

`fuse` 是 `split` 的逆变换，将相邻嵌套循环 $(i \in [0, N_i),\, j \in [0, N_j))$ 合并为单一循环 $f \in [0, N_i N_j)$，并在块内自动插入混合进制（mixed-radix）坐标还原映射：

$$
i = \left\lfloor \frac{f}{N_j} \right\rfloor, \qquad j = f \bmod N_j
$$

当融合 $k$ 个循环 $(l_0, l_1, \dots, l_{k-1})$（范围分别为 $E_0, E_1, \dots, E_{k-1}$）时，记后缀乘积（stride）为 $S_m = \prod_{t=m+1}^{k-1} E_t$（约定 $S_{k-1} = 1$），则总范围为 $E_{\text{total}} = \prod_{t=0}^{k-1} E_t$，第 $m$ 个原坐标还原公式为：

$$
l_m = \left\lfloor \frac{f \bmod (E_m \cdot S_m)}{S_m} \right\rfloor
$$

**为什么要先 `fuse` 再 `parallel` / `unroll` / `vectorize`？**
- 若只对 `i0_0`（范围仅 2）做 `T.parallel`，在多核 CPU（例如 8 核、16 核）上只能利用 2 个线程，严重欠并行；将 4 个外层空间轴融合为 `2704` 后，OpenMP 线程池可以充分负载均衡地调度到所有 CPU 核心。
- 将内层小块循环融合为长度 `8` 的 `T.unroll` 和长度 `4` 的 `T.vectorized`，可以在寄存器分块内展开指令流水并打包成 128-bit（4 个 `float32`）SIMD 向量指令。

---

### 4.2 逆向推导 `target_func` 的分块因子与索引代数

面对作业给出的 `target_func`，**不要死记硬背调度参数**——我们可以直接从它的索引表达式把每一步 `split` 因子与 `reorder` 顺序精确反推出来！

原始 `conv2d_nchw`（内联 `pad_temp` 后）有 7 层循环：
- 4 个空间轴：`i0` (`nn`, 4)、`i1` (`ff`, 32)、`i2` (`yy`, 26)、`i3` (`xx`, 26)
- 3 个归约轴：`i4` (`rc`, 1)、`i5` (`ry`, 3)、`i6` (`rx`, 3)

逐行解读 `target_func` 中的 4 个空间轴绑定表达式：

```python
nn = i0_0_i1_0_i2_0_i3_0_fused // 1352 * 2 + i0_1_i1_1_fused // 4
ff = i0_0_i1_0_i2_0_i3_0_fused % 1352 // 169 * 4 + i0_1_i1_1_fused % 4
yy = i0_0_i1_0_i2_0_i3_0_fused % 169 // 13 * 2 + i2_1_i3_1_fused // 2
xx = i0_0_i1_0_i2_0_i3_0_fused % 13 * 2 + i2_1_i3_1_fused % 2
```

一步步验证每个常数：

1. **提取内层分块因子（看乘数与内层融合轴）**：
   - `nn` 乘 `2`、`i0_1_i1_1_fused` 范围 `8` 且 `nn` 取 `// 4` $\implies$ `i0` 拆分为 `(2, 2)`，即 `factors=[None, 2]`；
   - `ff` 乘 `4`、`ff` 取 `% 4` $\implies$ `i1` 拆分为 `(8, 4)`，即 `factors=[None, 4]`；核对内层融合：$2 \times 4 = 8$，完全一致！
   - `yy` 乘 `2`、`i2_1_i3_1_fused` 范围 `4` 且 `yy` 取 `// 2` $\implies$ `i2` 拆分为 `(13, 2)`，即 `factors=[None, 2]`；
   - `xx` 乘 `2`、`xx` 取 `% 2` $\implies$ `i3` 拆分为 `(13, 2)`，即 `factors=[None, 2]`；核对内层融合：$2 \times 2 = 4$，完全一致！

2. **核对外层融合轴 `i0_0_i1_0_i2_0_i3_0_fused` 的后缀步长**：
   外层 4 个子轴范围依次为 $(E_0, E_1, E_2, E_3) = (2, 8, 13, 13)$：
   - 总迭代次数：$2 \times 8 \times 13 \times 13 = 16 \times 169 = \mathbf{2704}$；
   - $S_3 = 1$：`xx` 外层项为 `% 13`；
   - $S_2 = 13$：`yy` 外层项为 `% (13 \times 13) // 13 = % 169 // 13`；
   - $S_1 = 13 \times 13 = \mathbf{169}$：`ff` 外层项为 `% (8 \times 169) // 169 = % 1352 // 169`；
   - $S_0 = 8 \times 169 = \mathbf{1352}$：`nn` 外层项为 `// 1352`。

   **每一个常数（`2704, 1352, 169, 13, 8, 4, 2`）分毫不差！**

3. **循环嵌套演化图与硬件性能动机**：

```text
[原始循环树]
  pad_temp (4, 1, 28, 28)
  for i0(4), i1(32), i2(26), i3(26):         # 空间轴
    for i4(1), i5(3), i6(3):                 # 归约轴
      conv2d_nchw (init + update 耦合在一起)

      │ 1. compute_inline(pad_temp)
      │ 2. split: i0(2,2), i1(8,4), i2(13,2), i3(13,2)
      │ 3. reorder: (i0_0,i1_0,i2_0,i3_0) -> (i4,i5,i6) -> (i0_1,i1_1,i2_1,i3_1)
      ▼
[重排后循环树]
  for i0_0(2), i1_0(8), i2_0(13), i3_0(13):  # 外层 Tile 坐标（2704 个互不冲突的输出 Tile）
    for i4(1), i5(3), i6(3):                 # 归约轴提升到内层 Tile 之外：输入权重复用！
      for i0_1(2), i1_1(4), i2_1(2), i3_1(2):# 2×4×2×2 = 32 个 float32 累加器驻留寄存器
        conv2d_nchw

      │ 4. decompose_reduction(block, i4)    # 把 0 初始化提到归约循环之前，消除循环内分支判断
      │ 5. fuse + parallel(2704) / unroll(8) / vectorize(4)
      ▼
[最终 target_func]
  for i0_0_i1_0_i2_0_i3_0_fused in T.parallel(2704):     # 线程级并行，每线程独占 32 float 输出块
    for i0_1_i1_1_fused_init in T.unroll(8):             # 展开初始化
      for i2_1_i3_1_fused_init in T.vectorized(4):       # SIMD 置零
        conv2d_nchw_init = 0.0
    for i4, i5, i6 in T.grid(1, 3, 3):                   # 9 次归约迭代复用同一批累加器
      for i0_1_i1_1_fused in T.unroll(8):                # 寄存器级循环展开
        for i2_1_i3_1_fused in T.vectorized(4):          # 4-wide SIMD 乘加
          conv2d_nchw_update += input * weight
```

### 4.3 多函数 `IRModule` 调度与 `decompose_reduction` 顺序细节

1. **多函数 `IRModule` 的块定位**：
   当 `sch = tvm.s_tir.Schedule(mod)` 的输入是整个端到端 `IRModule`（里面包含 `main`、`conv2d`、`add`、`relu`、`pool2d`、`dense` 等十余个函数）时，必须通过 `func_name` 显式指定目标 TensorIR 函数名：
   ```python
   block_conv = sch.get_sblock(name="conv2d_nchw", func_name="conv2d")
   block_pad = sch.get_sblock(name="pad_temp", func_name="conv2d")
   ```
   > 注意：作业文字中沿用了旧 API 名称 `sch.get_block`，在当前 `tvm.s_tir` 接口中对应 `sch.get_sblock`。此外，具体 `func_name` 取决于第二节传给 `emit_te` 的函数名（`topi.nn.conv2d` 生成 `"conv2d"`，`topi.nn.conv2d_nchw` 生成 `"conv2d_nchw"`），动手前务必打印 `mod.script()` 核对！

2. **细节洞察：先 `fuse` 再 `decompose_reduction` vs 先 `decompose_reduction` 再 `fuse`**：
   仔细观察 `target_func` 中初始化循环的变量名：`i0_1_i1_1_fused_init` 和 `i2_1_i3_1_fused_init`（后缀是 `_fused_init` 而非 `_init_fused`）。
   - **写法 1（严格按脚手架 Step 5 → Step 6 顺序）**：先调用 `init_block = sch.decompose_reduction(block_conv, i4)`，此时 `conv2d_nchw_init` 与 `conv2d_nchw_update` 各有一份内层循环，因此在 Step 6 中需要**分别**对 `block_conv` 的内层循环和 `init_block` 的内层循环执行 `fuse` + `unroll`/`vectorize`（外层 `i0_0..i3_0` 共享，只需融合一次并 `parallel`）。
   - **写法 2（先 `fuse` 并标注内层循环，再 `decompose_reduction`）**：先融合外层与内层循环并标注 `parallel`/`unroll`/`vectorize`，最后执行 `sch.decompose_reduction(block_conv, i4)`。TVM 会自动克隆已融合且带标注的内层循环并追加 `_init` 后缀，生成与 `target_func` **逐字完全一致**的 TVMScript！

{% details 完整参考解答：Section 4（多函数 IRModule 调度脚本 — 两种等价写法） %}

#### 写法 1：严格遵循脚手架 Step 1–6 顺序

```python
mod = create_model_via_emit_te()
sch = tvm.s_tir.Schedule(mod)

# 先根据 mod.script() 确认卷积函数名（使用 topi.nn.conv2d 时为 "conv2d"；若用 topi.nn.conv2d_nchw 则为 "conv2d_nchw"）
conv_func_name = "conv2d"

# Step 1. Get blocks
block_conv = sch.get_sblock(name="conv2d_nchw", func_name=conv_func_name)
block_pad = sch.get_sblock(name="pad_temp", func_name=conv_func_name)

# Step 2. Inline the padding block (if exists)
sch.compute_inline(block_pad)

# Step 3. Get loops
i0, i1, i2, i3, i4, i5, i6 = sch.get_loops(block_conv)

# Step 4. Organize the loops (split + reorder)
i0_0, i0_1 = sch.split(i0, factors=[None, 2])
i1_0, i1_1 = sch.split(i1, factors=[None, 4])
i2_0, i2_1 = sch.split(i2, factors=[None, 2])
i3_0, i3_1 = sch.split(i3, factors=[None, 2])
sch.reorder(i0_0, i1_0, i2_0, i3_0, i4, i5, i6, i0_1, i1_1, i2_1, i3_1)

# Step 5. decompose reduction (在最外层归约轴 i4 之前拆出 init 块)
block_init = sch.decompose_reduction(block_conv, i4)

# Step 6. fuse + vectorize / fuse + parallel / fuse + unroll
# 6a. 融合共享的外层空间轴并并行化
outer_fused = sch.fuse(i0_0, i1_0, i2_0, i3_0)
sch.parallel(outer_fused)

# 6b. 融合并标注 update 块的内层空间轴
update_unroll = sch.fuse(i0_1, i1_1)
update_vec = sch.fuse(i2_1, i3_1)
sch.unroll(update_unroll)
sch.vectorize(update_vec)

# 6c. 融合并标注 init 块的内层空间轴
_, init_i0_1, init_i1_1, init_i2_1, init_i3_1 = sch.get_loops(block_init)
init_unroll = sch.fuse(init_i0_1, init_i1_1)
init_vec = sch.fuse(init_i2_1, init_i3_1)
sch.unroll(init_unroll)
sch.vectorize(init_vec)

IPython.display.Code(sch.mod[conv_func_name].script(), language="python")
```

#### 写法 2：先 `fuse` + 标注，再 `decompose_reduction`（逐字复现 `target_func`）

```python
mod = create_model_via_emit_te()
sch = tvm.s_tir.Schedule(mod)
conv_func_name = "conv2d"

block_conv = sch.get_sblock(name="conv2d_nchw", func_name=conv_func_name)
block_pad = sch.get_sblock(name="pad_temp", func_name=conv_func_name)
sch.compute_inline(block_pad)

i0, i1, i2, i3, i4, i5, i6 = sch.get_loops(block_conv)
i0_0, i0_1 = sch.split(i0, factors=[None, 2])
i1_0, i1_1 = sch.split(i1, factors=[None, 4])
i2_0, i2_1 = sch.split(i2, factors=[None, 2])
i3_0, i3_1 = sch.split(i3, factors=[None, 2])
sch.reorder(i0_0, i1_0, i2_0, i3_0, i4, i5, i6, i0_1, i1_1, i2_1, i3_1)

outer_fused = sch.fuse(i0_0, i1_0, i2_0, i3_0)
inner_unroll = sch.fuse(i0_1, i1_1)
inner_vec = sch.fuse(i2_1, i3_1)
sch.parallel(outer_fused)
sch.unroll(inner_unroll)
sch.vectorize(inner_vec)

# 自动克隆带 unroll/vectorize 标注的 *_fused_init 循环
sch.decompose_reduction(block_conv, i4)

IPython.display.Code(sch.mod[conv_func_name].script(), language="python")
```

运行验证：
```python
test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)
check_equivalence(sch.mod, torch_model, test_loader)
```
两种写法均会与 `pytorch_model()` 在整个测试集上以 `rtol=1e-4` 精度完全通过等价性检验。

{% enddetails %}

{% details IRModule 排错清单（Section 4 调度变换与合法性检查） %}

1. **检查 1：`ScheduleError: Cannot find a block with the specified name`**
   - **原因**：`func_name` 或 `block_name` 与实际生成的 `IRModule` 不一致。
   - **定位命令**：打印 `[gv.name_hint for gv in mod.functions]` 查看所有函数名，再打印 `mod[conv_func_name].script()` 核对 `T.sblock("...")` 的精确名字（例如用了 `topi.nn.conv2d_nchw` 时函数名是 `"conv2d_nchw"`；若是手写 TE 卷积，可能根本没有 `"pad_temp"` 块，应跳过 Step 2）。
2. **检查 2：`sch.get_loops(block_conv)` 解包数量报错（`ValueError: not enough/too many values to unpack`）**
   - **原因**：若忘记对 `pad_temp` 执行 `compute_inline`，不会直接改变 `conv2d_nchw` 的循环层数，但若你手写了带 bias 融合的 TE 或误取了 `block_pad` 的循环（4 层），解包为 7 个变量就会报错。始终先 `print(len(sch.get_loops(block_conv)))` 确认是 7 层 `(nn, ff, yy, xx, rc, ry, rx)`。
3. **检查 3：`sch.decompose_reduction` 报错归约轴位置不合法**
   - **规则**：`decompose_reduction(block, loop)` 的第二个参数 `loop` 必须是**包含所有归约轴的最外层归约循环**（此处即 `i4`），且该循环之上只能有空间轴、之下包含所有归约轴。如果在 `reorder` 之前就调用，或者误传入了 `i3_0`、`i5`、`i0_1`，都会触发合法性检查失败。
4. **检查 4：`sch.vectorize` 或 `sch.fuse` 报错非紧凑子循环**
   - **规则**：`sch.fuse(l1, l2)` 要求 `l1` 是 `l2` 的**直接唯一父循环**（中间不能穿插其他 sibling 块或循环）。如果在写法 1 中于 `decompose_reduction` 之后只调度了 `block_conv`，别忘了 `block_init` 的内层循环是独立拷贝，需通过 `sch.get_loops(block_init)` 重新获取后再融合与标注。
5. **检查 5：验证时忘了传 `sch.mod`？**
   - 确保最终调用的是 `check_equivalence(sch.mod, torch_model, test_loader)`，而非未变换的旧 `mod`。

{% enddetails %}

{% details 深度自测思考题：为什么 `target_func` 对 `(i2_1, i3_1)` 做 `T.vectorized(4)` 在真实 CPU 上未必最优？ %}

**问题**：观察 `target_func` 最内层的向量化循环：
```python
for i2_1_i3_1_fused in T.vectorized(4):
    yy = ... + i2_1_i3_1_fused // 2
    xx = ... + i2_1_i3_1_fused % 2
    conv2d_nchw[nn, ff, yy, xx] = ...
```
从 CPU SIMD 硬件访存的角度分析：这 4 个迭代访问的 `conv2d_nchw[nn, ff, yy, xx]` 和输入 `rxplaceholder[nn, rc, yy + ry, xx + rx]` 在内存中是连续的吗？如何改进分块策略以获得真正的连续 4-wide / 8-wide SIMD 访存？

**硬件级剖析**：

1. **内存跨步（Stride）分析**：
   在 `NCHW` 行优先布局中，输出张量 `conv2d_nchw` 形状为 `(4, 32, 26, 26)`：
   - 沿 `xx` 方向步长为 **1 个 `float32`（4 B）**；
   - 沿 `yy` 方向步长为 **26 个 `float32`（104 B）**。
   当 `i2_1_i3_1_fused` 取 `0, 1, 2, 3` 时，它访问的 4 个位置是：
   - `lane 0`: `(yy0, xx0)` → 偏移 $+0$
   - `lane 1`: `(yy0, xx0 + 1)` → 偏移 $+1$
   - `lane 2`: `(yy0 + 1, xx0)` → 偏移 $+26$
   - `lane 3`: `(yy0 + 1, xx0 + 1)` → 偏移 $+27$

2. **对 LLVM SIMD 代码生成的影响**：
   这 4 个元素分布在**两段不连续的 2-element 短片段**中（中间跳过了 24 个 float）。对于输入 `rxplaceholder`（行步长 28）同样如此。因此编译器无法生成单条连续向量加载/存储指令（如 x86 AVX `vmovups` 或 ARM NEON `ld1`），而不得不退化为两条 64-bit 加载再拼装（shuffle/insert），或者使用高延迟的 `vgatherdps` / 标量回退，严重折损 SIMD 吞吐率。

3. **改进方向**：
   - **纯 `xx` 维度向量化**：由于 $26 = 2 \times 13$ 不能被 4 或 8 整除，可将 `i3` (`xx`) 按 `factors=[None, 4]` 拆分（TVM 自动插入边界 predicate，或采用 `factors=[None, 2]` / `factors=[None, 13]`），让最内层 `T.vectorized` 仅作用在单位步长的 `xx` 子轴上，保证 100% 连续内存访问（unit-stride vector load/store）。
   - **数据布局变换（`NCHWc`）**：在工业级 CPU 卷积调度（如 TVM AutoTVM / MetaSchedule 的 x86 `conv2d_NCHWc`）中，会将输出通道维 `ff` 切分并重排为 `(N, C/c, H, W, c)`（其中 $c = 8$ 对应 AVX2 256-bit 或 $c = 16$ 对应 AVX-512 512-bit），使通道子块 `c` 成为最内层连续维，同时对输入权重 `OIHW` 预打包为 `OIHW1i8o`，从而让加载与 FMA 全部达到满宽度连续 SIMD 吞吐！这也正是作业第四节特别强调“`target_func` 并非所有硬件上的最优答案”的深层硬件原因。

{% enddetails %}
