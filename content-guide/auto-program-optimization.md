前面几章建立了 MLC 的三层核心抽象——**计算图（Relax）**、**元张量函数（TensorIR `PrimFunc`）**与**外部库注册调用（`call_dps_packed`）**，并展示了如何手工编写确定性调度（`split`、`reorder`、`decompose_reduction` 等）加速矩阵乘。本章正式将重心从**抽象**转向**自动化程序变换**：学习如何用**随机调度变换（Stochastic Schedule Transformation）**刻画庞大的合法程序搜索空间，剖析 **MetaSchedule** 的 **Trace 演化搜索**与 **XGBoost 排序代价模型（Ranking Cost Model）**背后的数学机理，并打通“单算子自动调优 → 回填 `IRModule` → 端到端模型加速”的完整闭环。

<div class="callout" markdown="1">

**本章核心问题**：对于同一个 $128 \times 128$ 矩阵乘，不同 CPU 微架构（L1/L2 缓存容量、SIMD 宽度、核心数、硬件预取策略）的最优分块因子与循环排布迥然不同。手工枚举既不可扩展也极易陷入局部次优。自动程序优化的核心思路是把**“硬编码一个具体调度”**升级为**“声明一个参数化的合法变换空间 + 用代价模型引导高效搜索”**。

</div>

## 一、从确定性调度到 Schedule Trace：可重放的程序变换代数

回顾 `MyModule` 中的 $128 \times 128$ 矩阵乘算子：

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

在手工调度 `schedule_mm(sch, jfactor=4)` 中，我们对 `j` 轴做拆分并把内层块 `j_1` 移入规约轴 `k` 内侧，以提升矩阵 `B[vk, vj]` 在行主序存储下的缓存行局部性，随后执行 `decompose_reduction(block_C, k)` 将初始化与累加分离。

### 1.1 `tvm.s_tir.Schedule` 的双轨状态模型

在 TensorIR 中，一个 `Schedule` 对象始终维护两份同步状态：

1. **当前 IR 状态 `sch.mod`**：实时反映已经施加的循环变换结果，可直接传入 `tvm.compile(sch.mod, target="llvm")` 编译测速。
2. **变换轨迹 `sch.trace`**：以结构化指令序列形式精确记录“从原始 `IRModule` 演化到当前 `sch.mod`”的每一步操作。

形式化地，一条 Schedule Trace 可以定义为一个有序二元组：

$$\mathcal{T} = \langle \mathcal{I},\; \mathcal{D} \rangle$$

其中：
- $\mathcal{I} = [I_1, I_2, \dots, I_L]$ 是调度原语指令序列（如 `get_sblock`、`get_loops`、`sample_perfect_tile`、`split`、`reorder`、`decompose_reduction`）；
- $\mathcal{D}: \text{RV} \to \mathcal{V}$ 是**决策字典（`decisions`）**，将指令中创建的每个随机变量映射到一个具体取值。

只要给定初始程序 $M_0$ 与轨迹 $\mathcal{T}$，目标程序即可通过确定性重放（Replay）唯一还原：

$$M^* = \text{Apply}(M_0,\; \mathcal{I},\; \mathcal{D})$$

这一性质是后续一切自动化搜索、持久化存储（Database）以及轨迹变异（Trace Mutation）的基石。

---

## 二、随机调度变换与搜索空间设计

将确定性调度 `schedule_mm` 改写为随机调度 `stochastic_schedule_mm`，只需把硬编码的 `jfactor=4` 替换为采样原语 `sch.sample_perfect_tile(loop=j, n=2)`：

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

### 2.1 符号随机变量（Symbolic RV）与延迟查表语义

拆解 `stochastic_schedule_mm` 的逐步执行过程，可以发现一个关键的编译器设计机制：

| 执行阶段 | 调用原语 | `sch.trace` 变化 | `sch.mod` 变化 |
| :--- | :--- | :--- | :--- |
| 1. 句柄定位 | `get_sblock` / `get_loops` | 追加指令，无决策项 | 不变 |
| 2. 随机采样 | `j_factors = sch.sample_perfect_tile(j, n=2)` | 追加采样指令，并在 `decisions` 中写入具体抽样结果（如 `[8, 16]`） | **不变**（尚未改写 AST） |
| 3. 消费变量 | `sch.split(j, factors=j_factors)` | 记录 `split` 引用的是符号变量 `v0, v1`（`ExprRV`），而非字面量 `8, 16` | 查表 $\mathcal{D}[v_0]=8, \mathcal{D}[v_1]=16$，真正切分循环 |
| 4. 后续变换 | `sch.reorder` / `decompose_reduction` | 追加确定性结构变换指令 | 同步更新循环嵌套与 Block 结构 |

关键在于：`type(j_factors[0])` 返回的不是 Python `int`，而是 TensorIR 的**符号随机变量 `ExprRV`**。将“指令骨架 $\mathcal{I}$”与“具体数值决策 $\mathcal{D}$”解耦之后，搜索算法可以在不重新运行 Python 脚本、不重写指令序列的前提下，直接修改 `decisions` 并重放 Trace 来生成全新的合法程序。

### 2.2 随机调度空间的组合数学推导

为什么需要专门的搜索算法？我们可以精确计算 `sample_perfect_tile` 所张成的离散搜索空间大小。

设某循环轴的长度为正整数 $N$，其标准质因数分解为：

$$N = \prod_{r=1}^{q} p_r^{e_r}$$

`sample_perfect_tile(loop, n)` 要求抽取有序正整数元组 $(f_1, f_2, \dots, f_n)$，使得：

$$\prod_{m=1}^{n} f_m = N, \qquad f_m \in \mathbb{Z}^+$$

等价地，对每一个质因子 $p_r$，我们需要将其总指数 $e_r$ 分配给 $n$ 个因子各自的指数 $(a_{r,1}, a_{r,2}, \dots, a_{r,n})$，满足非负整数约束 $\sum_{m=1}^{n} a_{r,m} = e_r$。由组合数学的**隔板法（Stars and Bars）**，单个质因子的合法分配方式有 $\binom{e_r + n - 1}{n - 1}$ 种；由于各质因子相互独立，该循环轴的完美拆分总数严格等于：

$$|\Omega_{\text{tile}}(N, n)| = \prod_{r=1}^{q} \binom{e_r + n - 1}{n - 1}$$

代入本章 $N = 128 = 2^7$（即 $q=1, p_1=2, e_1=7$）进行量化分析：

- **2 级分块（$n=2$，本章 `stochastic_schedule_mm`）**：
  $$|\Omega_{\text{tile}}(128, 2)| = \binom{7 + 2 - 1}{2 - 1} = \binom{8}{1} = 8$$
  即 `[1,128], [2,64], [4,32], [8,16], [16,8], [32,4], [64,2], [128,1]` 共 8 种配置。
- **4 级分块（$n=4$，典型 CPU 缓存层级：多核并行 / L2 / L1 / 寄存器微核）**：
  $$|\Omega_{\text{tile}}(128, 4)| = \binom{7 + 4 - 1}{4 - 1} = \binom{10}{3} = 120$$
- **完整 GEMM 多轴联合空间**：若同时对 $i$ 轴做 4 级分块、$j$ 轴做 4 级分块、$k$ 轴做 2 级分块（$\binom{8}{1}=8$），再叠加循环展开阈值（`sample_categorical` 4 选 1）、并行/向量化粒度、局部缓冲写回位置（`sample_compute_location` 约 6 选 1），即便对一个极小的 $128 \times 128$ 矩阵乘，总搜索空间规模也会迅速膨胀至：
  $$|\mathcal{S}| \approx 120 \times 120 \times 8 \times 4 \times 6 \approx 2.76 \times 10^6$$
  而当矩阵尺寸增大到 $N = 1024 = 2^{10}$ 或含多质因子（如 $784 = 2^4 \times 7^2$）时，完整多级调度空间轻易突破 $10^8 \sim 10^{10}$！

### 2.3 核心随机采样原语全景

MetaSchedule 并非只包含 `sample_perfect_tile`，而是通过一组正交的随机原语构造完整的搜索空间：

| 随机采样原语 | 返回变量类型 | 采样支撑集（Support） | 对应底层硬件优化语义 |
| :--- | :--- | :--- | :--- |
| `sample_perfect_tile(loop, n)` | `List[ExprRV]` | 满足 $\prod f_m = N$ 的所有 $n$ 元正整数分解 | 多级缓存分块（Register / L1 / L2 / Shared Mem）与并行切分 |
| `sample_categorical(candidates, probs)` | `ExprRV` | 有限离散候选集 $\{c_1, \dots, c_m\}$ | 循环展开上限（如 `max_unroll_step` $\in \{0, 16, 64, 512\}$）、向量化长度等 |
| `sample_compute_location(block, loop)` | `LoopRV` | 消费者循环嵌套中的合法插入层级 | 控制 `compute_at` / `cache_read` / `cache_write` 的计算融合与内存复用粒度 |

![随机变换搜索空间示意图](/assets/images/auto_prog_optim_transformation_search.png)

### 2.4 交互体验：TensorIR 逐阶调度变换与 AutoScheduling 目标

当我们在 `ms.tune_tir` 中移除 `space=ms.space_generator.ScheduleFn(stochastic_schedule_mm)` 后，MetaSchedule 会启动**默认 AutoScheduling**：自动分析 `MyModule` 中 Block `C` 的轴属性（`"SSR"`）与读写模式，触发内置规则（`MultiLevelTiling`、`ParallelizeVectorizeUnroll`、`AutoInline` 等），自动探索多级分块、初始化分离、SIMD 向量化与多线程并行。点击下方交互实验台的各个阶段，直观感受这些变换组合如何将朴素循环逐阶提速：

<div data-widget="mlc-schedule-sim"></div>

<div class="callout" markdown="1">

**手工 `ScheduleFn` vs. 默认 AutoScheduling 的工程权衡**：
- **`ScheduleFn`（定制随机模板）**：搜索空间紧凑、专家先验强，适合高度特化的定制算子或已知微架构模板（如手写微内核边界），但无法自动发现模板之外的优化（例如本例 `stochastic_schedule_mm` 仅拆分 `j` 轴，未引入多级分块与向量化）。
- **默认 AutoScheduling（`PostOrderApply` 规则引擎）**：基于静态 IR 分析（Dataflow、Spatial/Reduction 轴映射）自动生成高上限的通用随机空间，往往能在几十次试验内大幅超越简单手写模板，代价是空间更大、需要更强的搜索算法和代价模型。

</div>

---

## 三、MetaSchedule 引擎剖析：Trace 演化搜索与 XGBoost 排序代价模型

如果直接用本章开头的 `random_search` 暴力采样——每次采样都执行完整的 `LLVM 编译 + CPU 计时`，单次评估耗时往往在 $0.2 \sim 1.5\text{ s}$ 量级。面对 $10^7$ 规模的搜索空间，纯随机采样在有限预算（例如 `max_trials_global=64`）内几乎不可能撞见全局最优解。

MetaSchedule 通过**“离线代理评分（XGBoost Cost Model）+ 轨迹级演化搜索（Evolutionary Search on Traces）+ 多进程并行实测（Parallel Measure）”**三驾马车打破了这一瓶颈：

```text
                ┌───────────────────────────────────────────────────────┐
                │   Space Generator (ScheduleFn / Default Rules)        │
                │   生成初始合法设计空间 Sketch + 初始随机 Trace 种群       │
                └──────────────────────────┬────────────────────────────┘
                                           ▼
        ┌───────────────────────────────────────────────────────────────────┐
        │             Evolutionary Search on Traces (无硬件实测)              │
        │  ┌─────────────────┐   Mutators (MutateTileSize / Unroll / ...)  │
        │  │  当前候选种群     │ ──────────────────────────────────────────► │
        │  │  Traces {T_i}   │ ◄── Postproc 合法性校验 + XGBoost 批量打分    │
        │  └─────────────────┘     (微秒级/候选，每轮筛选数千个 Trace)         │
        └──────────────────────────┬────────────────────────────────────────┘
                                   │ ε-Greedy 选出 Top-K 候选 (如 K = 64)
                                   ▼
        ┌───────────────────────────────────────────────────────────────────┐
        │        Parallel Builder (多进程编译) + Runner (本机/RPC 实测)        │
        │        测得真实硬件延迟 y_i = latency(P_i)                          │
        └──────────────────────────┬────────────────────────────────────────┘
                                   │ 写入 TuningRecord (JSON Database)
                                   ▼
        ┌───────────────────────────────────────────────────────────────────┐
        │   Online Retraining: 用累计实测数据重新拟合 XGBoost Ranking Model    │
        └──────────────────────────┬────────────────────────────────────────┘
                                   └──────────► 反馈给下一轮演化搜索（循环迭代）
```

### 3.1 直接在 Trace 上做演化搜索（Trace Evolution）

为什么 MetaSchedule 不把调度参数拍平成定长实数向量去跑遗传算法或贝叶斯优化，而是坚持在 **Trace $\mathcal{T} = \langle \mathcal{I}, \mathcal{D} \rangle$** 上做变异？

根本原因在于**结构化条件依赖**：不同 Sketch 的指令长度 $L$ 不同、不同 `sample_compute_location` 决策会改变后续循环嵌套深度，进而动态改变可用的随机变量集合；拍平为定长向量会破坏约束并产生大量非法程序。

MetaSchedule 的 **Mutator（变异算子）** 直接操作决策字典 $\mathcal{D}$ 并执行增量重放校验：

1. **`MutateTileSize`**：随机选中一条 `sample_perfect_tile` 决策向量 $(f_1, \dots, f_n)$，在保持乘积 $\prod f_m = N$ 严格不变的前提下，选取两个维度 $a \neq b$ 与 $f_a$ 的一个非平凡因子 $d \mid f_a$，执行质因子迁移：
   $$f_a' = f_a / d, \qquad f_b' = f_b \cdot d$$
   例如将 `[16, 8]` 变异为 `[32, 4]` 或 `[8, 16]`。这保证了变异结果 100% 满足完美整除约束，永远不会浪费算力去构造非法分块。
2. **`MutateParallel` / `MutateUnroll`**：直接改写 `sample_categorical` 对应的并行粒度上限或循环展开阈值（如从 `64` 切换为 `512`）。
3. **`MutateComputeLocation`**：改写 `sample_compute_location` 的目标循环层级，在“外层缓存复用”与“内层寄存器融合”之间平滑探索。

变异产生的新决策 $\mathcal{D}'$ 立即通过 `Apply(M_0, I, D')` 重放，并经过 **Postprocessor**（检查共享内存容量、线程数上限、向量化对齐、合法内存归约等硬件约束）；只有通过全部校验的 Trace 才会被送入 XGBoost 代价模型打分。

### 3.2 XGBoost 代价模型与排序损失（Ranking Loss）完整数学推导

在演化搜索阶段，系统需要在几十毫秒内评估数千个候选 Trace。MetaSchedule 采用基于梯度提升决策树（GBDT / XGBoost）的 **Block 级特征聚合 + 成对排序代价模型**。

#### Step 1：Block 级特征提取与程序级打分聚合

对于候选程序 $P_i$ 中的每一个计算块 $b \in \mathcal{B}(P_i)$，特征提取器（`PerStoreFeature`）从 TensorIR AST 中静态抽取固定维度的硬件微架构特征向量 $\mathbf{x}_b \in \mathbb{R}^d$，主要涵盖四类物理量：
- **计算特征**：浮点/整数运算次数（FLOPs）、算术强度近似；
- **访存与局部性特征**：各读写 Buffer 的访问步长（Stride）、缓存行触达数（Touched Bytes）、数据复用率（Reuse Ratio）；
- **并行与向量化特征**：最外层并行循环长度、向量化宽度、循环展开系数；
- **分配与结构特征**：局部缓冲区占用字节数、循环嵌套深度与迭代域乘积。

由于不同调度（例如是否插入 `cache_read` / `decompose_reduction`）产生的 Block 数量 $|\mathcal{B}(P_i)|$ 并不相同，XGBoost 对**每个 Block** 预测一个标量贡献值 $g_\theta(\mathbf{x}_b) = \sum_{t=1}^{T} h_t(\mathbf{x}_b)$（$h_t$ 为第 $t$ 棵回归树），再通过**跨 Block 线性求和**得到整个候选程序 $P_i$ 的代理性能得分：

$$f_\theta(P_i) = \sum_{b \in \mathcal{B}(P_i)} g_\theta(\mathbf{x}_b)$$

> **为何求和聚合天然适配异构程序？** 当某个调度通过 `cache_read` 新增了一个数据搬运 Block，其额外开销与收益会作为独立的特征向量 $\mathbf{x}_{b_{\text{new}}}$ 加入求和项，模型无需改变输入维度即可统一评估任意结构的 TensorIR 程序。

#### Step 2：为什么选用排序损失（Ranking Loss）而非均方误差（MSE）？

若直接用 MSE 拟合硬件延迟 $y_i = \text{latency}(P_i)$，会面临两个致命缺陷：
1. **尺度极度偏斜**：同一搜索空间中，劣质调度可能耗时 $50\text{ ms}$，而顶级调度仅耗时 $0.05\text{ ms}$（相差 $10^3$ 倍）。MSE 的平方惩罚会被极慢样本的巨大残差完全主导，导致模型对 $0.05\text{ ms}$ 与 $0.08\text{ ms}$ 之间关键性能差异的分辨能力几乎为零。
2. **搜索目标是偏序而非绝对值**：演化搜索只需要在同一次调优任务（同一个 Workload）内选出“相对更快”的 Top-$K$ 候选，并不需要精确预测绝对毫秒数。

因此，MetaSchedule 首先将同一 Workload 下已测样本的真实延迟 $y_i > 0$ 归一化为**相对吞吐标签** $s_i \in (0, 1]$：

$$s_i = \frac{\min_{k} y_k}{y_i}$$

显然，实测越快的程序，$s_i$ 越接近 $1$（当前最优者 $s_{\text{best}} = 1$）；慢 $100$ 倍的劣质调度 $s_i = 0.01$。

#### Step 3：Pairwise Logistic Ranking Loss（sRank / LambdaRank 风格）及其一阶/二阶导数推导

对于同一 Workload 中任意满足 $s_i > s_j$（即程序 $P_i$ 实测严格快于 $P_j$）的有序样本对 $(i, j)$，定义预测分差 $\Delta_{ij} = f_\theta(P_i) - f_\theta(P_j)$。带权重的成对对数排序损失（Weighted Pairwise Logistic Ranking Loss）定义为：

$$\mathcal{L}(\theta) = \sum_{(i, j):\, s_i > s_j} w_{ij}\,\log\Big(1 + \exp\big(-\sigma(f_\theta(P_i) - f_\theta(P_j))\big)\Big) + \Omega(\theta)$$

其中：
- $\sigma > 0$ 为控制 Sigmoid 陡峭度的温度/缩放超参数；
- $w_{ij} \ge 0$ 为样本对权重（例如取 $w_{ij} = |s_i - s_j|$ 或基于排名的 $|\Delta \text{NDCG}_{ij}|$），确保顶部高性能候选之间的排序错误受到远高于底部劣质样本的惩罚；
- $\Omega(\theta) = \sum_{t=1}^{T} \left(\gamma L_t + \frac{1}{2}\lambda \|\mathbf{w}_t\|_2^2\right)$ 为 XGBoost 标准的叶子数 $L_t$ 与叶子权重 $L_2$ 正则项。

为了在 XGBoost 中通过二阶泰勒展开高效生长决策树，我们必须显式求出一阶梯度（Gradient）与二阶海森（Hessian）。记单对损失为 $\ell_{ij} = w_{ij}\log\left(1 + e^{-\sigma(f_i - f_j)}\right)$，并引入辅助概率项（预测“逆序”的概率）：

$$p_{ij} \triangleq \frac{1}{1 + \exp\big(\sigma(f_i - f_j)\big)} = \frac{e^{-\sigma(f_i - f_j)}}{1 + e^{-\sigma(f_i - f_j)}} \in (0, 1)$$

对 $f_i$ 和 $f_j$ 分别求一阶偏导：

$$\frac{\partial \ell_{ij}}{\partial f_i} = w_{ij} \cdot \frac{-\sigma\, e^{-\sigma(f_i - f_j)}}{1 + e^{-\sigma(f_i - f_j)}} = -\sigma w_{ij} p_{ij}$$

$$\frac{\partial \ell_{ij}}{\partial f_j} = w_{ij} \cdot \frac{+\sigma\, e^{-\sigma(f_i - f_j)}}{1 + e^{-\sigma(f_i - f_j)}} = +\sigma w_{ij} p_{ij}$$

直觉校验：如果模型把更快的 $P_i$ 打分低于 $P_j$（$f_i < f_j$），则 $p_{ij} \to 1$，产生强烈的负梯度 $-\sigma w_{ij}$ 推高 $f_i$、正梯度 $+\sigma w_{ij}$ 压低 $f_j$；若 $f_i \gg f_j$，则 $p_{ij} \to 0$，梯度自动衰减为零。

进一步求二阶偏导（利用 $\frac{d}{dz}\frac{1}{1+e^z} = -\frac{e^z}{(1+e^z)^2} = -p(1-p)$）：

$$\frac{\partial^2 \ell_{ij}}{\partial f_i^2} = -\sigma w_{ij} \cdot \big(-\sigma p_{ij}(1 - p_{ij})\big) = \sigma^2 w_{ij} p_{ij}(1 - p_{ij}) > 0$$

$$\frac{\partial^2 \ell_{ij}}{\partial f_j^2} = \sigma^2 w_{ij} p_{ij}(1 - p_{ij}) > 0$$

对所有包含样本 $i$ 的配对求和，即得到程序 $P_i$ 的总一阶梯度 $G_i$ 与对角二阶海森 $H_i$：

$$G_i = \sum_{j:\, s_i > s_j} (-\sigma w_{ij} p_{ij}) + \sum_{k:\, s_k > s_i} (+\sigma w_{ki} p_{ki}), \qquad H_i = \sum_{j:\, s_j \neq s_i} \sigma^2 w_{ij} p_{ij}(1 - p_{ij})$$

由于 $f_\theta(P_i) = \sum_{b \in \mathcal{B}(P_i)} g_\theta(\mathbf{x}_b)$ 对每个 Block 线性可加，根据链式法则，**程序 $P_i$ 下的每一个 Block 特征样本 $\mathbf{x}_b$ 直接继承相同的 $(G_i, H_i)$**。XGBoost 据此按标准精确分裂增益公式生长新树：

$$\text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma$$

#### Step 4：探索-利用平衡（$\varepsilon$-Greedy Selection）

在每一轮演化搜索结束后，MetaSchedule 并非盲目全取 XGBoost 预测的前 $K$ 名（否则早期样本少时容易陷入模型偏差导致的局部死胡同），而是采用 **$\varepsilon$-greedy 策略**：
- 以 $(1 - \varepsilon) K$ 的配额选取当前代价模型打分最高的候选程序（**利用 / Exploitation**）；
- 以 $\varepsilon K$ 的配额从演化种群中均匀随机抽样（**探索 / Exploration**）。

这 $K$ 个候选（由 `num_trials_per_iter` 控制）随后交由多进程 Builder 并行编译并在目标硬件实测，得到的真实耗时写入 `./tune_tmp` 下的 JSON Database，立即触发下一轮 XGBoost 重训。

---

## 四、将自动调优算子无缝接入端到端模型（FashionMNIST MLP）

单算子自动调优完成后，如何让整个神经网络受益？MLC 的答案极具模块化美感：**`IRModule` 函数级原地替换**。

![FashionMNIST MLP 模型结构](/assets/images/e2e_fashionmnist_mlp_model.png)

回顾两层 FashionMNIST MLP 的混合模块 `MyModuleMixture`：
- 计算图入口 `@R.function def main` 负责串联三步：`linear0`（TensorIR 实现）→ `env.relu`（PyTorch 外部库）→ `env.linear`（PyTorch 外部库）；
- 参数通过 `relax.transform.BindParams("main", nd_params)` 绑定为常量；
- 图层与算子层通过统一的 **Destination-Passing Style（DPS）接口** `R.call_dps_packed("linear0", (x, w0, b0), out_shape)` 解耦。

![端到端模型自动程序优化流程](/assets/images/auto_prog_optim_optim_flow.png)

### 端到端自动调优的五步标准工作流

1. **提取单算子并规范化入口符号**：当前 `ms.tune_tir` 期望输入仅含单个 `main` 函数的 `IRModule`，因此通过 `with_attr` 抽离 `linear0`：
   ```python
   mod_linear = tvm.IRModule.from_expr(
       MyModuleMixture["linear0"].with_attr("global_symbol", "main")
   )
   ```
2. **调用 MetaSchedule 调优并编译最优 Trace**：
   ```python
   target = tvm.target.Target({"kind": "llvm", "num-cores": 1})
   database = ms.tune_tir(
       mod=mod_linear,
       target=target,
       max_trials_global=64,
       num_trials_per_iter=64,
       work_dir="./tune_tmp",
   )
   sch = ms.tir_integration.compile_tir(database, mod_linear, target)
   ```
3. **恢复符号名称并定位 `GlobalVar` 句柄**：将调优后 `sch.mod["main"]` 的 `"global_symbol"` 还原回 `"linear0"`，并在端到端模块中查出原函数指针 `gv`：
   ```python
   MyModuleWithParams2 = relax.transform.BindParams("main", nd_params)(MyModuleMixture)
   new_func = sch.mod["main"].with_attr("global_symbol", "linear0")
   gv = MyModuleWithParams2.get_global_var("linear0")
   ```
4. **原地替换函数实现**：调用 `MyModuleWithParams2.update_func(gv, new_func)`，无需改动 `@R.function def main` 的任何一行代码。
5. **重新编译 Relax VM 并验证精度与提速**：使用 `tvm.compile` + `relax.VirtualMachine` 验证预测类别一致，并用 `vm.module.time_evaluator` 确认端到端延迟下降。

![通用 MLC 编译流程](/assets/images/mlc_process.png)

<div class="callout" markdown="1">

**架构本质总结**：无论是单算子手工 Schedule、MetaSchedule 自动调优，还是后续章节的计算图算子融合与外部库替换，在 MLC 眼中全部等价于 **`IRModule -> IRModule` 的纯函数式/模块化程序变换**。正是因为 Relax 图层与 TensorIR 算子层通过 `GlobalVar` 和 `call_dps_packed` 的清晰 ABI 隔离，我们才得以将任何自动化搜索器作为可插拔的编译器 Pass 嵌入端到端部署管线。

</div>

---

## 五、深度推导与自测思考题

{% details 深度推导 1：512×512 GEMM 的分块组合空间规模与硬件缓存行剪枝 %}

**问题**：
设矩阵乘 $C = A \times B$ 的规模为 $M = N = K = 512$（数据类型 `float32`，单元素 $4\text{ B}$）。
1. 若分别对 $i, j, k$ 三轴施加 4 级、4 级、2 级 `sample_perfect_tile`，仅分块组合空间 $|\mathcal{S}_{\text{tile}}|$ 有多大？
2. 若目标 CPU 的 L1 Cache Line 大小为 $64\text{ B}$、AVX2 SIMD 向量寄存器宽为 $256\text{ bit}$（即 $8$ 个 `float32`），如何利用硬件约束大幅压缩无效分块？

**完整推导**：
1. 注意 $512 = 2^9$（单质因子 $p_1 = 2$，指数 $e_1 = 9$）。由隔板法公式 $|\Omega_{\text{tile}}(2^e, n)| = \binom{e + n - 1}{n - 1}$：
   - $i$ 轴 4 级分块：$\binom{9 + 4 - 1}{4 - 1} = \binom{12}{3} = \frac{12 \times 11 \times 10}{6} = 220$；
   - $j$ 轴 4 级分块：$\binom{12}{3} = 220$；
   - $k$ 轴 2 级分块：$\binom{9 + 2 - 1}{2 - 1} = \binom{10}{1} = 10$；
   - 三轴联合分块空间规模：
     $$|\mathcal{S}_{\text{tile}}| = 220 \times 220 \times 10 = 484{,}000$$
   若再乘上 `max_unroll_step`（4 选 1）、`compute_location`（~6 选 1）与缓存读取位置决策，轻松超过 $10^7$。
2. **硬件感知剪枝**：
   - 最内层向量化维度 $j_{\text{vec}}$ 若不是 $8$（AVX2）或 $16$（一个 $64\text{ B}$ Cache Line）的整数倍，会导致非对齐访存或 SIMD 通道浪费；强约束 $j_{\text{vec}} \in \{8, 16\}$（即指数 $a_{j,4} \in \{3, 4\}$）可直接把 $j$ 轴剩余 3 级的分配空间从 $220$ 骤降至 $\binom{6+2}{2} + \binom{5+2}{2} = 28 + 21 = 49$（剪枝率 $77.7\%$）；
   - 寄存器微核约束：x86-64 AVX2 仅拥有 $16$ 个 `ymm` 向量寄存器，累加器矩阵 $i_{\text{reg}} \times (j_{\text{reg}} / 8)$ 必须留出寄存器给 $A, B$ 广播加载（通常满足 $i_{\text{reg}} \cdot (j_{\text{reg}}/8) \le 12$），从而剔除所有会触发 Register Spill（寄存器溢出到栈内存）的巨大内层分块。这正是 MetaSchedule 中 `max_innermost_factor` 与 Postprocessor 剪枝背后的微架构原理。

{% enddetails %}

{% details 深度推导 2：为什么 Trace 必须记录 ExprRV + decisions，而不能直接硬编码整数？ %}

**问题**：
在 `stochastic_schedule_mm` 中，`j_factors = sch.sample_perfect_tile(j, n=2)` 返回符号变量 `ExprRV`，并在 `sch.trace` 中将指令 `split(j, factors=v0, v1)` 与 `decisions={sample_perfect_tile: [8, 16]}` 分开记录。如果改成直接调用 Python `random.choice` 生成整数 `8, 16` 并调用 `sch.split(j, factors=[8, 16])`，会对 MetaSchedule 造成什么根本性障碍？

**解析**：
1. **搜索空间语义丢失**：若用 Python 原生随机数生成字面量 `8, 16`，Trace 中只会留下一条确定性指令 `split(j, factors=[8, 16])`。编译器不再知道 `8, 16` 是一组“受乘积等于 $128$ 约束的可调随机变量”，因此 `MutateTileSize` 根本无法识别哪些整数可以被变异、以及变异时必须维持什么不变式（如 $\prod f_m = N$）。
2. **失去增量重放与跨进程序列化能力**：MetaSchedule 的并行编译与分布式 RPC 调优依赖将 `Trace` 序列化为轻量 JSON 存入 Database。将指令骨架 $\mathcal{I}$ 与决策表 $\mathcal{D}$ 分离后，演化搜索只需拷贝并局部修改极小的决策表 $\mathcal{D} \to \mathcal{D}'$，即可在 C++ 层以微秒级速度重放生成新 `IRModule`，无需反复回调 Python 解释器重新执行整个调度脚本。
3. **无法表达跨指令相关性**：若后续某条指令（如 `split` 另一个辅助缓存块）需要复用同一个随机因子 `v1`，`ExprRV` 可以把这一耦合关系显式保存在 DAG 依赖中，确保变异 `v1` 时所有关联指令同步一致更新，避免产生维度不匹配的非法 IR。

{% enddetails %}

{% details 深度推导 3：XGBoost Pairwise Ranking Loss 中对权重 $w_{ij}$ 的关键作用 %}

**问题**：
假设在某次调优的实测集合中，共有 4 个候选程序的硬件延迟如下：
$$y_1 = 0.10\text{ ms},\quad y_2 = 0.12\text{ ms},\quad y_3 = 10.0\text{ ms},\quad y_4 = 12.0\text{ ms}$$
如果 Pairwise Ranking Loss 对所有有序对均采用等权重 $w_{ij} = 1$，与采用归一化吞吐差权重 $w_{ij} = |s_i - s_j|$（其中 $s_i = \frac{\min_k y_k}{y_i}$）相比，二者对 $(P_1, P_2)$ 和 $(P_3, P_4)$ 这两对样本的梯度贡献有何差异？

**完整推导**：
首先计算各样本的归一化吞吐标签 $s_i = \frac{0.10}{y_i}$：
- $s_1 = 1.000$
- $s_2 = 0.10 / 0.12 \approx 0.833$
- $s_3 = 0.10 / 10.0 = 0.010$
- $s_4 = 0.10 / 12.0 \approx 0.0083$

1. **等权重情形（$w_{ij} = 1$）**：
   $(P_1, P_2)$ 与 $(P_3, P_4)$ 的相对倍率完全相同（均为 $1.2\times$ 差距）。当模型初始打分接近时（$p_{12} \approx p_{34} \approx 0.5$），两对样本贡献的一阶梯度绝对值完全一致：
   $$|G_{12}| = |G_{34}| = 0.5\sigma$$
   在真实搜索空间中，劣质调度占据绝对多数（长尾分布），大量像 $(P_3, P_4)$ 这样毫无价值的“慢程序互比”会淹没梯度，导致树分裂被用来区分 $10\text{ ms}$ 和 $12\text{ ms}$，而牺牲了区分 $0.10\text{ ms}$ 和 $0.12\text{ ms}$ 顶部候选的精度。
2. **吞吐差加权情形（$w_{ij} = |s_i - s_j|$）**：
   - 顶部关键对权重：$w_{12} = |1.000 - 0.833| = 0.167$；
   - 底部劣质对权重：$w_{34} = |0.010 - 0.0083| = 0.0017$；
   - 梯度权重比高达：
     $$\frac{w_{12}}{w_{34}} = \frac{0.167}{0.0017} \approx 98.2\times$$
   由此可见，基于归一化吞吐（或 LambdaRank 的 $|\Delta \text{NDCG}_{ij}|$）的对权重天然将 GBDT 有限的树容量聚焦于**高吞吐头部区域（Top-K）的精细排序**，同时又能用接近 $1$ 的大权重（如 $w_{13} = 0.990$）迅速把劣质区域与头部区域 cleanly 劈开，这正是 MetaSchedule 仅需几十到几百次实测就能逼近最优内核的关键数学保障。

{% enddetails %}
