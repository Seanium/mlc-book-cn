将前沿 AI 模型高效部署到异构硬件与多样化生产环境，本质上要破解 **$M$ 种模型架构 × $H$ 种硬件后端** 的组合爆炸难题。面对最小化运行时依赖、扩展模型算子覆盖面、压榨新兴硬件原语算力、压低内存占用与向大规模集群扩展等多重工程目标，单纯依靠手工编写算子库已难以为继。**机器学习编译（Machine Learning Compilation，MLC）** 通过融合**分层编程抽象（IR）**、**学习驱动的自动程序搜索**、**编译期图/循环优化**与**轻量级算子库运行时**，在开发灵活度与硬件极限性能之间架起了系统化桥梁。

本「交互精学版」对应 [MLC 公开课（MLC Course）](https://mlc.ai/summer22) 完整体系，在零遗漏覆盖原版全部 7 大主题（共 11 篇正课与实践专题）的基础上，为每一章补充了硬件微架构映射分析、公式推导展开与交互实验模块。在正式进入第 1 章之前，我们先通过端到端编译栈全景与 TensorIR 交互实验室，建立对 MLC 核心工作流的直觉认知。

## 端到端 MLC 编译栈全景

现代机器学习编译器（以 TVM Unity / Relax + TensorIR 为代表）的核心设计哲学在于**分层解耦、跨层协同**：高层负责跨算子的张量流与内存生命周期规划，底层负责单算子在多级存储与并行单元上的精确调度，同时允许无缝回退至高度优化的硬件厂商算子库（如 cuBLAS、CUTLASS、oneDNN）。

```text
  上游 ML 框架 (PyTorch FX / ONNX / TensorFlow)
                       │  前端图捕获 & BlockBuilder 转换 (Ch 5)
                       ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  L1: 计算图层 — Relax IRModule & DataflowBlock (Ch 3 / Ch 7)  │
 │      • 显式数据流依赖、纯函数块 (DataflowBlock)               │
 │      • 模式匹配算子融合、常量折叠、死代码消除、内存复用规划      │
 └──────────────┬──────────────────────────────┬───────────────┘
                │ call_tir (Lowering)          │ call_dps_packed
                ▼                              ▼
 ┌─────────────────────────────────┐  ┌────────────────────────┐
 │  L2: 张量程序层 — TensorIR       │  │  外部优化算子库运行时   │
 │      (Ch 2 / Ch 4 / Ch 6)       │  │  cuBLAS / CUTLASS /    │
 │  • Block / 空间轴 S / 规约轴 R   │  │  cuDNN / MKL / Packed  │
 │  • 等价循环调度 (Schedule)       │  └───────────┬────────────┘
 │  • MetaSchedule 随机搜索+代价模型 │              │
 └──────────────┬──────────────────┘              │
                │ LLVM / NVPTX / SPIR-V / C 代码生成
                ▼                                 ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  L3: 目标硬件与轻量运行时 (CPU AVX/NEON · GPU SIMT/TC · NPU) │
 └─────────────────────────────────────────────────────────────┘
```

下表系统对比了 MLC 编译栈中三个核心抽象层的表示实体、优化粒度与关键原语：

| 编译层级 | 核心表示（IR / 实体） | 关注的核心问题 | 典型优化变换与原语 | 对应课程章节 |
| :--- | :--- | :--- | :--- | :--- |
| **高层：计算图（Computational Graph / Relax）** | `IRModule`、`R.Function`、`R.dataflow()`（`DataflowBlock`）、`R.call_tir`、`R.call_dps_packed` | 算子间拓扑依赖、张量内存生命周期与复用、算子级融合边界、前端模型导入与外部库混合调度 | 子图模式匹配（Pattern Matching）、算子融合（Operator Fusion）、死代码消除（DCE）、常量折叠、权重预打包 | [Ch 1](./introduction/)、[Ch 3.1](./end-to-end/)、[Ch 3.2](./e2e-assignment/)、[Ch 5](./integration/)、[Ch 7](./graph-optimization/) |
| **中层：张量程序（TensorIR）** | `T.prim_func`、`T.block`、空间迭代轴 `S`、规约迭代轴 `R`、显式读写区（`reads`/`writes`）、`Schedule` 与 `Trace` | 单算子及融合算子内部的循环遍历顺序、Cache 局部性、SIMD 向量化、线程块/线程映射、片上内存复用与自动搜索空间构建 | `split`、`fuse`、`reorder`、`decompose_reduction`、`compute_at`、`cache_read`/`cache_write`、`parallel`、`vectorize`、`bind`、`tensorize`、MetaSchedule 随机采样 | [Ch 2.1](./tensor-program/)、[Ch 2.2](./tensor-case-study/)、[Ch 2.3](./tensorir-exercises/)、[Ch 4](./auto-program-optimization/)、[Ch 6.1](./gpu-part1/)、[Ch 6.2](./gpu-part2/) |
| **底层：目标硬件与运行时（Target Hardware & Runtime）** | LLVM IR、PTX / CUDA C、Metal / Vulkan、TVM PackedFunc 运行时、硬件微架构指令集 | 指令级并行、寄存器分配与溢出控制、L1/L2/Shared Memory 带宽饱和、Tensor Core 矩阵指令发射、极简跨平台部署体积 | 向量化指令（AVX2/AVX-512/NEON）、GPU Warp/CTA 协同搬运（Cooperative Fetching）、MMA/WMMA 张量核心指令、最小运行时封装 | [Ch 3.1](./end-to-end/)、[Ch 6.1](./gpu-part1/)、[Ch 6.2](./gpu-part2/) |

<div class="callout" markdown="1">
<strong>核心工程洞见</strong>：传统深度学习框架往往将“计算图表示”与“底层算子实现”割裂在两个完全不同的技术栈中（例如 Python 图框架 + 手写 C++/CUDA 内核），导致跨算子边界的优化难以穿透。MLC 将 **Relax 计算图函数**、**TensorIR 元张量函数**与**外部库调用**统一容纳在同一个 `IRModule` 中，使得编译器可以以统一的 IR 变换 Pass 贯通整个编译栈。
</div>

## 交互预演：TensorIR 等价变换如何带来 30× 提速？

在机器学习编译中，一个最令人着迷的现象是：**数学语义完全等价的同一个矩阵乘法，仅通过改变循环嵌套结构、数据访问步长与硬件执行映射，就能在不改动任何算法逻辑的前提下实现数十倍乃至上百倍的加速。**

下方交互实验室预演了第 2 章中经典矩阵乘 $C[i, j] = \sum_{k=0}^{N-1} A[i, k] \cdot B[k, j]$ 在 TensorIR `Schedule` 驱动下的四阶演进过程。请依次点击四个步骤，观察每一步施加的变换原语、生成的循环结构与延迟变化：

<div data-widget="mlc-schedule-sim"></div>

这四步变换背后对应的底层硬件微架构机制如下：

1. **朴素三层循环 `(i, j, k)`**：内层循环沿规约轴 `k` 推进。对于行主序（Row-Major）存储的矩阵 $B$，访问 $B[k, j]$ 时每步地址跳跃 $N \times 4\text{ bytes}$。当 $N=128$ 时步长为 $512\text{ B}$（8 条缓存行），每次访存几乎必然触发 L1 Cache Miss，且单条标量乘加无法利用 SIMD 流水线。
2. **`split` + `reorder` 循环分块重排**：将空间轴 `j` 拆分为 `(j0, j1)`（其中内块长度 $j_1 \in [0, 8)$），并把 `j1` 重排至规约轴 `k` 内部。此时最内层循环访问 $B[k, j_0 \cdot 8 + j_1]$ 的内存步长降至 **连续 4 字节**，一次 64 字节 Cache Line 加载即可喂满 16 个 `float32` 元素，大幅提升空间局部性，同时标量 $A[i, k]$ 在内层 8 次迭代中被直接驻留在寄存器中复用。
3. **`decompose_reduction` 初始化与累加分离**：将原先耦合在同一个 Block 内的 `C[i, j] = 0` 初始化分支与 `C[i, j] += ...` 规约累加拆成两个独立 Block，消除内层循环中的条件判断开销，为向量化与线程并行扫清数据依赖障碍。
4. **`parallel` + `vectorize` 并行与 SIMD 映射**：外层空间轴 `i` 各行之间无写冲突，通过 `sch.parallel(i)` 分发至多核 CPU 线程池；最内层长度为 8 的连续轴 `j1` 通过 `sch.vectorize(j1)` 映射为 256-bit AVX2（或双 128-bit NEON）单指令多数据（SIMD）FMA 指令，在寄存器级并行完成 8 路乘加。

{% details 深度推导：为什么组合部署必须依赖多层 IR？与矩阵乘 Cache Line 步长定量分析 %}
**思考问题 1：从工程复杂度角度，为什么不直接为所有模型和硬件手写内核？**

假设生产环境中有 $M$ 种神经网络算子/融合模式（如 Conv+Bias+ReLU、LayerNorm+Linear、FlashAttention 变体等）以及 $H$ 种目标硬件架构（x86 AVX-512、ARM NEON、NVIDIA Ampere/Hopper/Blackwell、Apple Metal、专用 NPU 等）：
- **端到端手写方案**的工程维护复杂度为 $\mathcal{O}(M \times H)$，且每次新增算子融合组合或新一代硬件原语时，都必须重写全部组合。
- **分层 IR 编译方案**引入中间表示（Relax + TensorIR）作为“窄腰（Narrow Waist）”，将复杂度解耦为 **前端导入 $\mathcal{O}(M)$ + 后端代码生成 $\mathcal{O}(H)$**，即总复杂度降至 $\mathcal{O}(M + H)$，同时允许通过自动搜索（MetaSchedule）将硬件微架构参数（分块大小、共享内存容量、向量宽度）自动适配到目标设备上。

**思考问题 2：定量计算 `split + reorder` 对矩阵 $B$ 缓存行命中率的改变**

以行主序 `float32`（每元素 $4\text{ B}$）、典型 CPU L1 Data Cache Line 大小 $L = 64\text{ B}$（可容纳 $16$ 个 `float32`）、矩阵尺寸 $N = 128$ 为例：
- **变换前 `(i, j, k)`**：最内层 `k` 每递增 $1$，$B[k, j]$ 的字节偏移增量 $\Delta \text{addr} = N \times 4 = 512\text{ B} = 8 L$。连续两次访问必然落在不同的缓存行中，若 L1 容量无法同时容纳整个 $B$ 矩阵（$128 \times 128 \times 4\text{ B} = 64\text{ KB}$，超过常见 32–48 KB L1D 容量），则在遍历 `k` 的过程中发生严重容量冲突，缓存行有效利用率仅 $4 / 64 = 6.25\%$。
- **变换后 `(i, j0, k, j1)`（$j_1 \in [0, 8)$）**：最内层 `j1` 每递增 $1$，$B[k, j_0 \cdot 8 + j_1]$ 的字节偏移增量 $\Delta \text{addr} = 4\text{ B}$。这 8 个连续元素占用 $32\text{ B}$，仅跨越最多 **1 条缓存行**（缓存行前半或后半），空间局部性提升 **8 倍**；同时内层循环的 $A[i, k]$ 被循环不变量外提至标量寄存器，访存次数同样降低 **8 倍**。
{% enddetails %}

## 全书 11 篇课程与实战学习路线图

全书共涵盖 7 章正课、2 篇专项习题/实战作业与 2 篇 GPU 硬件深度专题（合计 **11 篇内容**），按照从单算子抽象、整图端到端执行、自动调优搜索到硬件后端加速与全图优化的递进顺序编排：

| 章节 | 所属模块 | 章节标题 | 关键技术原语与核心收获 |
| :--- | :--- | :--- | :--- |
| **Ch 1** | 核心抽象与 TensorIR | [第 1 章：机器学习编译导论与核心抽象](./introduction/) | 理解 MLC 为什么需要区分开发期与部署期；掌握张量函数、计算图、IRModule 与程序变换四大基本要素 |
| **Ch 2.1** | 核心抽象与 TensorIR | [第 2 章（上）：张量程序抽象（TensorIR）基础概念](./tensor-program/) | 深入解剖 TensorIR 的构成：`T.prim_func`、`T.block`、空间轴 `S` 与规约轴 `R`、显式读写区域与数据块映射 |
| **Ch 2.2** | 核心抽象与 TensorIR | [第 2 章（中）：TensorIR 循环变换、Schedule 与矩阵乘实战剖析](./tensor-case-study/) | 从零手写 TVMScript 并用 `Schedule` 逐步加速 `mm_relu`；吃透 `split`/`reorder`/`decompose_reduction`/`compute_at`/`parallel`/`vectorize` |
| **Ch 2.3** | 核心抽象与 TensorIR | [第 2 章（下）：TensorIR 专项习题与完整解答剖析](./tensorir-exercises/) | 通过广播加法、二维卷积（Conv2D）手写 TensorIR 与 Schedule 并行优化习题，检验对迭代轴与读写区域边界的掌控力 |
| **Ch 3.1** | 端到端执行与自动调优 | [第 3 章（上）：端到端模型执行与 Relax IRModule 跨层抽象](./end-to-end/) | 掌握 Relax 计算图表示、纯函数 `DataflowBlock`、通过 `call_tir` 调用 TensorIR 以及通过 `call_dps_packed` 桥接外部算子库 |
| **Ch 3.2** | 端到端执行与自动调优 | [第 3 章（下）：端到端模型编译实战作业精解](./e2e-assignment/) | 亲手编译 FashionMNIST MLP 模型：实现权重常量绑定、将低效算子替换为外部库/手调 TensorIR 并进行端到端性能评测 |
| **Ch 4** | 端到端执行与自动调优 | [第 4 章：自动程序优化——随机调度变换与 MetaSchedule 搜索](./auto-program-optimization/) | 将手工调度升级为随机调度程序（`sample_categorical`），理解搜索空间、Trace 演化、XGBoost 代价模型与端到端自动调优 |
| **Ch 5** | 框架集成、GPU 与图优化 | [第 5 章：与机器学习框架集成（PyTorch FX / ONNX / 外部算子库）](./integration/) | 学习如何通过 PyTorch FX 追踪捕获前端模型、利用 `BlockBuilder` 翻译为 Relax IR，并灵活集成外部算子库实现混合执行 |
| **Ch 6.1** | 框架集成、GPU 与图优化 | [第 6 章（上）：GPU 架构映射、线程绑定与向量化访存](./gpu-part1/) | 建立 GPU SIMT 线程层级（Grid / Block / Thread）与 TensorIR `bind` 的精确映射，实战向量加法、窗口求和与初阶矩阵乘 |
| **Ch 6.2** | 框架集成、GPU 与图优化 | [第 6 章（下）：Shared Memory 分块、Cooperative Fetching 与张量核心](./gpu-part2/) | 掌握 `cache_read`/`cache_write`、线程块协作搬运（Cooperative Fetching）、虚拟线程/寄存器分块以及 Tensorize 专用硬件指令映射 |
| **Ch 7** | 框架集成、GPU 与图优化 | [第 7 章：计算图优化——模式匹配、算子融合与内存复用](./graph-optimization/) | 在 `DataflowBlock` 上编写模式匹配与重写 Pass，理解 DAG 算子融合规则、死代码消除（DCE）与编译期内存复用规划 |

{% details 自测思考题：在端到端模型部署中，什么时候该用 TensorIR 自动编译，什么时候该用外部算子库？ %}
**参考思路与工程权衡**：

在实际 MLC 系统中，**代码生成（TensorIR + MetaSchedule）与外部厂商算子库（cuBLAS / cuDNN / CUTLASS / oneDNN）并非非此即彼，而是互补共生**：

1. **优先调用外部算子库（`call_dps_packed`）的场景**：对于标准形态、大规模计算密集型核心算子（如标准 FP16/BF16 GEMM、标准大尺寸 Conv2D），硬件厂商往往利用未公开微架构指令、汇编级指令排布（SASS 调度）和极致双缓冲流水线压榨出了接近理论峰值的算力。在 Relax 中通过算子卸载（BYOC / Library Dispatch）直接调用它们，可大幅缩短编译调优时间并获得极高基线性能。
2. **必须依赖 TensorIR 编译生成与融合（`call_tir`）的场景**：
   - **长尾与自定义算子**：新兴模型结构（如非标准注意力掩码、自定义量化反量化核、特殊激活函数）在厂商库中并无现成实现。
   - **跨算子融合（Operator Fusion）**：当多个内存受限（Memory-Bound）算子（例如 `BiasAdd + LayerNorm + GELU + ResidualAdd` 或 `MatMul + Epilogue`）串联时，逐个调用外部库会导致中间结果反复写回与读取全局显存（HBM/DRAM）。借助 Relax 图级融合 + TensorIR 联合调度，可将中间结果完全驻留在寄存器或 Shared Memory 中消化，从根源上消除显存带宽瓶颈。
   - **极致轻量部署与异构边缘硬件**：在移动端、WebGPU 或新兴边缘加速器上，引入庞大第三方算子库会带来不可接受的二进制体积与依赖冲突，此时轻量级 TVM Runtime 配合编译生成的静态内核成为最优解。

这一混合架构思想将在第 3 章（Relax 跨层抽象）与第 5 章（框架与外部库集成）中通过完整代码落地。
{% enddetails %}

准备好后，请点击下方进入 [第 1 章：机器学习编译导论与核心抽象](./introduction/)，从机器学习编译的第一性原理出发，正式开启学习之旅。
