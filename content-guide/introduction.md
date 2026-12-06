机器学习模型在研究框架中跑通，距离在云端集群、车载计算平台、移动端乃至微瓦级 IoT 芯片上高效运行之间，横亘着巨大的系统鸿沟。本章建立全书的第一性原理视角：**机器学习编译（MLC）**并非神秘的黑盒魔法，而是围绕**张量（Tensor）**与**张量函数（Tensor Function）**，在不同**抽象（Abstraction）**层次上实施等价**变换（Transformation）**与系统组装的工程方法论。

## 从模型开发到生产落地：部署鸿沟的本质

现代 AI 应用覆盖云端推荐系统、自动驾驶车载 GPU/ASIC、手机端视觉应用以及内置 NPU 的微型 IoT 传感器。即便在同一类部署场景（例如云端）内，底层执行环境仍高度碎片化：CPU 架构涵盖 x86 与 ARM，操作系统、容器运行时、基础数学库版本以及专用加速器（GPU、TPU、各类 NPU）千差万别。此外，需求本身也在从单一的**推理（Inference）**扩展到**端侧本地训练（On-Device Training，保护用户隐私）**与**多节点分布式训练（Distributed Training）**，再加上研究界不断涌现的非标准自定义算子，使得部署复杂度呈组合爆炸态势。

![机器学习部署中的鸿沟。](/assets/images/intro-gap.png)

如果把上游的“建模生态”记为集合 $\mathcal{M}$（PyTorch、TensorFlow、JAX 及各种自定义模型结构与训练/推理模式），把下游的“硬件与运行时生态”记为集合 $\mathcal{H}$（x86/ARM CPU、NVIDIA/AMD/Apple GPU、移动端 DSP/NPU、WebGPU、MCU 等），那么直接为每一组 `(模型/算子, 硬件后端)` 编写手工实现，将面临 $|\mathcal{M}| \times |\mathcal{H}|$ 的工程维护爆炸：

```text
  无统一中间层（M × N 耦合）                 引入 MLC 中间抽象层（M + N 解耦）
  ┌─────────┐       ┌─────────┐            ┌─────────┐                 ┌─────────┐
  │ PyTorch │──┐ ┌──│ NVIDIA  │            │ PyTorch │──┐           ┌──│ NVIDIA  │
  ├─────────┤  ├─┼──┼─────────┤            ├─────────┤  │  统一 IR  │  ├─────────┤
  │   JAX   │──┼─┼──│ ARM CPU │    ===>    │   JAX   │──┼─► Relax  ─┼─►│ ARM CPU │
  ├─────────┤  ├─┼──┼─────────┤            ├─────────┤  │  TensorIR │  ├─────────┤
  │  ONNX   │──┘ └──│ Mobile  │            │  ONNX   │──┘           └──│ Mobile  │
  └─────────┘       └─────────┘            └─────────┘                 └─────────┘
      每新增 1 个框架或硬件                     前端解析 + 后端生成解耦
      都需要重写另一侧全部适配                  公共图优化/调度变换全平台复用
```

<div class="callout" markdown="1">
<strong>核心工程洞察：</strong>MLC 的架构价值在于通过分层的中间表示（Intermediate Representation, IR），将 $O(|\mathcal{M}| \times |\mathcal{H}|)$ 的重复移植成本压缩为 $O(|\mathcal{M}| + |\mathcal{H}|)$，同时把算子融合、循环分块、内存规划等共性优化沉淀在 IR 变换层，供所有前端框架与后端硬件共享。
</div>

## 什么是机器学习编译：开发形态 vs 部署形态

**机器学习编译（MLC）**定义为：**将机器学习执行过程从开发形态（Development Form）转换并优化为部署形态（Deployment Form）的过程。**

![开发形态与部署形态。](/assets/images/dev-deploy-form.png)

下表从系统实现视角精确对比这两种形态的差异：

| 对比维度 | 开发形态（Development Form） | 部署形态（Deployment Form） |
| :--- | :--- | :--- |
| **典型组成** | PyTorch / TensorFlow / JAX 模型定义脚本 + 参数权重 | 针对每步计算生成的代码或库调用 + 内存/资源管理例程 + 宿主语言接口（如 Android Java API、C++ Runtime、WebAssembly） |
| **执行重心** | 交互式调试、自动微分、动态构图、快速实验迭代 | 低延迟、高吞吐、确定性内存峰值、最小化二进制依赖 |
| **依赖体积** | 依赖完整训练框架与庞大算子集合（通常数百 MB 至数 GB） | 仅打包当前模型实际用到的算子与极简运行时（可小至数百 KB～数 MB） |
| **内存管理** | 依赖框架动态内存池即时分配与垃圾回收 | 往往在编译期完成静态内存生命周期分析与缓冲区复用规划 |
| **硬件适配** | 高度依赖框架内置的通用算子分发层 | 直接映射目标平台的原生加速库（cuBLAS/cuDNN/oneDNN）或原生硬件指令（TensorCore/AVX-512/NEON） |

### MLC 的三大核心目标与工程权衡

MLC 并非追求单一指标，而是围绕以下三个相互交织的核心目标进行多目标权衡：

1. **集成与依赖最小化（Integration and Dependency Minimization）**
   部署本质上是按需组装（Assembling）。例如，为 Android 相机应用集成花卉图像分类模型时，只需打包视觉前向计算所需算子，而完全不需要把 NLP 词嵌入查表（Embedding Lookup）等无关代码打进安装包。剔除冗余依赖能够直接缩小二进制体积、加快冷启动速度，并拓展模型可触达的受限硬件平台范围。
2. **利用硬件原生加速（Leveraging Hardware Native Acceleration）**
   现代处理器内置了大量专为矩阵/张量运算设计的硬件加速单元与指令集。MLC 可经由两条路径释放硬件算力：
   - **算子库路由（Library Dispatch）**：将计算子图直接映射为对高度调优的厂商原生库（如 NVIDIA cuBLAS/cuDNN/CUTLASS、Intel oneDNN、Apple Accelerate）的函数调用；
   - **原生指令代码生成（Native Codegen）**：直接生成利用专用硬件指令的机器码或 GPU Kernel，例如 NVIDIA GPU 的 TensorCore（WMMA / MMA / WGMMA / tcgen05）、x86 AVX-512 VNNI、ARM NEON / SME 指令。
3. **广义优化（Optimization in General）**
   数学上完全等价的模型计算，在底层硬件上可能存在 $10\times \sim 100\times$ 的性能与内存差距。MLC 通过算子融合、循环重排与分块、数据布局变换、内存复用等手段，持续逼近目标硬件的算力峰值或带宽上限（Roofline 边界）。

<div class="callout" markdown="1">
<strong>注意三大目标的协同性：</strong>这三者之间没有非此即彼的硬边界——集成裁剪减少了指令缓存压力，硬件加速和算子融合共同属于广义优化。同时，MLC 也绝不是一个“一劳永逸”的静态黑盒，而是需要<strong>硬件开发者</strong>（提供新硬件原语）、<strong>ML 工程师</strong>（沉淀系统优化）与<strong>ML 科学家</strong>（探索新型模型结构）持续协作演进的开放生态。
</div>

## 深度专题：MLC vs 传统编译器（LLVM / GCC）

虽然 MLC 借用了“编译（Compilation）”这一概念，并且底层经常复用 LLVM 等传统编译器基础设施，但 MLC 与 GCC/Clang/LLVM 这类传统通用编译器在抽象层次、语义信息、优化手段与输出形式上存在本质差异。

一个极易被忽略的事实是：**MLC 并不必然包含代码生成（Code Generation）**。如果目标部署形态完全由预定义的高性能库函数构成，MLC 可以只做图级改写与库调用翻译，根本不生成新的汇编或 GPU Kernel；而在需要融合自定义算子或适配缺乏成熟算子库的新硬件时，MLC 才会深入代码生成。

### 传统编译器与 MLC 的系统级对比矩阵

| 维度 | 传统编译器（GCC / Clang / LLVM） | 机器学习编译器（TVM / Relax / XLA / TorchInductor） |
| :--- | :--- | :--- |
| **前端输入** | C / C++ / Rust 等通用命令式源代码（富含指针、分支、任意副作用） | 计算图与张量程序（PyTorch/JAX/ONNX），具有高度规则的多维数组与代数语义 |
| **核心数据与控制流** | 标量变量、一维线性内存指针、任意控制流图（CFG）与 SSA 值 | 高维张量（Shape / Dtype / Layout 已知或符号化）、规则嵌套循环与规约轴 |
| **是否必须 Codegen** | 是，最终必须将 IR 降级为目标 ISA 机器指令 | **否**，可纯做库调用分发（Library Dispatch），也可与 Codegen 混合使用 |
| **主要优化对象** | 公共子表达式消除、死代码删除、标量循环不变量外提、寄存器分配、指令选择 | **图级**算子融合/布局重排/静态内存复用 + **算子级**多级分块/缓存搬运/线程绑定/张量化（Tensorize） |
| **优化决策机制** | 以静态启发式规则（Heuristic Pass Pipeline）为主，如 `-O2`/`-O3` | 规则 Pass + **搜索式自动调优**（调度空间采样 + 代价模型 + 硬件实测反馈） |
| **与传统编译器的关系** | 面向通用标量/短向量 ISA 的底层代码生成引擎 | 处于传统编译器**之上**的高层领域专用编译器，底端常调用 LLVM / NVCC 完成最终机器码发射 |

### 为什么 `gcc -O3` / `clang -O3` 无法替代 MLC？

即便把一个神经网络写成纯 C++ 循环交给 `clang -O3`，其性能往往仍落后于专业库或 MLC 生成的代码一个数量级以上，根源在于四点语义缺失：

1. **指针别名（Pointer Aliasing）阻碍激进变换**：C/C++ 指针在编译期难以证明互不重叠，传统编译器无法安全地对多重嵌套循环做大跨度重排（Reorder）或循环分块（Tiling）。而 MLC 的张量程序显式声明了每个计算块的读写区域（Read/Write Region），天然保证数据依赖可静态分析。
2. **缺乏高维张量与硬件矩阵原语的语义桥梁**：传统自动向量化器主要针对一维短 SIMD（如 SSE/AVX 的 4～16 元素向量），很难自动把三层嵌套的标量乘加循环重写为满足严苛数据布局约束的二维矩阵指令（如 GPU TensorCore 的 $16\times 16\times 16$ MMA 指令或 Shared Memory 协作搬运流水线）。
3. **跨算子内存局部性不可见**：当模型由一个个独立函数调用（如 `gemm()` 后接 `relu()`）构成时，传统编译器受限于函数边界与动态内存分配，无法消除两者之间写回主存/HBM 再重新读出的中间张量。
4. **硬件微架构参数空间过于庞大**：最优分块因子（Tile Size）、展开步长（Unroll Factor）、线程块映射（Block/Thread Binding）高度依赖具体芯片的 L1/L2/Shared Memory 容量与寄存器文件上限，无法靠几条静态启发式 `if-else` 规则覆盖全部形状与架构，必须依赖 MLC 的可编程调度空间与自动搜索。

### 编译流水线架构对照

```text
【传统编译流水线】
  C / C++ 源码 ──► 前端 AST ──► LLVM IR (标量 SSA) ──► 标量/向量优化 Pass ──► 目标机器码 (x86/ARM)

【MLC 混合编译流水线（含跨层协同）】
  PyTorch / JAX / ONNX (开发形态)
        │
        ▼  前端导入与构图
  计算图 IR (如 Relax：算子融合、布局变换、静态内存规划)
        ├──────────────────────────────┐
        ▼  路径 A：代码生成（Codegen）   ▼  路径 B：原生库路由（Library Dispatch）
  张量程序 IR (如 TensorIR)            外部高性能算子库 (cuBLAS / cuDNN / CUTLASS)
   └─► split/reorder/cache/tensorize           │
   └─► 自动调优搜索（MetaSchedule）              │
        │                                      │
        ▼  下沉至底层编译器                      │
  LLVM IR / CUDA C / PTX / Metal               │
        └──────────────┬───────────────────────┘
                       ▼  统一运行时组装（Runtime Packaging）
            部署形态（轻量二进制 + 内存管理例程 + C++/Java/Python/JS API）
```

## 为什么要学习机器学习编译：三类角色的价值视角

MLC 既是一套方法论，也是正在深度融入主流框架（如 PyTorch `torch.compile`、JAX/XLA、TVM Unity、TensorRT）的底层基础设施。不同背景的从业者都能从中获得直接的工程杠杆：

| 角色 | 面临的典型痛点 | 学习 MLC 带来的核心能力 |
| :--- | :--- | :--- |
| **机器学习工程师（ML Engineer）** | 模型上线延迟不达标、显存/内存爆表；单点手工调优难以推广到新模型 | 掌握系统化优化方法论，能够将单个算子的调优经验泛化为端到端（End-to-End）可复用的编译部署流水线 |
| **机器学习科学家（ML Scientist）** | 引入非标准注意力/新算子后性能骤降；模型在非主流硬件上跑不起来；不理解框架内部瓶颈 | 穿透框架黑盒，理解算子映射、内存带宽与硬件执行机理，能够诊断“为什么慢”并在建模阶段实现算法-硬件协同设计 |
| **硬件提供方（Hardware Provider）** | 每推出一代新芯片/新加速器，手写并维护上千个算子的软件栈成本极高，难以追赶新模型迭代 | 构建面向新硬件的通用 ML 软件栈，通过编译器抽象与自动优化工具大幅降低人工适配与算子维护成本 |

除此之外，MLC 带来了一种难得的端到端通透感：从顶层神经网络计算图一路下钻到循环调度、缓存层次与裸机指令，每一纳秒的耗时和每一字节的访存都变得清晰可见、可解释、可优化。

## 机器学习编译的核心要素：张量与张量函数

让我们以原文中的**两层神经网络分类模型**为锚点，精确拆解 MLC 的两大核心要素。

![机器学习编译的核心要素。](/assets/images/mlc-elements.png)

给定一幅输入图像，模型按以下步骤完成前向推理：
1. 将图像像素展平为一维向量 $x \in \mathbb{R}^{1 \times D}$（例如 $28\times 28$ 图像展平后 $D = 784$）；
2. 通过第一层线性变换（权重 $W_1 \in \mathbb{R}^{D \times 200}$，偏置 $b_1 \in \mathbb{R}^{200}$）投影到 200 维空间，并经过 `relu` 激活函数；
3. 通过第二层线性变换（权重 $W_2 \in \mathbb{R}^{200 \times 10}$，偏置 $b_2 \in \mathbb{R}^{10}$）输出长度为 10 的类别得分向量：

$$
z = x W_1 + b_1 \in \mathbb{R}^{1 \times 200}, \qquad h = \operatorname{ReLU}(z) = \max(z, 0) \in \mathbb{R}^{1 \times 200}, \qquad y = h W_2 + b_2 \in \mathbb{R}^{1 \times 10}
$$

整个执行过程可完全归结为两个基本概念：
- **张量（Tensor）**：承载输入、输出、模型权重与所有中间结果的多维数组（具有形状 `shape`、数据类型 `dtype` 与内存排布 `layout`）。
- **张量函数（Tensor Function）**：接收若干输入张量、产出若干输出张量的计算映射。神经网络学到的“知识”即编码在权重张量与张量函数序列之中。**关键特性在于可组合性（Composability）**：单个算子（如 `relu`）、局部融合子图（如 `linear_relu`），乃至整个端到端神经网络模型本身，在语义上都可以统一视为一个张量函数。

### 从开发态到部署态的张量函数变换实例

![将机器学习编译过程表示为张量函数变换的示例。](/assets/images/mlc-elem-transform.png)

观察上图左右两侧的变换过程，可以看到 MLC 最具代表性的两类核心操作同时发生：

1. **图级变换（算子融合 Operator Fusion）**：将原本串行执行的两个张量函数 `linear` 与 `relu` 折叠为单一的张量函数 `linear_relu`。
2. **算子级落地（具体实现 Concrete Implementation）**：为融合后的 `linear_relu` 给出显式的底层循环嵌套实现（在真实生产环境中，该循环还会进一步施加循环分块、并行化、向量化或张量化等优化）。

#### 定量透视：为什么把 `linear` 和 `relu` 融合成 `linear_relu`？

设批大小为 $B$，输入维度为 $D$，隐藏层宽度为 $H=200$，数据类型为 FP32（每元素 4 字节）：

- **未融合执行（`linear` $\to$ 写回主存 $\to$ `relu`）**：
  - `linear` 计算完每个 $z_{b,j} = \sum_{k=0}^{D-1} x_{b,k} W_{1,k,j} + b_{1,j}$ 后，必须把大小为 $B \times H \times 4\text{ B}$ 的中间张量 $z$ 完整写回片外主存（DRAM/HBM）；
  - 随后 `relu` 启动，再次从主存读取 $B \times H \times 4\text{ B}$ 的 $z$，执行逐元素 $\max(z_{b,j}, 0)$ 后，把同样大小的 $h$ 写回主存。
  - **仅中间张量 $z$ 就额外产生了 $2 \times B \times H \times 4 = 8BH$ 字节的无效片外访存**，且额外占用 $4BH$ 字节的中间内存空间；同时 `relu` 单独启动还会引入额外的 Kernel Launch 开销（在 GPU 上尤为显著），而 `relu` 本身的算术强度极低（每读写 8 字节仅执行 1 次比较操作，$\text{AI} = 0.125\text{ Ops/Byte}$），完全受限于内存带宽。
- **融合执行（`linear_relu`）**：
  - 当内层归约循环算出累加结果 $z_{b,j}$ 时，该标量正位于 **CPU/GPU 的片上寄存器**中；
  - 直接在寄存器内执行一次 `max(acc, 0.0f)` 后一次性写回 $h_{b,j}$，彻底消除了 $z$ 的片外读写（节省 $8BH$ 字节流量）和 $z$ 的内存分配（节省 $4BH$ 字节峰值内存）。

无论是手工编写融合算子，还是由编译器自动识别并生成，MLC 的本质都是完成图中“从左到右”的等价变换。

## 核心设计框架：抽象（Abstraction）× 变换（Transformation）矩阵

仔细审视 `linear_relu`，会发现它既可以表现为计算图里的一个节点方框，也可以表现为一段嵌套 `for` 循环，甚至可以表现为一段 LLVM IR 或 CUDA PTX 汇编。

![抽象与实现。](/assets/images/mlc-abstraction-impl.png)

### 抽象与实现的相对性（What vs How）

**抽象（Abstraction）**刻画“做什么（What）”，显式保留当前层级关心的结构信息，同时隐藏底层细节；**实现（Implementation）**刻画“怎么做（How）”，将抽象承诺的语义落地为具体的执行机制。

二者并非绝对二分，而是**层级相对（Hierarchical & Relative）**的：

```text
层级 1：计算图节点 linear_relu(X, W, b)        ──► 相对于循环嵌套，它是「抽象」（只说做什么）
              │ Lowering / Implementation
              ▼
层级 2：张量程序循环嵌套 (TensorIR for-loops)   ──► 相对于图节点，它是「实现」；
              │                                    但相对于解释器/汇编，它又是「抽象」
              ▼ Codegen / Interpret
层级 3：LLVM IR / CUDA C / PTX                 ──► 相对于 TensorIR，它是「实现」；
              │                                    相对于晶体管微操作，它仍是「抽象」
              ▼ Backend Assemble
层级 4：目标机器码 (x86 AVX / GPU SASS)        ──► 物理硬件的最终执行形态
```

同一段 `linear_relu` 抽象可以有多种等价实现（例如不同的循环遍历顺序、是否分块、调用 cuBLAS 还是自生成 TensorIR Kernel）；而同一段 `for` 循环抽象既可以交给 Python 解释器逐行执行，也可以经由 LLVM 编译为原生机器码。

### MLC 的「抽象 × 变换」全景设计矩阵

MLC 归根结底是在**同一抽象层内部**以及**不同抽象层之间**对张量函数进行变换与组装的过程。下表构建了贯穿全书的 **Abstraction × Transformation 设计矩阵**，帮你在一开始就掌握整个 MLC 系统的架构地图：

| 抽象层级（Abstraction） | 核心表达对象（暴露的 What） | 同层等价变换（Intra-Abstraction Transformation） | 跨层下沉/映射（Cross-Abstraction Lowering） | 本书对应章节 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 计算图抽象**<br>（Computational Graph / Relax IR） | 张量函数之间的数据流依赖、形状/类型约束、跨算子边界 | 算子融合（如 `linear`+`relu`→`linear_relu`）、常量折叠、死代码消除、数据布局全局重排、静态内存规划 | 将图节点下沉（Lower）为 TensorIR 原语函数，或模式匹配并分发至外部算子库（`call_dps_packed`） | 第 3 章、第 5 章、第 7 章 |
| **2. 张量程序抽象**<br>（Tensor Program / TensorIR） | 多维循环嵌套、空间轴/规约轴（S/R）、计算块（Block）与 Buffer 读写区域 | 循环切分（`split`）、重排（`reorder`）、融合（`fuse`）、归约分解（`decompose_reduction`）、并行/向量化、缓存读写（`cache_read/write`）、线程绑定、张量化（`tensorize`） | 将调优后的 TensorIR 编译降级为 LLVM IR、CUDA C、Metal 或 WebGPU 着色器代码 | 第 2 章、第 4 章、第 6 章 |
| **3. 外部算子库与运行时抽象**<br>（Library Calls / PackedFunc） | 预编译高性能算子接口（cuBLAS / cuDNN / CUTLASS / oneDNN）与统一类型擦除调用约定 | 算子子图替换（BYOC / Bring Your Own Codegen）、参数布局预打包、多后端动态派发 | 链接并直接调用厂商二进制库函数与平台 Runtime API | 第 3 章、第 5 章 |
| **4. 底层代码与硬件抽象**<br>（LLVM IR / PTX / Metal / ISA） | 寄存器、内存地址、标量/SIMD/TensorCore 硬件指令、硬件同步原语 | 寄存器分配、指令调度、公共子表达式消除、底层窥孔优化（Peephole Optimization） | 汇编与链接为最终目标架构可执行机器码（x86 / ARM / GPU SASS） | 第 6 章（及底层 LLVM/NVCC 后端） |

从**变换执行方式**的维度来看，上述每一层变换又可沿三条演进路线推进：
- **手工变换（Manual Transformation）**：工程师显式调用调度原语或手写融合规则，适合建立直觉与验证极限性能；
- **规则驱动自动变换（Rule-based Pass）**：将通用优化模式固化为编译器 Pass（如图融合规则、静态内存复用算法）；
- **数据驱动自动搜索（Auto-tuning / MetaSchedule）**：定义合法变换的搜索空间，结合代价模型与硬件实测自动寻优，应对千变万化的张量形状与新一代硬件架构。

<div class="callout" markdown="1">
<strong>学习路线提示：</strong>在后续章节中，每当你遇到一个新的 API 或优化技巧，都可以立刻把它放进这张「抽象 × 变换」矩阵中定位：<em>它工作在哪一层抽象？改变了哪些实现细节？保持了什么数学等价性？又是如何与上下层抽象协同的？</em> 掌握这一坐标体系，就能做到举一反三，而非死记零散 API。
</div>

## 深度自测与思考题

{% details 思考题 1：为什么 MLC 不一定包含代码生成？什么时候该用库调用（Library Dispatch），什么时候必须用代码生成（Codegen）？ %}
**解析：**

1. **为什么不一定包含代码生成**：MLC 的定义是将“开发形态”变换并优化为“部署形态”。若目标硬件（如 NVIDIA GPU 或 Intel CPU）已经拥有高度成熟的厂商算子库（cuBLAS、cuDNN、oneDNN），编译器完全可以在计算图层完成算子识别、布局对齐与内存规划，然后直接生成指向这些预编译库函数的调用序列。整个编译过程没有生成新的算子内核汇编，但依然完成了依赖裁剪、硬件加速与端到端组装。
2. **何时优先选择 Library Dispatch**：
   - 标准密集计算算子（如大尺寸 GEMM、标准 Conv2D、标准 FlashAttention），厂商工程师通常已用汇编级手写优化压榨出接近硬件极限（90%+ 理论峰值）的性能；
   - 编译时间预算极紧，无法承担大规模自动搜索（Auto-tuning）开销的场景。
3. **何时必须依赖 Codegen**：
   - **跨算子融合（Operator Fusion）**：厂商库只能覆盖有限的预定义融合模式（如 `GEMM + Bias + ReLU`），面对研究界层出不穷的自定义算子组合（如 `RMSNorm + RoPE + 量化反量化`），必须通过 Codegen 生成定制融合内核以消除中间访存；
   - **新型/小众硬件后端**：刚流片的新兴 NPU/加速器往往缺乏完备的算子库覆盖，必须通过编译器生成底层代码；
   - **非规则形状与极端尺寸裁剪**：针对边缘端/IoT 设备，引入庞大通用库会撑爆存储空间，Codegen 可以只生成当前固定形状所需的极简机器码。

现代主流 MLC 系统（包括本书后续将学习的 TVM Relax + TensorIR）均采用**混合策略（Hybrid Approach）**：核心大算子可路由至外部库，周边逐元素/规约/自定义算子则通过 Codegen 融合生成，二者在同一 `IRModule` 中无缝协作。
{% enddetails %}

{% details 思考题 2：定量计算 `linear + relu` 算子融合在 FP32 下的访存与峰值内存收益 %}
**题目：** 考虑两层 MLP 的第一层：输入 $X \in \mathbb{R}^{B \times D}$，权重 $W_1 \in \mathbb{R}^{D \times H}$，偏置 $b_1 \in \mathbb{R}^{H}$，其中批大小 $B = 128$，输入维度 $D = 784$，隐藏层宽度 $H = 200$，所有张量均为 FP32（4 字节/元素）。忽略片上缓存跨算子残留，计算将 `linear` 与 `relu` 融合为 `linear_relu` 后：
1. 减少了多少片外主存（DRAM/HBM）访存字节数？
2. 减少了多少中间张量的内存占用峰值？
3. 单独执行 `relu` 时的算术强度（Arithmetic Intensity，单位 $\text{Ops/Byte}$）是多少？为何在现代 GPU/CPU 上属于严重的 Memory-Bound？

**解答：**

1. **片外主存访存量减少**：
   中间张量 $Z = X W_1 + b_1 \in \mathbb{R}^{128 \times 200}$，其元素个数为：
   $$N_Z = 128 \times 200 = 25{,}600$$
   单次存储体积为：
   $$\text{Size}(Z) = 25{,}600 \times 4\text{ B} = 102{,}400\text{ B} = 100\text{ KiB}$$
   未融合时，`linear` 写出 $Z$（$100\text{ KiB}$），`relu` 再读入 $Z$（$100\text{ KiB}$），共产生 $200\text{ KiB}$ 的中间访存；融合后 $Z$ 在寄存器中直接完成 $\max(\cdot, 0)$ 后仅写回最终输出 $H$，**直接省去 $200\text{ KiB}$ 的片外主存访存**（若在大模型 MLP 中 $B \times S = 4096, H = 11008$，单层单步融合即可节省 $2 \times 4096 \times 11008 \times 2\text{ B} \approx 172\text{ MiB}$ 的 FP16 HBM 流量）。
2. **中间内存占用峰值减少**：
   不再需要为中间张量 $Z$ 分配主存缓冲区，直接减少 **$100\text{ KiB}$** 的中间内存分配。
3. **独立 `relu` 的算术强度**：
   每个 FP32 元素需读 4 字节 + 写 4 字节 = 8 字节，仅执行 1 次浮点比较操作：
   $$\text{AI}_{\text{relu}} = \frac{1\text{ Op}}{8\text{ Bytes}} = 0.125\text{ Ops/Byte}$$
   现代 CPU/GPU 的 Roofline 拐点（Ridge Point，即峰值算力 / 内存带宽）通常在 $50 \sim 300\text{ Ops/Byte}$ 以上。$0.125\text{ Ops/Byte}$ 远低于硬件拐点，意味着计算单元超过 99% 的时间都在空等内存读写——这正是必须通过算子融合把逐元素算子“搭便车”并入高算术强度主算子（如 `linear` / `conv`）的物理根源。
{% enddetails %}

{% details 思考题 3：为什么说“同一段 `for` 循环既是实现，又是抽象”？这如何决定编译器的多层 IR 架构？ %}
**解析：**

- **相对于计算图节点 `linear_relu`**：该嵌套 `for` 循环显式指定了矩阵乘的遍历维度（行、列、归约轴）、累加顺序以及激活条件分支，把“做什么（计算线性变换加 ReLU）”具体化为了“按什么循环次序算”，因此它是图节点的**实现**。
- **相对于底层执行引擎**：该 `for` 循环依然隐藏了诸多底层机器细节——它既没有规定指令是在 Python 解释器里逐条解释执行，还是编译为 x86 AVX2 / ARM NEON / NVIDIA SASS 机器码；也没有规定寄存器如何分配、指令如何流水线发射。因此相对于机器执行层，它又是一种**抽象**。
- **对多层 IR 架构的启示**：任何单一层级的 IR 都无法同时做好所有优化。如果把高层算子直接摊平成低层标量汇编，图级融合与内存复用所需的高层张量结构信息就会丢失；而如果只停留在计算图层，又无法精细调控缓存分块与硬件指令映射。因此，现代 MLC（以及 MLIR、TVM Unity）必然采用**逐级降阶的多层抽象体系**，在最适合表达某类信息的层级上完成对应变换，再将其下沉为下一层抽象的实现。
{% enddetails %}

## 全章脉络小结

- **MLC 的定位与三大目标**：将机器学习模型从开发形态转换并优化为部署形态，核心围绕**集成与依赖最小化**、**利用硬件原生加速**、**广义优化**三大目标展开。
- **MLC vs 传统编译器**：MLC 聚焦高维张量与规则计算的领域语义，不必然包含代码生成（可结合库调用路由与原生代码生成），通过高层 IR 与搜索式调优弥补传统编译器在张量优化上的语义盲区。
- **学习 MLC 的价值**：支撑 ML 工程师构建端到端部署方案、帮助 ML 科学家穿透框架理解性能瓶颈、赋能硬件厂商低成本打造新一代加速器的软件栈。
- **核心要素与思维框架**：一切执行皆可归约为**张量**与可组合的**张量函数**；以**抽象（What）与实现（How）**的层级视角驾驭「抽象 × 变换」设计矩阵，便是驾驭后续全部章节的总钥匙。
