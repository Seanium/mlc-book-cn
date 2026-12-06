在上一章中，我们讨论了 CPU 环境下的机器学习编译（MLC）流程。本章（第一部分）将探讨如何将这些优化方法迁移至 GPU 平台。下文我们将采用 CUDA 术语进行阐述，但同一套核心概念同样适用于其他类型的 GPU 硬件。

## 安装依赖包

在本课程中，我们将使用开源机器学习编译框架 TVM 中持续演进的最新特性。以下命令用于安装专为 MLC 课程打包的发行版本。本部分（**第一部分**）的 Notebook 依赖于 CUDA 11 环境。

```bash
python3 -m pip install --pre -U -f https://mlc.ai/wheels mlc-ai-nightly-cu128
```

<div class="callout" markdown="1">
**注意**：当前的构建系统暂不支持 GPU，因此本节中的部分代码不会被实际求值执行。
</div>

## 准备工作

首先，导入本节所需的依赖库。

```python
import tvm
from tvm.ir.module import IRModule
from tvm.script import tirx as T, relax as R
from tvm import relax
import numpy as np
```

## GPU 架构

让我们先回顾 GPU 的基本硬件架构。一台典型的 GPU 包含一组流式多处理器（Streaming Multiprocessor，SM），而每个流式多处理器内部又集成有大量计算核心（Core）。GPU 设备具备高度并行的计算能力，允许我们同时并发执行海量任务。

![GPU 硬件架构概览（流式多处理器与计算核心层级）](/assets/images/gpu_arch.png)

要对 GPU 进行编程，我们需要创建一组线程块（Thread Block），其中每个线程（Thread）映射到流式多处理器中的计算核心，而每个线程块则映射到对应的流式多处理器上执行。

![GPU 流式多处理器与线程块/共享内存映射关系](/assets/images/gpu_stream_processors.png)

下面我们从一个简单的向量加法示例开始 GPU 编程。以下 TensorIR 程序接收两个输入向量 `A` 和 `B`，执行逐元素相加，并将结果写入输出向量 `C`。

```python
@tvm.script.ir_module
class MyModuleVecAdd:
    @T.prim_func
    def main(A: T.Buffer((1024,), "float32"),
             B: T.Buffer((1024,), "float32"),
             C: T.Buffer((1024,), "float32")) -> None:
        T.func_attr({"global_symbol": "main", "tirx.noalias": True})
        for i in T.grid(1024):
            with T.sblock("C"):
                vi = T.axis.remap("S", [i])
                C[vi] = A[vi] + B[vi]
```

我们首先将循环 `i` 拆分（`split`）为两层嵌套循环。

```python
sch = tvm.s_tir.Schedule(MyModuleVecAdd)
block_C = sch.get_sblock("C")
i, = sch.get_loops(block=block_C)
i0, i1 = sch.split(i, [None, 128])
sch.mod.show()
```

### GPU 线程块

接下来，我们将迭代变量绑定（`bind`）到 GPU 的线程块层级。每个线程由两个索引参数化——`threadIdx.x` 与 `blockIdx.x`。在实际应用中，线程索引可以是多维的，但这里我们将其保持在一维形式以简化理解。

![GPU 线程块（blockIdx.x 与 threadIdx.x 一维映射）](/assets/images/gpu_thread_blocks.png)

```python
sch.bind(i0, "blockIdx.x")
sch.bind(i1, "threadIdx.x")
sch.mod.show()
```

### 在 GPU 上编译并运行 TensorIR 函数

完成调度后，我们可以在 GPU 上编译并测试生成的函数。

```python
rt_mod = tvm.compile(sch.mod, target="cuda")

A_np = np.random.uniform(size=(1024,)).astype("float32")
B_np = np.random.uniform(size=(1024,)).astype("float32")
A_nd = tvm.runtime.tensor(A_np)
B_nd = tvm.runtime.tensor(B_np)
C_nd = tvm.runtime.tensor(np.zeros((1024,), dtype="float32"))

rt_mod["main"](A_nd, B_nd, C_nd)
print(A_nd)
print(B_nd)
print(C_nd)
```

## 滑动窗口求和示例

现在，我们进一步考察另一个示例——滑动窗口求和（Window Sum）。该程序可以看作一个权重固定为 `[1, 1, 1]` 的基础版“卷积”算子：我们在输入序列上滑动窗口，并将相邻的三个元素累加求和。

![滑动窗口求和（权重为 1, 1, 1 的一维滑窗计算与共享内存缓存段）](/assets/images/window_sum.png)

```python
@tvm.script.ir_module
class MyModuleWindowSum:
    @T.prim_func
    def main(A: T.Buffer((1027,), "float32"),
             B: T.Buffer((1024,), "float32")) -> None:
        T.func_attr({"global_symbol": "main", "tirx.noalias": True})
        for i in T.grid(1024):
            with T.sblock("C"):
                vi = T.axis.remap("S", [i])
                B[vi] = A[vi] + A[vi + 1] + A[vi + 2]
```

首先，同样将循环绑定到 GPU 线程上。

```python
sch = tvm.s_tir.Schedule(MyModuleWindowSum)
nthread = 128
block_C = sch.get_sblock("C")
i,  = sch.get_loops(block=block_C)
i0, i1 = sch.split(i, [None, nthread])
sch.bind(i0, "blockIdx.x")
sch.bind(i1, "threadIdx.x")
sch.mod.show()
```

![GPU 流式多处理器内部的共享内存（Shared Memory）结构](/assets/images/gpu_stream_processors.png)

更重要的是，在这个计算模式中存在显著的数据复用机会。回想一下，每个 GPU 线程块都拥有一片可供块内所有线程共同访问的共享内存（Shared Memory）。我们可以使用 `cache_read` 原语添加一个中间阶段，将所需的数据片段（对应上图中绿色区域）缓存到共享内存中；待缓存完成后，线程便可直接从共享内存中读取数据。

```python
A_shared = sch.cache_read(block_C, read_buffer_index=0, storage_scope="shared")
sch.compute_at(A_shared, i1)
sch.mod.show()
```

由于共享内存为同一线程块内的所有线程所共享，我们需要对数据搬运阶段的循环重新拆分，并将内层迭代变量绑定到线程索引上。这种技术称为**协作搬运（Cooperative Fetching）**，即让多个线程协同工作，共同将所需数据从全局内存加载到共享内存中。随后各线程对共享内存的读取模式则可以与搬运阶段不同。

```python
ax = sch.get_loops(A_shared)[-1]
ax0, ax1 = sch.split(ax, [None, nthread])
sch.bind(ax1, "threadIdx.x")
sch.mod.show()
```

我们可以检查编译生成的底层代码（CUDA 源码）。生成的代码包含两部分：

- **主机端（Host）代码**：负责调用 GPU 驱动程序并启动核函数；
- **CUDA 核函数（Kernel）代码**：在 GPU 设备上执行相应的并行计算。

我们可以通过以下代码打印出生成的 CUDA 核函数源码。需要注意的是，实际运行程序时必须同时具备主机端代码与核函数代码，此处打印仅用于快速检视最终的代码生成结果。

值得注意的是，编译构建过程会自动对共享内存阶段进行存储压缩（Compaction），仅分配当前线程块实际访问到的最小连续区域。

```python
rt_mod = tvm.compile(sch.mod, target="cuda")
print(rt_mod.imported_modules[0].get_source())
```

### 为其他 GPU 平台生成代码

机器学习编译流程通常支持面向多种不同的硬件平台生成代码。只需更改 `target` 参数，我们就可以直接生成 Metal 代码（Apple 生态下的另一种 GPU 编程模型）。

```python
rt_mod = tvm.compile(sch.mod, target="metal")
print(rt_mod.imported_modules[0].get_source())
```

## 矩阵乘法

接下来我们转向一个稍复杂的算子，尝试在 GPU 上优化矩阵乘法（GEMM）。我们将依次介绍两种在 GPU 性能优化中最常用的经典技术。

```python
@tvm.script.ir_module
class MyModuleMatmul:
    @T.prim_func
    def main(A: T.Buffer((1024, 1024), "float32"),
             B: T.Buffer((1024, 1024), "float32"),
             C: T.Buffer((1024, 1024), "float32")) -> None:
        T.func_attr({"global_symbol": "main", "tirx.noalias": True})
        for i, j, k in T.grid(1024, 1024, 1024):
            with T.sblock("C"):
                vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                with T.init():
                    C[vi, vj] = 0.0
                C[vi, vj] = C[vi, vj] + A[vi, vk] * B[vk, vj]
```

### 局部内存分块

![GPU 局部内存分块（每线程计算 V×V 局部子矩阵的条带复用示意）](/assets/images/gpu_local_blocking.png)

为了提升整体的内存复用率，我们可以对循环进行分块（Tiling）。具体而言，我们引入线程私有的局部块（Local Tile），使得每个线程只需从 `A` 和 `B` 中各自加载一次窄条带（Stripe）数据，随后即可利用这两段条带完成一个 `V * V` 规模的局部矩阵乘法计算。

这种局部内存分块策略能够显著降低访存压力，因为每条加载进来的条带中的每个元素都会被重复使用 `V` 次。

```python
def blocking(sch,
             tile_local_y,
             tile_local_x,
             tile_block_y,
             tile_block_x,
             tile_k):
    block_C = sch.get_sblock("C")
    C_local = sch.cache_write(block_C, 0, "local")

    i, j, k = sch.get_loops(block=block_C)

    i0, i1, i2 = sch.split(loop=i, factors=[None, tile_block_y, tile_local_y])
    j0, j1, j2 = sch.split(loop=j, factors=[None, tile_block_x, tile_local_x])
    k0, k1 = sch.split(loop=k, factors=[None, tile_k])
    sch.unroll(k1)
    sch.reorder(i0, j0, i1, j1, k0, k1, i2, j2)
    sch.reverse_compute_at(C_local, j1)

    sch.bind(i0, "blockIdx.y")
    sch.bind(j0, "blockIdx.x")

    sch.bind(i1, "threadIdx.y")
    sch.bind(j1, "threadIdx.x")
    sch.decompose_reduction(block_C, k0)

    return sch

sch = tvm.s_tir.Schedule(MyModuleMatmul)
sch = blocking(sch, 8, 8, 8, 8, 4)
sch.mod.show()
```

```python
rt_mod = tvm.compile(sch.mod, target="cuda")
dev = tvm.cuda(0)
A_np = np.random.uniform(size=(1024, 1024)).astype("float32")
B_np = np.random.uniform(size=(1024, 1024)).astype("float32")
A_nd = tvm.runtime.tensor(A_np)
B_nd = tvm.runtime.tensor(B_np)
C_nd = tvm.runtime.tensor(np.zeros((1024, 1024), dtype="float32"))

num_flop = 2 * 1024 * 1024 * 1024
evaluator = rt_mod.mod.time_evaluator("main", dev, number=10)

print("GEMM-Blocking: %f GFLOPS" % (num_flop / evaluator(A_nd, B_nd, C_nd).mean / 1e9))
```

## 共享内存分块

![GPU 共享内存分块（同一线程块内相邻线程通过 Shared Memory 复用 A、B 子块）](/assets/images/gpu_shared_blocking.png)

我们的第一次尝试尚未考虑处于同一个 GPU 线程块内的相邻线程之间的公共数据需求——实际上，我们可以将它们共同需要的数据提前加载到一片共享内存中供块内所有线程复用。

以下调度变换实现了这一优化。

```python
def cache_read_and_coop_fetch(sch, block, nthread, read_idx, read_loc):
    read_cache = sch.cache_read(block=block, read_buffer_index=read_idx, storage_scope="shared")
    sch.compute_at(block=read_cache, loop=read_loc)
    # vectorized cooperative fetch
    inner0, inner1 = sch.get_loops(block=read_cache)[-2:]
    inner = sch.fuse(inner0, inner1)
    _, tx, vec = sch.split(loop=inner, factors=[None, nthread, 4])
    sch.vectorize(vec)
    sch.bind(tx, "threadIdx.x")


def blocking_with_shared(
    sch,
    tile_local_y,
    tile_local_x,
    tile_block_y,
    tile_block_x,
    tile_k):
    block_C = sch.get_sblock("C")
    C_local = sch.cache_write(block_C, 0, "local")

    i, j, k = sch.get_loops(block=block_C)

    i0, i1, i2 = sch.split(loop=i, factors=[None, tile_block_y, tile_local_y])
    j0, j1, j2 = sch.split(loop=j, factors=[None, tile_block_x, tile_local_x])
    k0, k1 = sch.split(loop=k, factors=[None, tile_k])

    sch.reorder(i0, j0, i1, j1, k0, k1, i2, j2)
    sch.reverse_compute_at(C_local, j1)

    sch.bind(i0, "blockIdx.y")
    sch.bind(j0, "blockIdx.x")

    tx = sch.fuse(i1, j1)
    sch.bind(tx, "threadIdx.x")
    nthread = tile_block_y * tile_block_x
    cache_read_and_coop_fetch(sch, block_C, nthread, 0, k0)
    cache_read_and_coop_fetch(sch, block_C, nthread, 1, k0)
    sch.decompose_reduction(block_C, k0)

    return sch

sch = tvm.s_tir.Schedule(MyModuleMatmul)
sch = blocking_with_shared(sch, 8, 8, 8, 8, 8)
sch.mod.show()
```

```python
rt_mod = tvm.compile(sch.mod, target="cuda")
dev = tvm.cuda(0)
evaluator = rt_mod.mod.time_evaluator("main", dev, number=10)

print("GEMM-Blocking: %f GFLOPS" % (num_flop / evaluator(A_nd, B_nd, C_nd).mean / 1e9))
```

## 利用自动程序优化

到目前为止，我们都是通过手动编写调度变换来在 GPU 上优化 TensorIR 程序。实际上，我们也可以借助自动程序优化框架对同一个程序进行自动调优。以下代码演示了这一过程；此处我们仅设置了较小的试验次数，运行可能需要几分钟完成。

```python
from tvm.s_tir import meta_schedule as ms

database = ms.tune_tir(
    mod=MyModuleMatmul,
    target="nvidia/tesla-p100",
    max_trials_global=64,
    num_trials_per_iter=64,
    work_dir="./tune_tmp",
)
sch = ms.tir_integration.compile_tir(database, MyModuleMatmul, "nvidia/tesla-p100")
sch.mod.show()
```

```python
rt_mod = tvm.compile(sch.mod, target="nvidia/tesla-p100")
dev = tvm.cuda(0)
evaluator = rt_mod.mod.time_evaluator("main", dev, number=10)

print("MetaSchedule: %f GFLOPS" % (num_flop / evaluator(A_nd, B_nd, C_nd).mean / 1e9))
```

## 小结

本章从另一个维度探讨了机器学习编译（MLC）的核心议题——如何将张量程序变换以适配硬件加速。MLC 编译流程帮助我们将输入模型桥接到不同的 GPU 编程模型与执行环境；在下一章中，我们还将继续深入更多硬件特化（Hardware Specialization）主题。

- 典型的 GPU 具有两级并行层级。每个线程由（在 CUDA 术语下的）`threadIdx.x` 与 `blockIdx.x` 进行索引（索引也可以是多维的，但在调度中可以融合为一维）。
- 共享内存（Shared Memory）用于缓存同一线程块内所有线程共同访问的数据。
- 在 GPU 性能优化中，核心原则是最大化内存数据复用。
