在前面的章节中，我们讨论了面向 CPU 和 GPU 环境构建机器学习编译（MLC）流程的方法。本节将聚焦于如何为**专用硬件后端（specialized hardware backends）**构建概念性的编程模型，涵盖硬件专用化趋势、张量化计算块（tensorized block）、专用内存作用域（special memory scope）以及将循环计算块映射到硬件加速指令的张量化（tensorization）机制。

## 准备工作

首先，导入本节所需的依赖库。

```python
import tvm
from tvm.ir.module import IRModule
from tvm.script import tirx as T, relax as R
from tvm import relax
import numpy as np
```

## 硬件专用化趋势

![硬件专用化发展趋势](/assets/images/hardware_specialization.png)

纵观机器学习硬件的发展格局，近年来一个显著的新兴趋势就是**专用化（specialization）**。传统上，我们在通用标量处理器上构建解决方案，这类处理器一次只能对单个浮点数执行运算。随后出现的向量指令集（如 AVX 和 ARM/Neon）为程序加速提供了有效手段，但同时也为程序编写引入了一定的复杂性。

而最新的机器学习加速器引入了面向张量计算的专用硬件单元，配备了用于多维数据拷贝以及矩阵/张量计算的专用指令。

### 专用代码的核心要素

为了帮助我们更好地理解专用硬件编程的核心要素，让我们先研究下面这段**底层 NumPy（low-level NumPy）**代码。虽然这段代码仍然在 Python 中运行，但它的结构模拟了专用硬件后端中可能发生的一系列典型操作。

```python
def accel_fill_zero(C):
    C[:] = 0

def accel_tmm_add(C, A, B):
    C[:] += A @ B.T

def accel_dma_copy(reg, dram):
    reg[:] = dram[:]

def lnumpy_tmm(A: np.ndarray, B: np.ndarray, C: np.ndarray):
    # a special accumulator memory
    C_accumulator = np.empty((16, 16), dtype="float32")
    A_reg = np.empty((16, 16), dtype="float32")
    B_reg = np.empty((16, 16), dtype="float32")

    for i in range(64):
        for j in range(64):
            accel_fill_zero(C_accumulator[:,:])
            for k in range(64):
                accel_dma_copy(A_reg[:], A[i * 16 : i * 16 + 16, k * 16 : k * 16 + 16])
                accel_dma_copy(B_reg[:], B[j * 16 : j * 16 + 16, k * 16 : k * 16 + 16])
                accel_tmm_add(C_accumulator[:,:], A_reg, B_reg)
            accel_dma_copy(C[i * 16 : i * 16 + 16, j * 16 : j * 16 + 16], C_accumulator[:,:])
```

![数据在专用硬件内存区域间的流动](/assets/images/hardware_specialization_abc.png)

上述底层 NumPy 程序包含以下核心要素：

- 基本计算单元是一个 $16 \times 16 \times 16$ 的矩阵乘法（`accel_tmm_add`）。
- `accel_tmm_add` 接收两个输入——`A_reg` 和 `B_reg`，并将结果累加到一块累加器内存（accumulator memory）中。
- 数据拷贝通过专用的拷贝函数（`accel_dma_copy`）完成。

在真实的硬件后端中，我们通常期望 `A_reg`、`B_reg` 和 `C_accumulator` 映射到硬件中的专用内存区域（或寄存器），这些区域被称为**专用内存作用域（special memory scopes）**。此外，在这些专用内存配置上，硬件所能执行的加速操作集合通常是有限的。像 `accel_tmm_add` 这样的操作可以映射到真实的硬件指令，或者映射到硬件厂商提供的高效内核函数实现。

我们可以运行下面的代码块，验证这段底层 NumPy 代码的执行结果是否正确。

```python
dtype = "float32"
a_np = np.random.rand(1024, 1024).astype(dtype)
b_np = np.random.rand(1024, 1024).astype(dtype)
c_tmm = a_np @ b_np.T
```

```python
c_np = np.empty((1024, 1024), dtype="float32")
lnumpy_tmm(a_np, b_np, c_np)
np.testing.assert_allclose(c_np, c_tmm, rtol=1e-5)
```

### 包含张量化计算的代码块

我们的一个关键观察是：专用加速器代码并不是以标量计算为单位来组织的。迄今为止我们运行过的大多数 TensorIR 代码，其 `block` 仅计算输出张量中的单个元素；而许多专用加速器则是直接对张量的**子区域（regions of tensors）**执行计算。TensorIR 中的 `block` 构造可以帮助我们将这类相关计算组织在一起。

```python
@tvm.script.ir_module
class MatmulBlockModule:
    @T.prim_func
    def main(
        A: T.Buffer((1024, 1024), "float32"),
        B: T.Buffer((1024, 1024), "float32"),
        C: T.Buffer((1024, 1024), "float32"),
    ) -> None:
        T.func_attr({"global_symbol": "main", "tirx.noalias": True})
        for i0, j0, k0 in T.grid(64, 64, 64):
            with T.sblock("tmm-16x16"):
                vi0, vj0, vk0 = T.axis.remap("SSR", [i0, j0, k0])
                with T.init():
                    for i1, j1 in T.grid(16, 16):
                        with T.sblock("tmm_init"):
                            vi1, vj1 = T.axis.remap("SS", [i1, j1])
                            C[vi0 * 16 + vi1, vj0 * 16 + vj1] = T.float32(0)
                
                for i1, j1, k1 in T.grid(16, 16, 16):
                    with T.sblock("tmm"):
                        vi1, vj1, vk1 = T.axis.remap("SSR", [i1, j1, k1])
                        C[vi0 *16 + vi1, vj0 * 16 + vj1] += \
                            A[vi0 * 16 + vi1, vk0 * 16 + vk1] * B[vj0 * 16 + vj1, vk0 * 16 + vk1]
```

```python
MatmulBlockModule.show()
```

让我们仔细查看下面这个代码块：

```python
with T.sblock("tmm-16x16"):
    T.reads(A[vi0 * 16 : vi0 * 16 + 16, vk0 * 16 : vk0 * 16 + 16], B[vj0 * 16 : vj0 * 16 + 16, vk0 * 16 : vk0 * 16 + 16])
    T.writes(C[vi0 * 16 : vi0 * 16 + 16, vj0 * 16 : vj0 * 16 + 16])
    ...
```

该代码块从 `A` 和 `B` 中各读取一个 $16 \times 16$ 的区域，并写入 `C` 中对应的 $16 \times 16$ 区域。在这种情况下，该代码块内部包含了子区域计算具体实现的进一步细节。由于此类代码块涵盖了对张量子区域的计算，我们将其称为**张量化块（tensorized block）**。

我们可以运行下面的代码，验证这个 TensorIR 模块能够产出正确结果。

```python
a_nd = tvm.runtime.tensor(a_np)
b_nd = tvm.runtime.tensor(b_np)

c_nd = tvm.runtime.tensor(np.empty((1024, 1024), dtype="float32"))

lib = tvm.compile(MatmulBlockModule, target="llvm")
lib["main"](a_nd, b_nd, c_nd)
np.testing.assert_allclose(c_nd.numpy(), c_tmm, rtol=1e-5)
```

### 变换张量化块外围的循环

在这里我们可以执行的一项操作，是对包裹张量计算块的外围循环进行变换。这些循环变换能够帮助我们重新组织外层迭代顺序，从而开启包含不同张量程序变体的优化空间。

```python
sch = tvm.s_tir.Schedule(MatmulBlockModule)

block_mm = sch.get_sblock("tmm-16x16")
i, j, k = sch.get_loops(block_mm)

i0, i1 = sch.split(i, [None, 4])

sch.reorder(i0, j, i1, k)
sch.mod.show()
```

### 块化——创建张量化块

在大多数场景下，我们最初面对的是包含标量计算的循环。TensorIR 提供了一个名为**块化（blockization）**的原语，能够将循环的子区域组合在一起，形成一个张量化计算块。

```python
@tvm.script.ir_module
class MatmulModule:
    @T.prim_func
    def main(
        A: T.Buffer((1024, 1024), "float32"),
        B: T.Buffer((1024, 1024), "float32"),
        C: T.Buffer((1024, 1024), "float32"),
    ) -> None:
        T.func_attr({"global_symbol": "main", "tirx.noalias": True})
        for i, j, k in T.grid(1024, 1024, 1024):
            with T.sblock("matmul"):
                vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                with T.init():
                    C[vi, vj] = T.float32(0)
                C[vi, vj] += A[vi, vk] * B[vj, vk]
```

```python
sch = tvm.s_tir.Schedule(MatmulModule)
i, j, k = sch.get_loops("matmul")
i, ii = sch.split(i, factors=[None, 16])
j, ji = sch.split(j, factors=[None, 16])
k, ki = sch.split(k, factors=[None, 16])
sch.reorder(i, j, k, ii, ji, ki)
sch.mod.show()
```

```python
block_mm = sch.blockize(ii)
sch.mod.show()
```

### 变换 TensorIR 以引入专用内存作用域

正如我们在底层 NumPy 代码中观察到的，底层 TensorIR 的另一个关键要素是在硬件加速过程中使用的专用内存作用域。

我们可以使用 `cache_read` 和 `cache_write` 来创建中间内存缓存阶段。

```python
A_reg = sch.cache_read(block_mm, 0, storage_scope="global.A_reg")
B_reg = sch.cache_read(block_mm, 1, storage_scope="global.B_reg")
sch.compute_at(A_reg, k)
sch.compute_at(B_reg, k)

write_back_block = sch.cache_write(block_mm, 0, storage_scope="global.accumulator")
sch.reverse_compute_at(write_back_block, j)
sch.mod.show()
```

![通过 cache_read 与 cache_write 引入的专用硬件内存数据流](/assets/images/hardware_specialization_abc.png)

这里的 `global.A_reg` 包含两个部分：`global` 表示所有线程均可全局访问该内存，而 `A_reg` 则是该内存的**作用域标签（scope tag）**，为后续编译阶段将其映射到专用硬件区域（如寄存器）提供了依据。

## 张量化（Tensorization）

现在，我们已经在 TensorIR 中创建了一组与各计算阶段相对应的代码块。剩下的步骤是将其中部分张量化块映射到特定的实现，从而对接硬件加速指令。这一映射过程称为**张量化（tensorization）**。

在执行张量化之前，我们首先需要注册一个**张量原语（TensorIntrin）**，它包含计算的**描述（description）**与**实现（implementation）**两部分。

编译系统将利用描述部分在 IR 中查找与该计算语义匹配的相关区域，而实现部分则负责将该计算映射为硬件加速指令。

```python
@T.prim_func
def tmm16_desc(a: T.handle, b: T.handle, c: T.handle) -> None:
    A = T.match_buffer(a, (16, 16), "float32", offset_factor=16, scope="global.A_reg")
    B = T.match_buffer(b, (16, 16), "float32", offset_factor=16, scope="global.B_reg")
    C = T.match_buffer(c, (16, 16), "float32", offset_factor=16,  scope="global.accumulator")

    with T.sblock("root"):
        T.reads(C[0:16, 0:16], A[0:16, 0:16], B[0:16, 0:16])
        T.writes(C[0:16, 0:16])
        for i, j, k in T.grid(16, 16, 16):
            with T.sblock(""):
                vii, vjj, vkk = T.axis.remap("SSR", [i, j, k])
                C[vii, vjj] = C[vii, vjj] + A[vii, vkk] * B[vjj, vkk]


@T.prim_func
def tmm16_impl(a: T.handle, b: T.handle, c: T.handle) -> None:
    sa = T.int32()
    sb = T.int32()
    sc = T.int32()
    A = T.match_buffer(a, (16, 16), "float32", offset_factor=16, strides=[sa, 1], scope="global.A_reg")
    B = T.match_buffer(b, (16, 16), "float32", offset_factor=16, strides=[sb, 1], scope="global.B_reg")
    C = T.match_buffer(c, (16, 16), "float32", offset_factor=16, strides=[sc, 1], scope="global.accumulator")

    with T.sblock("root"):
        T.reads(C[0:16, 0:16], A[0:16, 0:16], B[0:16, 0:16])
        T.writes(C[0:16, 0:16])
        T.evaluate(
            T.call_extern(
                "tmm16",
                C.access_ptr("w"),
                A.access_ptr("r"),
                B.access_ptr("r"),
                sa,
                sb,
                sc,
                dtype="int32",
            )
        )

tvm.s_tir.TensorIntrin.register("tmm16", tmm16_desc, tmm16_impl)
```

作为前置准备步骤，我们先将规约操作分解为一个初始化块（initialization block）和一个更新步骤（update step）。

```python
sch.decompose_reduction(block_mm, k)
sch.mod.show()
```

接下来，我们就可以调用 `tensorize`，将 `block_mm`（对应于 `matmul_o_update` 块）映射为使用 `tmm16` 的实现。

```python
sch.tensorize(block_mm, "tmm16")
```

```python
sch.mod.show()
```

在这里，我们使用 `T.call_extern` 来调用运行环境中的外部函数。下游编译阶段可以非常方便地将该实现直接映射为完成对应运算的硬件指令。

作为另一种选择，我们也可以将 `tmm16` 映射到一个实现该张量化计算的微内核（micro-kernel）。下面的代码演示了如何通过 `extern "C"` 代码实现这一点（如有需要，还可以在其中进一步嵌入内联汇编）。

```python
def tmm_kernel():
    cc_code = """
      extern "C" int tmm16(float *cc, float *aa, float *bb, int stride_a, int stride_b, int stride_c) {
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                for (int k = 0; k < 16; ++k) {
                    cc[i * stride_c + j] += aa[i * stride_a + k] * bb[j * stride_b + k];
                }
            }
        }
        return 0;
      }
    """
    from tvm.contrib import utils, clang

    temp = utils.tempdir()
    ll_path = temp.relpath("temp.ll")
    # Create LLVM ir from c source code
    ll_code = clang.create_llvm(cc_code, output=ll_path)
    return ll_code

sch.annotate(i, "pragma_import_llvm", tmm_kernel())
```

随后，我们可以执行下面的代码块，将张量化计算重定向到自定义的 `tmm_kernel` 并验证结果。

```
<!-- todo -->
<!-- For CI, do not run this part of the code -->
a_nd = tvm.runtime.tensor(a_np)
b_nd = tvm.runtime.tensor(b_np)

c_nd = tvm.runtime.tensor(np.empty((1024, 1024), dtype="float32"))

lib = tvm.compile(sch.mod, target="llvm")
lib["main"](a_nd, b_nd, c_nd)
np.testing.assert_allclose(c_nd.numpy(), c_tmm, rtol=1e-5)
```

## 进一步讨论

本节涵盖了支持专用硬件的一组核心要素，其中一个最关键的构造便是张量化块（tensorized block）以及围绕张量子区域展开的计算抽象。TensorIR 还在此基础要素之上构建了更多进阶特性：

- 专用内存中的布局约束（layout constraints）。
- 与线程层级结构（thread hierarchies）的交互。

受限于单次课程的时间，我们无法在此全部展开，后续将提供相关扩展阅读材料以涵盖这些进阶内容。

## 本节小结

- 硬件专用化正整体朝着**张量化计算（tensorized computation）**的方向演进。
- 围绕张量化块的 TensorIR 调度变换（循环变换、块化、专用内存作用域引入）。
- **张量化（Tensorization）**：将循环计算块映射为专用硬件指令或微内核实现的编译过程。
