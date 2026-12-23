# External sparse compiler integration

TACO was selected as the primary external compiler. MLIR SparseTensor remains
a future path.

## Why TACO

TACO expresses SpMV as `y(i) = A(i,j) * x(j)` and can store `A` as CSR
(`dense` x `compressed`). The programming model is close to the operation
semantics in this repository. MLIR would require a pinned LLVM/MLIR toolchain
and a longer sparse-tensor lowering pipeline. That cost is higher than a TACO
CPU integration for this revision.

The PyPI package named `pytaco` is unrelated. The real Python API is built
from TACO with `-DPYTHON=ON`.

## Integration

`integrations/taco/run_taco_spmv.py` builds a CSR matrix, evaluates the SpMV
expression with pytaco when that module is importable, and compares the result
with a CPU reference. If pytaco is missing, the script exits 77. Compilation,
execution, and numerical failures exit 1.

```bash
python integrations/taco/run_taco_spmv.py
```

On the documentation workstation this command skipped because `pytaco` was
not installed.

A local TACO configure succeeded with MinGW/Ninja. The build then failed
because TACO includes `<dlfcn.h>`:

```text
src/codegen/codegen_c.cpp:3:10: fatal error: dlfcn.h: No such file or directory
src/codegen/codegen_cuda.cpp:3:10: fatal error: dlfcn.h: No such file or directory
```

That is a Windows/MinGW blocker, not a TACO numerical result. The verified
setup path is a Linux toolchain, including Clipper, where `dlfcn.h` is
available.

## Build TACO

```bash
git clone https://github.com/tensor-compiler/taco.git
cmake -S taco -B taco/build -DCMAKE_BUILD_TYPE=Release -DPYTHON=ON
cmake --build taco/build --parallel
export PYTHONPATH="$PWD/taco/build/lib:$PYTHONPATH"
python integrations/taco/run_taco_spmv.py
```

Re-verify the TACO commit and compiler before treating a run as a measured
result.

## What TACO does

- Input: index expression plus format declarations
- Storage: CSR for the sparse matrix, dense vectors for `x` and `y`
- Transformations: TACO lowers the index expression to loops over the CSR
  structure and compiles those loops
- Output: a CPU kernel, or generated C from the TACO tools
- Runtime: TACO library or generated object code

This repository's CUDA generator emits explicit thread, subwarp, and warp
schedules. A TACO CPU kernel is not a CUDA performance baseline.

## MLIR future path

A later MLIR integration would lower a `sparse_tensor` SpMV through the
sparse compiler pipeline, using a pinned LLVM revision. That work is not
implemented here.
