# Sparse DSL and CUDA lowering

The compiler in `compiler/sparse_compiler` turns a CSR SpMV description into
typed IR and CUDA source. The older `scripts/generate_spmv_kernels.py` helper
still emits the two checked-in lpr8/lpr16 kernels. The DSL compiler is a
separate pipeline.

## Pipeline

1. Operation semantics: `y[i] = sum_j A[i, j] * x[j]`
2. Storage: CSR, 32-bit indices, zero-based
3. Schedule: `thread_per_row`, `subwarp_per_row`, or `warp_per_row`
4. IR: `KernelIR` with scalar, index, storage, and launch fields
5. CUDA lowering: one templated kernel
6. Emission: deterministic header text

## Example

`examples/dsl/warp_fp64.dsl`:

```text
operation spmv
scalar fp64
index int32
format csr
schedule warp_per_row
lanes_per_row 32
reduction shuffle_down
block_size 128
index_base 0
nrows 1806
ncols 1806
```

```bash
PYTHONPATH=compiler python -m sparse_compiler compile examples/dsl/warp_fp64.dsl --dump-ir
```

On Windows PowerShell, set `$env:PYTHONPATH = "compiler"` first.

The IR records `kind=warp_per_row`, `lanes_per_row=32`,
`reduction=shuffle_down`, and the optional matrix dimensions. Dimensions are
semantic metadata; the emitted kernel still takes `nrows` at launch.
Lowering emits a kernel that assigns one warp to each row, strides the CSR
segment by 32, and reduces with `__shfl_down_sync`. The launch uses 128
threads per block.

Python API:

```python
from sparse_compiler.api import SpmvSpec, compile_spmv
result = compile_spmv(SpmvSpec(scalar="fp64", schedule="subwarp_per_row", lanes_per_row=8))
print(result.ir_dump)
```

## Validation

The compiler rejects unsupported scalars, index types, formats, lane counts,
block sizes, indexing bases, and incompatible reductions. Library kernels in
`cpp/cuda/src/dsl_generated_spmv.cuh` are regenerated with:

```bash
python scripts/generate_dsl_kernels.py --check
```

Generated kernels are launched by `cuda_dsl_spmv_host`. GPU correctness tests
compare them with the CPU reference and with cuSPARSE on rectangular, empty,
zero-nnz, duplicate, long-row, skewed, FP32, FP64, and nondefault-stream
cases. Those GPU tests were not executed on the documentation workstation
because that C++ build was CPU-only.

## Limitations

- Only CSR SpMV is compiled.
- Only FP32/FP64 and 32-bit indices are accepted.
- Sorted or unique columns are recorded as assumptions; the generated kernels
  do not require either property.
- COO and CSC are rejected.
