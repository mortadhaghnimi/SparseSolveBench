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

## Worked example

`examples/dsl/warp_fp64.dsl` asks for FP64 CSR SpMV with one warp per row:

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

### 1. Parse, type and validate

```bash
export PYTHONPATH=compiler          # PowerShell: $env:PYTHONPATH = "compiler"
python -m sparse_compiler compile examples/dsl/warp_fp64.dsl --dump-ir
```

```json
{
  "compiler_version": "1.0.0",
  "index": {"bits": 32, "name": "int32"},
  "kernel_name": "dsl_spmv_warp_per_row_lpr32_b128_fp64",
  "operation": {"expression": "y[i] = sum_j A[i, j] * x[j]", "name": "spmv", "ncols": 1806, "nrows": 1806},
  "scalar": "fp64",
  "schedule": {"block_size": 128, "kind": "warp_per_row", "lanes_per_row": 32, "reduction": "shuffle_down"},
  "storage": {"assume_sorted_columns": false, "assume_unique_columns": false, "format": "csr", "index_base": 0}
}
```

(Whitespace is condensed here.) The schedule is checked before any code is
emitted. Changing `lanes_per_row` to 8 without changing the schedule fails:

```text
compiler error: warp_per_row requires lanes_per_row=32
```

### 2. Lower to CUDA

```bash
python -m sparse_compiler compile examples/dsl/warp_fp64.dsl --emit-cuda warp_fp64.cuh
```

The body of the emitted kernel, exactly as generated:

```cpp
  const unsigned long long row_u = global_thread / 32ull;
  const int lane = static_cast<int>(threadIdx.x % 32);
  const bool active = row_u < static_cast<unsigned long long>(nrows);
  T sum = T(0);
  Index row = 0;
  if (active) {
    row = static_cast<Index>(row_u);
    const Index start = row_offsets[row];
    const Index end = row_offsets[row + 1];
    for (unsigned long long k = static_cast<unsigned long long>(start) +
                                static_cast<unsigned long long>(lane);
         k < static_cast<unsigned long long>(end); k += 32ull) {
      sum += values[k] * x[col_indices[k]];
    }
  }
  const unsigned mask = 0xffffffffu;
  for (int offset = 32 / 2; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(mask, sum, offset, 32);
  }
  if (active && lane == 0) {
    y[row] = sum;
  }
```

Every lane reaches the shuffle, including lanes of a warp past the last row, so
the full `0xffffffff` mask is valid.

### 3. Compile and inspect

`examples/dsl/instantiate.cu` instantiates an emitted kernel:

```bash
nvcc -std=c++17 -O3 -arch=sm_90 -Xptxas=-v -Icpp/include -include warp_fp64.cuh \
  -DKERNEL=dsl_spmv_warp_per_row_lpr32_b128_fp64 -DSCALAR=double \
  -c examples/dsl/instantiate.cu -o /dev/null
```

```text
ptxas info    : Function properties for _ZN6sparse3dsl37dsl_spmv_warp_per_row_lpr32_b128_fp64IdEEviPKiS3_PKT_S6_PS4_
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, used 0 barriers
```

Registers reported by ptxas from CUDA 12.9 for the three programs in
`examples/dsl`. None of them spills:

| Program | Kernel | sm_70 | sm_75 | sm_90 |
| --- | --- | ---: | ---: | ---: |
| `thread_fp64.dsl` | `dsl_spmv_thread_per_row_lpr1_b256_fp64` | 32 | 64 | 32 |
| `subwarp_fp32.dsl` | `dsl_spmv_subwarp_per_row_lpr8_b128_fp32` | 28 | 29 | 30 |
| `warp_fp64.dsl` | `dsl_spmv_warp_per_row_lpr32_b128_fp64` | 32 | 34 | 32 |

`nrows` and `ncols` in the DSL are metadata. The emitted kernel takes `nrows`
at launch.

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
cases. They passed on H100 NVL, Quadro RTX 8000 and Tesla V100S from commit
`ff3e393` (jobs 865929, 865931 and 865930); logs are in
[results/clipper_ff3e393](../results/clipper_ff3e393).

## Implemented and not implemented

| Feature | Status |
| --- | --- |
| CSR SpMV, FP32 and FP64, 32-bit indices | Implemented and tested on GPU |
| `thread_per_row`, `subwarp_per_row`, `warp_per_row` | Implemented and tested on GPU |
| Schedule, type and format validation | Implemented, with tests for rejected programs |
| Deterministic library emission with `--check` | Implemented, runs in CI |
| Operation fusion, IR optimization passes | Not implemented |
| SpMM in the DSL | Not implemented; the SpMM kernels are hand written |
| MLIR | Not implemented |
| TACO | Optional runner only; no TACO result was collected ([external_compiler.md](external_compiler.md)) |
| cuTile | Separate experiment on one local GPU, not a DSL target ([cutile_experiment.md](cutile_experiment.md)) |

The DSL chooses among fixed kernel templates. It does not search schedules or
use matrix statistics.

## Limitations

- Only CSR SpMV is compiled.
- Only FP32/FP64 and 32-bit indices are accepted.
- Sorted or unique columns are recorded as assumptions; the generated kernels
  do not require either property.
- COO and CSC are rejected.
