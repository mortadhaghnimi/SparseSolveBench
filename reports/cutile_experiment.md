# cuTile CSR SpMV experiment

This experiment uses NVIDIA cuTile Python to run a CSR SpMV. It is optional
and isolated from the default Python environment.

## Requirements checked against official documentation

From the cuTile Python quickstart:

- Windows x86_64 is supported
- GPU compute capability 8.x, 9.x, 10.x, 11.x, or 12.x
- NVIDIA Driver r580 or later
- Python 3.11 or later
- `tileiras` from CUDA Toolkit 13.1+ or `cuda-tile[tileiras]`

Observed on the documentation workstation:

- GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU, compute capability 8.6
- Driver: 610.91
- Isolated environment packages: `cuda-tile==1.9.0`, `cupy-cuda13x==14.3.0`
- System `nvcc`: not on `PATH`

## Installation

```bash
python -m venv .venv-cutile
.venv-cutile/Scripts/python -m pip install -r requirements-cutile.txt
.venv-cutile/Scripts/python experiments/cutile/check_cutile_env.py
```

## Kernel

`experiments/cutile/csr_spmv_gather.py` launches one tile block per CSR row.
The kernel reads `row_offsets[row]` and `row_offsets[row+1]` with
`ct.gather`, then repeatedly gathers a power-of-two tile of column indices,
values, and `x[col]` entries. Masked gathers pad out-of-range lanes with
zero. `ct.sum` reduces the tile, and `ct.scatter` writes `y[row]`.

This is CSR SpMV. It is not a dense GEMV. Missing `cuda.tile` or CuPy skips
with code 77. Compilation, execution, and numerical failures exit 1.

cuTile arrays are not directly subscriptable. The first kernel draft used
`offsets[row]` and failed with that diagnostic. The executable kernel uses
gather/scatter.

## Measured local run

These timings are host wall times around Python launch and synchronization.
They are not CUDA `kernel_event` measurements and are not compared with the
C++ CUDA kernels.

First recorded sample, warmup 2 and repeats 5:

| Precision | Matrix | Tile | Correctness | max abs error | Median host wall (ms) |
| --- | --- | ---: | --- | ---: | ---: |
| FP64 | Poisson n=8 | 16 | passed | 4.440892098500626e-16 | 45.3138 |
| FP32 | Poisson n=8 | 16 | passed | 2.384185791015625e-07 | 95.5343 |

A later independent recheck on the same workstation, same problem, warmup 2
and repeats 5:

| Precision | Matrix | Tile | Correctness | max abs error | Median host wall (ms) |
| --- | --- | ---: | --- | ---: | ---: |
| FP64 | Poisson n=8 | 16 | passed | 4.440892098500626e-16 | 60.6849 |
| FP32 | Poisson n=8 | 16 | passed | 2.384185791015625e-07 | 41.4986 |

The two samples disagree on whether FP32 or FP64 had the smaller host-wall
median. These Python launch timings are not used for a precision or kernel
ranking.

## Limitations

- Tile dimensions must be powers of two.
- One block per row is a simple schedule, not a tuned SpMV implementation.
- No CUDA C++ kernel was executed on this workstation, so no CUDA comparison
  is reported.
- Clipper V100S is compute capability 7.0 and is outside the documented
  cuTile GPU list.
