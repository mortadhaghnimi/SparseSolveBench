# Compiler optimization and profiling study

This study separates nvcc/ptxas flags from SpMV schedule choices.

## Measured results

Commit `ff3e393`, CUDA 12.9, FP64 CSR SpMV probe on Poisson n=32 (1024 rows),
5 warm-ups and 20 repeats. Each cell is the CUDA-event median in ms, then the
register count from ptxas.

| Case | Quadro RTX 8000 | H100 NVL | Tesla V100S |
| --- | ---: | ---: | ---: |
| `host_nvcc_O3` | 0.00614 / 64 | 0.00592 / 32 | 0.00614 / 32 |
| `host_nvcc_O2` | 0.00618 / 64 | 0.00589 / 32 | 0.00611 / 32 |
| `host_nvcc_O0` | 0.00608 / 64 | 0.00595 / 32 | 0.00611 / 32 |
| `host_xcompiler_O2` | 0.00608 / 64 | 0.00595 / 32 | 0.00614 / 32 |
| `device_ptxas_O3` | 0.00608 / 64 | 0.00630 / 32 | 0.00614 / 32 |
| `device_ptxas_O0` | 0.01171 / 28 | 0.01002 / 29 | 0.01123 / 27 |
| `device_maxrregcount_32` | 0.00614 / 32 | 0.00595 / 32 | 0.00614 / 32 |

- Only `-Xptxas=-O0` clearly changes kernel time. It is 1.6 to 1.9 times slower
  with fewer registers.
- Host-side `-O` levels do not change the device kernel. The remaining
  differences are within a few percent on a 6 microsecond launch.
- On RTX 8000, `--maxrregcount=32` halves the register count without a
  measurable change for this kernel.
- No case spilled registers.

The input is small, so these times are mostly launch overhead. They show which
flags reach the device compiler, not how flags affect a large SpMV. Raw logs and
exact commands are in `results/clipper_ff3e393/<gpu>/compiler_opt/`.

Official references:

- [NVIDIA CUDA Compiler Driver NVCC](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)
- [CUDA Programming Guide, compiler flags](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compile-time.html)

## Flag meanings

NVIDIA documents `nvcc -O` / `--optimize` as the optimization level for **host
code**. Device optimization is a separate ptxas setting. `nvcc -Xptxas` passes
options to ptxas. ptxas `--opt-level` / `-O` defaults to 3. `-Xcompiler` passes
extra flags to the host compiler. `--maxrregcount` limits device registers.

A measured kernel-time change must not be attributed to host optimization
unless the experiment actually varied a device flag, or the host-only change
is shown to affect the measured GPU work. Host launch overhead is a different
quantity from device kernel time.

## Flag query

```bash
python scripts/query_cuda_compiler_flags.py --output "$SCRATCH/compiler_flags.json"
```

The script records whether candidate flags appear in `nvcc --help`. A missing
mention is a reason not to use the flag.

## Compile probe

```bash
python scripts/run_compiler_opt_study.py --output-dir "$SCRATCH/compiler_opt" --arch 75
python scripts/summarize_ptxas.py --input-dir "$SCRATCH/compiler_opt" \
  --output "$SCRATCH/compiler_opt/ptxas_summary.json"
```

The probe compiles `scripts/compiler_opt_probe.cu` after querying `nvcc --help`.
A candidate flag that is not mentioned is skipped. The 3x3 product remains a
smoke test. The same binary also runs Poisson n=16 and n=32 with warmups,
repeated CUDA-event timings, and correctness checks against a CPU SpMV.

`run_compiler_opt_study.py` currently compiles these cases:

| Case | Role | nvcc flags | `-Xcompiler` host flags |
| --- | --- | --- | --- |
| `host_nvcc_O3` | host | `-O3` | `-O3` |
| `host_nvcc_O2` | host | `-O2` | `-O3` |
| `host_nvcc_O0` | host | `-O0` | `-O3` |
| `host_xcompiler_O2` | host | `-O3` | `-O2` |
| `device_ptxas_O3` | device | `-O3 -Xptxas=-O3` | `-O3` |
| `device_ptxas_O0` | device | `-O3 -Xptxas=-O0` | `-O3` |
| `device_maxrregcount_32` | device | `-O3 --maxrregcount=32` | `-O3` |

Host cases keep device optimization at the ptxas default unless noted. Device
cases keep host flags at `-O3`. The study records the exact compile command,
full ptxas verbose output, host compiler version, GPU identity when
`nvidia-smi` is present, and the parsed probe measurements. Register counts,
spill loads/stores, and shared-memory usage are taken from those logs. They
are not estimated. If `nvcc --help` does not mention an unroll token, the
study does not invent a dedicated unroll flag.

Schedule experiments remain the existing SpMV and SpMM benchmarks.

## Profiling

Profiling runs are separate from normal timing runs. Metric discovery is
separate from kernel collection.

`scripts/profile_nsight.sh` targets the SpMV benchmark by default. Pass
`--benchmark spmm` to profile `spmm_benchmark`. `--mode metrics` writes
`ncu_query_metrics.txt` and does not launch a kernel. `--mode ncu` writes
`ncu_<impl>.ncu-rep`, a raw-page `ncu_<impl>.csv` in base units, and
`profile_smoke.csv`; the example below produces
`ncu_cuda_warp_per_row.ncu-rep`. `--mode nsys` writes
`nsys_<impl>.nsys-rep` and `profile_smoke.csv`. `--mode check` writes
`environment.txt`.

```bash
bash scripts/profile_nsight.sh --mode metrics \
  --output-dir "$SCRATCH/ncu_metrics"
python scripts/query_ncu_metrics.py --output "$SCRATCH/ncu_metrics.json"
bash scripts/profile_nsight.sh --mode ncu --build-dir "$SCRATCH/build-h100" \
  --poisson 32 --impl cuda_warp_per_row --output-dir "$SCRATCH/ncu_spmv"
python scripts/summarize_ncu.py \
  --csv "$SCRATCH/ncu_spmv/ncu_cuda_warp_per_row.csv" \
  --output "$SCRATCH/ncu_spmv/ncu_summary.json"
```

SpMM profiling uses the same script:

```bash
bash scripts/profile_nsight.sh --benchmark spmm --mode ncu \
  --build-dir "$SCRATCH/build-h100" --poisson 32 --width 32 --impl cuda_warp \
  --output-dir "$SCRATCH/ncu_spmm"
```

### Metric names

`ncu --query-metrics` lists base names such as `dram__bytes`, but
`ncu --metrics` needs a full name such as `dram__bytes.sum`, and `launch__*`
attributes are listed in a separate collection. `query_ncu_metrics.py` runs the
base, suffix and launch queries and gives each metric one status: `available`,
`unsupported_suffix`, `unavailable`, or `unverified` when a query failed. The
earlier version searched for full names in the base listing and reported every
metric as missing. With Nsight Compute 2025.2.1, all 18 metrics in
`scripts/ncu_metrics.py` are available on GH100, TU102 and GV100.

`summarize_ncu.py` reads the default details CSV and the raw page. It keeps a
metric that was not collected as null, never zero, and reports the unit of every
column. The raw page scales values (`Mbyte`, `Gbyte`, `us`, `ms`) unless it is
exported with `--print-units base`. `--print-metric-name` is only valid for the
details page. Higher occupancy is not assumed to imply higher performance.

`.ncu-rep` files should stay outside the Git worktree. SpMM counters collected
with this workflow are in [spmm.md](spmm.md).
