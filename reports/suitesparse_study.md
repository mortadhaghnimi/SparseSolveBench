# SuiteSparse SpMV and SpMM study

All results come from commit `9f5c36e0ac50a51fda88bf8e463ad144e44da9cd`, built
from a clean clone on each node. No later commit on this branch changes library,
kernel, benchmark or C++ test code.

| GPU | Slurm job | Compute capability | Driver | CUDA compiler | Archive |
| --- | ---: | --- | --- | --- | --- |
| NVIDIA H100 NVL | 865948 | 9.0 | 610.43.02 | 12.9.86 | [h100](../results/suitesparse/h100) |
| Tesla V100S-PCIE-32GB | 865949 | 7.0 | 575.57.08 | 12.9.86 | [v100s](../results/suitesparse/v100s) |
| Quadro RTX 8000 | 865950 | 7.5 | 610.43.02 | 12.9.86 | [rtx8000](../results/suitesparse/rtx8000) |

## Matrices

| Matrix | Split | Rows x columns | CSR nnz | Mean / median / max per row | Empty rows | nnz in the 10 longest rows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `poisson512` | tuning | 262144 x 262144 | 1308672 | 5.0 / 5 / 5 | 0 | <0.01% |
| `cant` | tuning | 62451 x 62451 | 4007383 | 64.2 / 74 / 78 | 0 | 0.02% |
| `mac_econ_fwd500` | tuning | 206500 x 206500 | 1273389 | 6.2 / 5 / 44 | 0 | 0.03% |
| `pdb1HYS` | held out | 36417 x 36417 | 4344765 | 119.3 / 123 / 204 | 0 | 0.05% |
| `cop20k_A` | held out | 121192 x 121192 | 2624331 | 21.7 / 23 / 81 | 21349 | 0.03% |
| `webbase-1M` | held out | 1000005 x 1000005 | 3105536 | 3.1 / 2 / 4700 | 0 | 1.23% |
| `mc2depi` | held out | 525825 x 525825 | 2100225 | 4.0 / 4 / 4 | 0 | <0.01% |
| `scircuit` | held out | 170998 x 170998 | 958936 | 5.6 / 5 / 353 | 0 | 0.27% |
| `lp_osa_60` | held out | 10280 x 243246 | 1408073 | 137.0 / 21 / 173366 | 0 | 49.35% |

`cant`, `pdb1HYS` and `cop20k_A` are stored as symmetric files and are expanded
to the full pattern. Archives and `.mtx` files are pinned by SHA-256 in
[suitesparse_manifest.json](../data/matrices/suitesparse_manifest.json) and
checked again on each node. An independent SciPy parse gave the same shapes, nnz,
index bounds and row statistics as the C++ loader, and found no duplicate entries.

The split was fixed in the manifest before the runs and was not changed after.

## Protocol

| | SpMV | SpMM |
| --- | --- | --- |
| Warm-up / repeats | 10 / 50 | 5 / 10 |
| Independent runs | 3 | 3 |
| Precision | FP32, FP64 | FP32, FP64 |
| Dense widths | 1 | 8, 32, 128 |
| CPU | Serial and OpenMP, 8 threads | OpenMP, 8 threads |

Tables show the median of the three run medians. Times are CUDA-event kernel time
in ms unless stated. SpMV uses `cuda_adaptive`, whose rule predates this study.
"Best fixed" is the fastest single mapping on that matrix, chosen after the fact,
so it is a bound and not something a user would get automatically.

For SpMM the tile size is chosen once per GPU, precision and width: the lowest
geometric mean over the three tuning matrices.

| GPU | Precision | w=8 | w=32 | w=128 |
| --- | --- | ---: | ---: | ---: |
| H100 NVL | FP64 | 1 | 1 | 4 |
| H100 NVL | FP32 | 4 | 4 | 4 |
| Tesla V100S | FP64 | 1 | 1 | 1 |
| Tesla V100S | FP32 | 1 | 4 | 4 |
| Quadro RTX 8000 | FP64 | 1 | 1 | 1 |
| Quadro RTX 8000 | FP32 | 1 | 4 | 4 |

## SpMM on held-out matrices

"Untiled" is the faster of `cuda_thread` and `cuda_warp` on that matrix.

FP64, width 8:

| Matrix | H100 NVL untiled | H100 NVL tiled | H100 NVL cuSPARSE | Tesla V100S untiled | Tesla V100S tiled | Tesla V100S cuSPARSE | Quadro RTX 8000 untiled | Quadro RTX 8000 tiled | Quadro RTX 8000 cuSPARSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pdb1HYS` | 0.148 | 0.0850 | 0.261 | 0.498 | 0.297 | 0.475 | 0.529 | 0.273 | 1.461 |
| `cop20k_A` | 0.153 | 0.0466 | 1.614 | 0.288 | 0.190 | 2.820 | 0.992 | 0.218 | 2.913 |
| `webbase-1M` | 0.928 | 0.812 | 0.320 | 1.592 | 0.955 | 0.707 | 4.340 | 0.615 | 1.704 |
| `mc2depi` | 0.126 | 0.0566 | 0.228 | 0.836 | 0.138 | 0.490 | 1.419 | 0.215 | 1.143 |
| `scircuit` | 0.175 | 0.0730 | 0.120 | 0.287 | 0.137 | 0.254 | 1.475 | 0.129 | 0.472 |
| `lp_osa_60` | 9.876 | 24.32 | 0.149 | 27.07 | 27.76 | 0.394 | 9.212 | 14.92 | 0.525 |

FP64, width 32:

| Matrix | H100 NVL untiled | H100 NVL tiled | H100 NVL cuSPARSE | Tesla V100S untiled | Tesla V100S tiled | Tesla V100S cuSPARSE | Quadro RTX 8000 untiled | Quadro RTX 8000 tiled | Quadro RTX 8000 cuSPARSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pdb1HYS` | 0.808 | 0.139 | 0.273 | 2.579 | 0.343 | 0.539 | 3.024 | 0.663 | 1.471 |
| `cop20k_A` | 0.677 | 0.109 | 1.626 | 3.024 | 0.384 | 2.887 | 4.739 | 0.593 | 2.959 |
| `webbase-1M` | 3.499 | 1.049 | 0.408 | 6.094 | 1.314 | 1.083 | 31.43 | 1.496 | 2.441 |
| `mc2depi` | 1.339 | 0.176 | 0.261 | 3.165 | 0.404 | 0.728 | 16.48 | 0.711 | 1.370 |
| `scircuit` | 0.619 | 0.124 | 0.143 | 1.066 | 0.234 | 0.325 | 5.379 | 0.320 | 0.553 |
| `lp_osa_60` | 67.92 | 25.17 | 0.305 | 112.7 | 28.68 | 0.582 | 38.97 | 15.32 | 1.044 |

FP64, width 128:

| Matrix | H100 NVL untiled | H100 NVL tiled | H100 NVL cuSPARSE | Tesla V100S untiled | Tesla V100S tiled | Tesla V100S cuSPARSE | Quadro RTX 8000 untiled | Quadro RTX 8000 tiled | Quadro RTX 8000 cuSPARSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pdb1HYS` | 3.166 | 0.720 | 0.572 | 13.65 | 1.046 | 1.373 | 12.09 | 2.547 | 2.965 |
| `cop20k_A` | 2.626 | 0.464 | 1.780 | 26.13 | 1.569 | 4.037 | 32.36 | 2.564 | 5.140 |
| `webbase-1M` | 13.77 | 2.302 | 1.222 | 24.29 | 3.271 | 3.883 | 125.7 | 5.645 | 9.212 |
| `mc2depi` | 7.161 | 0.497 | 0.688 | 12.51 | 1.437 | 2.914 | 65.87 | 2.620 | 6.136 |
| `scircuit` | 2.386 | 0.334 | 0.312 | 4.213 | 0.748 | 1.174 | 21.47 | 1.274 | 2.403 |
| `lp_osa_60` | 303.3 | 53.89 | 0.731 | 483.3 | 30.78 | 1.699 | 164.3 | 18.61 | 3.627 |

### Tiled time divided by cuSPARSE time

Below 1, the tiled kernel is faster. FP64:

| Matrix | H100 NVL, w=8 | H100 NVL, w=32 | H100 NVL, w=128 | Tesla V100S, w=8 | Tesla V100S, w=32 | Tesla V100S, w=128 | Quadro RTX 8000, w=8 | Quadro RTX 8000, w=32 | Quadro RTX 8000, w=128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pdb1HYS` | 0.33 | 0.51 | 1.26 | 0.63 | 0.64 | 0.76 | 0.19 | 0.45 | 0.86 |
| `cop20k_A` | 0.03 | 0.07 | 0.26 | 0.07 | 0.13 | 0.39 | 0.07 | 0.20 | 0.50 |
| `webbase-1M` | 2.54 | 2.57 | 1.88 | 1.35 | 1.21 | 0.84 | 0.36 | 0.61 | 0.61 |
| `mc2depi` | 0.25 | 0.67 | 0.72 | 0.28 | 0.55 | 0.49 | 0.19 | 0.52 | 0.43 |
| `scircuit` | 0.61 | 0.86 | 1.07 | 0.54 | 0.72 | 0.64 | 0.27 | 0.58 | 0.53 |
| `lp_osa_60` | 162.7 | 82.6 | 73.7 | 70.4 | 49.3 | 18.1 | 28.4 | 14.7 | 5.13 |

FP32:

| Matrix | H100 NVL, w=8 | H100 NVL, w=32 | H100 NVL, w=128 | Tesla V100S, w=8 | Tesla V100S, w=32 | Tesla V100S, w=128 | Quadro RTX 8000, w=8 | Quadro RTX 8000, w=32 | Quadro RTX 8000, w=128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pdb1HYS` | 0.38 | 0.42 | 1.25 | 0.34 | 0.60 | 0.86 | 0.29 | 0.48 | 1.14 |
| `cop20k_A` | 0.04 | 0.04 | 0.15 | 0.04 | 0.09 | 0.23 | 0.05 | 0.12 | 0.36 |
| `webbase-1M` | 4.54 | 4.27 | 3.04 | 0.93 | 1.89 | 1.27 | 0.44 | 0.90 | 0.64 |
| `mc2depi` | 0.17 | 0.38 | 0.81 | 0.22 | 0.48 | 0.63 | 0.29 | 0.49 | 0.47 |
| `scircuit` | 0.81 | 1.16 | 1.30 | 0.37 | 0.72 | 0.68 | 0.38 | 0.67 | 0.56 |
| `lp_osa_60` | 305.9 | 292.4 | 146.1 | 48.1 | 117.4 | 58.1 | 25.2 | 41.6 | 15.5 |

Summary of the 108 held-out cases (6 matrices, 3 GPUs, 2 precisions, 3 widths), at
the `kernel_event` scope:

| GPU | Tiled kernel faster | cuSPARSE faster | cuSPARSE faster than every custom kernel |
| --- | ---: | ---: | ---: |
| H100 NVL | 19 | 17 | 14 |
| Tesla V100S | 26 | 10 | 10 |
| Quadro RTX 8000 | 29 | 7 | 6 |
| Total | 74 | 34 | 30 |

- cuSPARSE wins all 18 `lp_osa_60` cases, by 5 to 306 times.
- cuSPARSE wins `webbase-1M` in all six H100 cases and in four of six on V100S. The
  tiled kernel wins it on RTX 8000.
- On H100 at width 128, cuSPARSE also wins on `pdb1HYS` and `scircuit`. In FP64 a
  tile of 1 would have won there. The tuning matrices selected 4, and that choice
  was kept.
- **Tiling can be a regression.** On `lp_osa_60` at width 8 the tiled kernel is
  slower than `cuda_warp` in five of six cases, by up to 3 times. The same happens
  on `webbase-1M` in FP32 at width 8 on H100. A warp spreads one long row over 32
  lanes; a tiled lane walks it alone.

### Where cuSPARSE wins

Number of held-out matrices, out of 6, on which cuSPARSE is faster than the chosen
tile. An asterisk marks matrices where it also beats every other custom kernel.

| GPU | Precision | Width | Kernel | Matrices (kernel scope) | Resident | Per call | One shot |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| H100 NVL | FP64 | 8 | 2/6 | `lp_osa_60`*, `webbase-1M`* | 2/6 | 2/6 | 1/6 |
| H100 NVL | FP64 | 32 | 2/6 | `lp_osa_60`*, `webbase-1M`* | 2/6 | 2/6 | 1/6 |
| H100 NVL | FP64 | 128 | 4/6 | `lp_osa_60`*, `pdb1HYS`, `scircuit`, `webbase-1M`* | 4/6 | 3/6 | 1/6 |
| H100 NVL | FP32 | 8 | 2/6 | `lp_osa_60`*, `webbase-1M`* | 2/6 | 2/6 | 1/6 |
| H100 NVL | FP32 | 32 | 3/6 | `lp_osa_60`*, `scircuit`, `webbase-1M`* | 3/6 | 3/6 | 1/6 |
| H100 NVL | FP32 | 128 | 4/6 | `lp_osa_60`*, `pdb1HYS`*, `scircuit`*, `webbase-1M`* | 4/6 | 5/6 | 1/6 |
| Tesla V100S | FP64 | 8 | 2/6 | `lp_osa_60`*, `webbase-1M`* | 2/6 | 3/6 | 2/6 |
| Tesla V100S | FP64 | 32 | 2/6 | `lp_osa_60`*, `webbase-1M`* | 2/6 | 3/6 | 2/6 |
| Tesla V100S | FP64 | 128 | 1/6 | `lp_osa_60`* | 1/6 | 5/6 | 1/6 |
| Tesla V100S | FP32 | 8 | 1/6 | `lp_osa_60`* | 1/6 | 3/6 | 1/6 |
| Tesla V100S | FP32 | 32 | 2/6 | `lp_osa_60`*, `webbase-1M`* | 2/6 | 2/6 | 2/6 |
| Tesla V100S | FP32 | 128 | 2/6 | `lp_osa_60`*, `webbase-1M`* | 2/6 | 3/6 | 2/6 |
| Quadro RTX 8000 | FP64 | 8 | 1/6 | `lp_osa_60`* | 1/6 | 1/6 | 1/6 |
| Quadro RTX 8000 | FP64 | 32 | 1/6 | `lp_osa_60`* | 1/6 | 2/6 | 1/6 |
| Quadro RTX 8000 | FP64 | 128 | 1/6 | `lp_osa_60`* | 1/6 | 3/6 | 1/6 |
| Quadro RTX 8000 | FP32 | 8 | 1/6 | `lp_osa_60`* | 1/6 | 1/6 | 1/6 |
| Quadro RTX 8000 | FP32 | 32 | 1/6 | `lp_osa_60`* | 1/6 | 1/6 | 1/6 |
| Quadro RTX 8000 | FP32 | 128 | 2/6 | `lp_osa_60`*, `pdb1HYS` | 2/6 | 4/6 | 1/6 |

The per-call counts say little about the kernels. Copying `B` and `C` dominates
that scope: without `lp_osa_60`, the kernel is 1% to 3% of the per-call time at the
median, and the two backends differ by less than 5% at the median.

## SpMV

FP64:

| Matrix | H100 NVL adaptive | H100 NVL best fixed | H100 NVL cuSPARSE | Tesla V100S adaptive | Tesla V100S best fixed | Tesla V100S cuSPARSE | Quadro RTX 8000 adaptive | Quadro RTX 8000 best fixed | Quadro RTX 8000 cuSPARSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pdb1HYS` | 0.0232 | 0.0227 | 0.0320 | 0.0584 | 0.0584 | 0.0666 | 0.117 | 0.117 | 0.123 |
| `cop20k_A` | 0.0313 | 0.0149 | 0.0597 | 0.159 | 0.0460 | 0.111 | 0.257 | 0.0819 | 0.210 |
| `webbase-1M` | 0.693 | 0.112 | 0.0345 | 0.680 | 0.196 | 0.0962 | 0.420 | 0.293 | 0.174 |
| `mc2depi` | 0.0292 | 0.0137 | 0.0268 | 0.0676 | 0.0481 | 0.0671 | 0.151 | 0.0828 | 0.111 |
| `scircuit` | 0.0384 | 0.0172 | 0.0195 | 0.0696 | 0.0317 | 0.0297 | 0.0655 | 0.0551 | 0.0451 |
| `lp_osa_60` | 0.810 | 0.809 | 0.0225 | 1.279 | 1.275 | 0.0297 | 0.847 | 0.850 | 0.0498 |
| `poisson512` | 0.0172 | 0.0102 | 0.0220 | 0.0379 | 0.0379 | 0.0409 | 0.0783 | 0.0508 | 0.0632 |
| `cant` | 0.0233 | 0.0195 | 0.0307 | 0.0573 | 0.0573 | 0.0645 | 0.118 | 0.115 | 0.115 |
| `mac_econ_fwd500` | 0.0169 | 0.0159 | 0.0214 | 0.0630 | 0.0348 | 0.0338 | 0.0702 | 0.0655 | 0.0546 |

`cuda_adaptive` beats cuSPARSE in 9 of 36 held-out cases (4 of 12 on H100, 3 on
V100S, 2 on RTX 8000). The fastest single mapping beats it in 21 of 36, so part of
the gap is the dispatch rule and not the kernels. The rule is up to 6.2 times
slower than the best available mapping (`webbase-1M`, FP64, H100). In 15 cases no
custom kernel beats cuSPARSE.

The rule was not retuned, because this study uses these matrices as held-out data.

Cases where cuSPARSE beats `cuda_adaptive`, held-out matrices:

| GPU | Precision | Kernel | Matrices (kernel scope) | Resident | Per call | One shot |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| H100 NVL | FP64 | 4/6 | `lp_osa_60`*, `mc2depi`, `scircuit`, `webbase-1M`* | 4/6 | 4/6 | 0/6 |
| H100 NVL | FP32 | 4/6 | `lp_osa_60`*, `mc2depi`, `scircuit`, `webbase-1M`* | 4/6 | 4/6 | 0/6 |
| Tesla V100S | FP64 | 5/6 | `cop20k_A`, `lp_osa_60`*, `mc2depi`, `scircuit`*, `webbase-1M`* | 4/6 | 4/6 | 2/6 |
| Tesla V100S | FP32 | 4/6 | `lp_osa_60`*, `mc2depi`, `scircuit`, `webbase-1M`* | 4/6 | 4/6 | 2/6 |
| Quadro RTX 8000 | FP64 | 5/6 | `cop20k_A`, `lp_osa_60`*, `mc2depi`, `scircuit`*, `webbase-1M`* | 5/6 | 5/6 | 1/6 |
| Quadro RTX 8000 | FP32 | 5/6 | `cop20k_A`, `lp_osa_60`*, `mc2depi`, `scircuit`*, `webbase-1M`* | 5/6 | 5/6 | 1/6 |

## Skewed rows

### Long rows: `lp_osa_60` and `webbase-1M`

Measured facts:

- One row of `lp_osa_60` holds 173366 of its 1408073 nonzeros (12.3%), and ten
  rows hold 49.4%. The longest row is 1266 times the mean.
- `webbase-1M` has 55 rows with more than 1000 nonzeros. The longest is 4700,
  1513 times the mean of 3.1.
- Nsight counters for `webbase-1M`, H100, FP64, width 32:

| Input | Kernel | ncu time (ms) | DRAM read (MB) | Instructions (M) | SM throughput (%) | Active lanes / 32 | Warp occupancy (%) | Registers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cant` | thread | 1.585 | 1363.4 | 60.3 | 7 | 26.9 | 22 | 32 |
| `cant` | warp | 1.267 | 64.4 | 250.6 | 35 | 26.9 | 95 | 32 |
| `cant` | tile 1 | 0.163 | 64.3 | 53.9 | 59 | 32.0 | 88 | 32 |
| `cant` | tile 4 | 0.267 | 65.0 | 23.6 | 18 | 29.2 | 63 | 40 |
| `cant` | tile 8 | 0.468 | 68.8 | 16.8 | 9 | 28.3 | 50 | 48 |
| `cant` | cuSPARSE `matrix_scalar_multiply_kernel` | 0.0166 | 0.0 | 5.1 | 54 | 28.1 | 35 | 32 |
| `cant` | cuSPARSE `csr_partition_kernel` | 0.0105 | 0.3 | 0.9 | 15 | 31.8 | 58 | 16 |
| `cant` | cuSPARSE `csrmm_alg2_kernel` | 0.330 | 80.9 | 121.3 | 65 | 32.0 | 55 | 44 |
| `cop20k_A` | thread | 1.572 | 1131.1 | 49.7 | 6 | 24.5 | 30 | 32 |
| `cop20k_A` | warp | 1.078 | 83.3 | 339.1 | 55 | 26.1 | 94 | 32 |
| `cop20k_A` | tile 1 | 0.127 | 83.7 | 44.2 | 62 | 32.0 | 87 | 32 |
| `cop20k_A` | tile 4 | 0.145 | 82.1 | 17.9 | 22 | 29.6 | 67 | 40 |
| `cop20k_A` | tile 8 | 0.255 | 82.4 | 12.3 | 11 | 28.5 | 56 | 48 |
| `cop20k_A` | cuSPARSE `matrix_scalar_multiply_kernel` | 0.0291 | 0.0 | 9.8 | 60 | 28.1 | 30 | 32 |
| `cop20k_A` | cuSPARSE `csr_partition_kernel` | 0.0111 | 0.4 | 0.6 | 10 | 31.7 | 38 | 16 |
| `cop20k_A` | cuSPARSE `csrmm_alg2_kernel` | 2.480 | 102.5 | 82.3 | 6 | 32.0 | 50 | 44 |
| `webbase-1M` | thread | 24.92 | 1869.4 | 186.9 | 1 | 15.2 | 46 | 32 |
| `webbase-1M` | warp | 5.735 | 317.0 | 2934.4 | 90 | 15.2 | 93 | 32 |
| `webbase-1M` | tile 1 | 1.264 | 320.9 | 137.3 | 19 | 32.0 | 76 | 32 |
| `webbase-1M` | tile 4 | 2.069 | 325.6 | 52.9 | 4 | 27.6 | 41 | 40 |
| `webbase-1M` | tile 8 | 2.786 | 327.7 | 35.8 | 2 | 23.9 | 33 | 48 |
| `webbase-1M` | cuSPARSE `matrix_scalar_multiply_kernel` | 0.0895 | 0.0 | 44.8 | 88 | 24.9 | 89 | 32 |
| `webbase-1M` | cuSPARSE `csr_partition_kernel` | 0.0131 | 4.0 | 0.8 | 11 | 31.8 | 44 | 16 |
| `webbase-1M` | cuSPARSE `csrmm_alg2_kernel` | 0.391 | 356.8 | 132.8 | 60 | 32.0 | 55 | 44 |

- On `webbase-1M`, SM throughput falls to 4% for `cuda_tiled4` and 2% for
  `cuda_tiled8`, against 60% for the main cuSPARSE kernel, which reads a similar
  amount of DRAM.

Interpretation: the custom kernels bind a whole row to one lane or one warp, so
the longest row sets a lower bound on kernel time while the rest of the GPU is
idle. The source shows this directly, and the low throughput is consistent with
it. cuSPARSE runs `csr_partition_kernel` first, which suggests that it splits work
by nonzeros. `lp_osa_60` was not profiled.

The adaptive SpMV rule makes this worse on `webbase-1M`. It looks at the maximum
and mean row length only, and picks thread-per-row for a mean of 3.1.

### Empty rows: `cop20k_A`

Measured facts:

- cuSPARSE SpMM is much slower on `cop20k_A` than on `cant`, which has more
  nonzeros. On H100 (FP64, width 32) it takes 1.63 ms against 0.26 ms.
- It launches the same three kernels on both. `csrmm_alg2_kernel` issues fewer
  instructions on `cop20k_A` (82 million against 121 million) but reaches only 6%
  SM throughput, against 65%.
- All 21349 empty rows of `cop20k_A` form one contiguous block. No other matrix in
  the set has an empty row.

Hypothesis, not verified: a partition that spans the empty block must step over
all of those rows while the other partitions wait. cuSPARSE is closed source and
the counters do not show per-warp work. A test would be to remove the empty rows
and time the product again. Until then, the large advantage on `cop20k_A` should
be read as specific to this structure and to the default algorithm.

## Limitations

- Eight matrices and three runs show large gaps. They do not rank kernels that
  differ by a few percent.
- cuSPARSE used `CUSPARSE_SPMV_ALG_DEFAULT` and `CUSPARSE_SPMM_ALG_DEFAULT`. Other
  algorithms and explicit preprocessing were not tested.
- The three nodes have different CPUs and drivers. Compare backends within one
  GPU, not absolute CPU times across nodes.
- One-shot time includes allocation and upload, and cuSPARSE setup for cuSPARSE.
  It describes a single product, not repeated use.

## Reproduce

```bash
python scripts/download_matrices.py --manifest data/matrices/suitesparse_manifest.json \
  --archive-dir "$HOME/ssmc" --dest data/matrices
sbatch --partition=short-gpu --gres=gpu:nvidia_h100_nvl:1 \
  --export=ALL,GPU_LABEL=h100,CUDA_ARCHITECTURES=90,ARCHIVE_DIR=$HOME/ssmc \
  scripts/slurm_suitesparse_eval.sbatch
```

Use `quadro_rtx_8000`, `rtx8000` and `75`, or `tesla_v100s`, `v100s` and `70`, for
the other GPUs. Then verify, archive and analyze:

```bash
python scripts/archive_suitesparse_run.py --input results/suitesparse/h100_<jobid> \
  --gpu-label h100 --commit "$(git rev-parse HEAD)" --archive results/suitesparse_new/h100
python scripts/analyze_suitesparse.py --input results/suitesparse/h100 \
  --input results/suitesparse/v100s --input results/suitesparse/rtx8000 \
  --output-dir results/suitesparse/analysis       # regenerates the committed tables
```

The archive step stops if the commit, worktree, GPU, matrix hashes, expected rows,
correctness flags, test results or custom-kernel sanitizer results are wrong. Each
archive has a `provenance.json` with the SHA-256 of every original file. All
timings, FP32 included, are in
[timing_summary.csv](../results/suitesparse/analysis/timing_summary.csv) and
[tables.md](../results/suitesparse/analysis/tables.md).
