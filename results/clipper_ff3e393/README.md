# Clipper results at commit `ff3e393`

Source: `ff3e3938a99217c21c064e238f04187a30fd51a5`, clean clone, CUDA 12.9.86,
GCC 13.3.0, 8 CPU cores requested, `OMP_NUM_THREADS=4`.

| Directory | Slurm job | GPU |
| --- | ---: | --- |
| `h100_865929` | 865929 | H100 NVL |
| `v100s_865930` | 865930 | Tesla V100S |
| `rtx8000_865931` | 865931 | Quadro RTX 8000 |

Each job ran `scripts/slurm_compiler_extensions.sbatch` and then this SpMM
benchmark on the 512 x 512 Poisson matrix (262144 rows, 1308672 nonzeros):

```bash
for p in fp64 fp32; do for w in 1 8 32 128; do for i in cuda_thread cuda_warp cusparse; do
  "$BUILD_DIR/cpp/spmm_benchmark" --poisson 512 --width $w --precision $p --impl $i \
    --warmup 5 --repeats 20 --run-id "${SLURM_JOB_ID}-$i-$p-w$w" \
    --csv "$OUTPUT_DIR/spmm_poisson512.csv"
done; done; done
```

Differences from the original job output:

- The home directory is written as `$HOME` and the node-local build directory as
  `$WORK_DIR`. No measurement was edited.
- The SpMM sidecar files are merged into `spmm_meta.jsonl`, one per line.
- The CMake build log, the console copy of each benchmark row and the invalid
  Nsight metric list (see `reports/compiler_optimization.md`) are left out.

`SHA256SUMS.original` lists the SHA-256 of every original file, including the
ones left out.
