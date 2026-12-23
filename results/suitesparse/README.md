# SuiteSparse evaluation archive

Source commit `9f5c36e0ac50a51fda88bf8e463ad144e44da9cd`, clean clone, CUDA 12.9.86.
Jobs 865948 (`h100`), 865949 (`v100s`) and 865950 (`rtx8000`).

| Path | Content |
| --- | --- |
| `<gpu>/provenance.json` | Commit, GPU, driver, tests, sanitizer summary, matrix hashes, SHA-256 of every original file |
| `<gpu>/spmv/`, `<gpu>/spmm/` | Raw timing rows from three independent runs |
| `<gpu>/spmm_meta.jsonl.gz` | One metadata record per SpMM measurement |
| `<gpu>/sanitizer_spmm/` | Memcheck and racecheck logs with original exit codes, custom and cuSPARSE separately |
| `<gpu>/ncu/` | Nsight Compute exports in base units and their summaries |
| `<gpu>/ptxas_cuda_spmm.log` | Register and spill report for the SpMM kernels |
| `analysis/` | Output of `scripts/analyze_suitesparse.py` |

`sanitizer_exit=0` in `status.txt` means that the custom kernels were clean. cuSPARSE
racecheck has its own exit code, which is 1 on `v100s` and `rtx8000`.

The home directory is written as `$HOME` and the node-local directory as
`$WORK_DIR`. `provenance.json` lists the files where this was done. No measured
value was edited. The study is in
[reports/suitesparse_study.md](../../reports/suitesparse_study.md).
