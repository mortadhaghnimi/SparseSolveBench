# Interview Preparation

This document is grounded in the current SparseSolveBench implementation.
Placeholders mark measurements that have not been collected yet.

## 60-second explanation

SparseSolveBench is a reproducible sparse linear-algebra project. The Python
side studies CG and GMRES on 2D PDE matrices. The C++/CUDA side implements CSR
SpMV: a high-precision CPU reference, compute-only serial and OpenMP CPU
paths, custom CUDA kernels, generated lane-mapping variants, and a cuSPARSE
reference. Correctness uses a row-magnitude tolerance. Benchmarks separate
kernel time from host-visible latency. Historical RTX 8000 results from commit `207ca26` showed warp-per-row fastest
on BCSSTK14 and thread-per-row fastest on Poisson n=256. Clean-source Clipper
jobs 864716, 864717, and 864718 measured the current kernels on V100S, RTX
8000, and H100 NVL from commit `e2d9933`. Earlier jobs 864625, 864626, and
864627 recorded commit `de7bc6b` on a dirty worktree and remain archived.
Those held-out results are in
[nvidia_internship_review.md](nvidia_internship_review.md).

## Questions

### CSR vs COO
- Short answer: CSR stores row pointers and is convenient for repeated SpMV.
  COO stores triples and is convenient for assembly and Matrix Market input.
- File: `cpp/include/sparse/csr_matrix.hpp`, `cpp/src/matrix_market.cpp`
- Tradeoff: CSR SpMV is simpler, but building CSR from unsorted COO needs a
  conversion pass.
- Follow-up: How does this loader handle symmetric Matrix Market files?

### SpMV computational complexity
- Short answer: work is \(\Theta(\mathrm{nnz})\) arithmetic, plus traffic for
  CSR arrays and vectors.
- File: `reports/spmv_technical_report.md`
- Tradeoff: more nonzeros increase both flops and bytes; the kernel often
  remains memory-sensitive.
- Follow-up: Why is \(2 \times \mathrm{nnz}\) the usual flop count?

### Thread-per-row vs warp-per-row
- Short answer: thread-per-row assigns one row to one thread. Warp-per-row
  assigns one row to 32 lanes and reduces inside the warp.
- File: `cpp/cuda/src/cuda_spmv.cu`
- Tradeoff: warp-per-row helps long rows and CSR coalescing; short rows waste
  lanes.
- Follow-up: What happened on Poisson n=256 in the recorded RTX 8000 CSVs?

### Warp divergence
- Short answer: threads in a warp that take different loop trip counts serialize
  those paths.
- File: `cpp/cuda/src/cuda_spmv.cu`
- Tradeoff: thread-per-row diverges when neighboring rows have different
  lengths.
- Follow-up: How do empty rows affect each kernel?

### Coalesced memory access
- Short answer: consecutive threads should touch consecutive addresses when
  possible. Warp-per-row reads consecutive CSR entries with consecutive lanes.
- File: `cpp/cuda/src/cuda_spmv.cu`
- Tradeoff: gathers from `x[col_indices[k]]` can still be irregular.
- Follow-up: Why can two matrices with similar nnz have different bandwidth?

### Occupancy
- Short answer: occupancy is the fraction of possible warps resident on an SM.
  It depends on registers, shared memory, and block size.
- File: `scripts/profile_nsight.sh`
- Tradeoff: higher occupancy can hide latency, but it is not the only limit.
- Follow-up: Which Nsight metric would you query first, and how would you check
  that the metric exists?

### Register pressure
- Short answer: more live values per thread can reduce occupancy.
- File: `cpp/cuda/src/cuda_spmv.cu`
- Tradeoff: a more aggressive kernel can lose occupancy.
- Follow-up: How would you confirm register-limited occupancy?

### Memory bandwidth
- Short answer: useful SpMV performance is often limited by how quickly the
  kernel can move CSR and vector data.
- File: `scripts/analyze_spmv_results.py`
- Tradeoff: an algorithmic byte model is not measured DRAM traffic.
- Follow-up: Why report both an `x`-once estimate and an `x`-gathered estimate?

### FP32 vs FP64
- Short answer: both precisions are implemented. FP64 moves more bytes and
  usually has lower peak throughput.
- File: `cpp/include/sparse/types.hpp`
- Tradeoff: FP32 is cheaper, but residual checks in a solver may still need
  FP64.
- Follow-up: Why are the correctness tolerances looser in FP32?

### Floating-point non-associativity
- Short answer: different summation orders can change the rounded result.
- File: `cpp/include/sparse/compare.hpp`
- Tradeoff: bitwise equality is the wrong GPU-versus-CPU test.
- Follow-up: Why normalize by \(\sum_k |A_{ik}x_k|\)?

### cuSPARSE descriptors
- Short answer: the generic API uses a handle, CSR sparse-matrix descriptor,
  dense-vector descriptors, and a workspace buffer.
- File: `cpp/cuda/src/cusparse_spmv.cu`
- Tradeoff: descriptor and workspace setup belong outside kernel-only timing.
- Follow-up: What does the code do when `nnz == 0`?

### CUDA streams
- Short answer: a stream is an ordered queue of GPU work. The host SpMV API
  accepts a stream and synchronizes that stream before copying `y` back.
- File: `cpp/cuda/src/cuda_spmv.cu`, `cpp/tests/test_gpu.cpp`
- Tradeoff: streams help overlap, but a later dependent copy still needs a
  wait.
- Follow-up: Why do the launch wrappers avoid host synchronization?

### CUDA events vs host clocks
- Short answer: CUDA events time device work on a stream. Host clocks include
  launch overhead and synchronization.
- File: `cpp/bench/gpu_benchmark.cu`
- Tradeoff: kernel-event time can look much smaller than per-call latency.
- Follow-up: Which scope should be used for a single SpMV from host memory?

### Pinned host memory
- Short answer: the benchmark uses pinned host buffers for timed vector copies.
- File: `cpp/bench/gpu_benchmark.cu`
- Tradeoff: pinned memory can make copies faster, but allocation is more
  expensive and the memory is not pageable.
- Follow-up: Which timing scope includes those copies?

### GPU transfer overhead
- Short answer: H2D of `x` and D2H of `y` can dominate a small SpMV.
- File: historical CSVs under `results/spmv/rtx8000_207ca26/`
- Tradeoff: keeping the matrix resident helps iterative solvers more than a
  one-shot product.
- Follow-up: Why was Poisson one-shot slower than the serial CPU reference?

### Benchmark fairness
- Short answer: compare like with like. Kernel event versus kernel event, and
  host wall versus host wall. Use a compute-only CPU baseline for new speedups.
- File: `cpp/bench/spmv_benchmark.cpp`
- Tradeoff: the historical CSVs used the validation-heavy CPU reference.
- Follow-up: Why should a failed correctness check abort the benchmark?

### OpenMP scheduling
- Short answer: static scheduling is used for regular rows; dynamic scheduling
  is used when the longest row is much longer than the mean.
- File: `cpp/include/sparse/cpu_compute.hpp`
- Tradeoff: dynamic scheduling can reduce imbalance and add overhead.
- Follow-up: How is the thread count limited on Slurm?

### Generated kernels
- Short answer: a Python generator emits two deterministic CUDA kernels with
  8 or 16 lanes per row.
- File: `scripts/generate_spmv_kernels.py`, `cpp/cuda/src/generated_spmv.cuh`
- Tradeoff: generation keeps variants reproducible, but it is not a general
  compiler.
- Follow-up: How does CI detect a stale generated header?

### Edge cases
- Short answer: the tests cover empty rows, zero nnz, rectangular matrices,
  duplicates, unsorted columns, invalid Matrix Market files, and overflow of
  Poisson dimensions.
- File: `cpp/tests/test_cpu.cpp`, `cpp/tests/test_gpu.cpp`
- Tradeoff: some GPU empty-matrix paths still need device execution rather
  than a host shortcut.
- Follow-up: What happens if `x` and `y` are the same buffer?

### Debugging with Compute Sanitizer
- Short answer: memcheck looks for invalid device memory access; racecheck
  looks for shared-memory races.
- File: `scripts/run_compute_sanitizer.sh`
- Tradeoff: sanitizer runs are slower and are not performance measurements.
- Follow-up: Why should a skipped GPU test fail a sanitizer job?

## Resume bullet drafts

Use only after the local review. Do not insert unmeasured speedups.

- Implemented a C++17 CSR SpMV stack with Matrix Market input, a high-precision
  CPU reference, CUDA thread-per-row and warp-per-row kernels, and a cuSPARSE
  generic-API reference.
- Recorded RTX 8000 FP64 kernel medians from commit `207ca26`: BCSSTK14
  warp-per-row 0.009824 ms and Poisson n=256 thread-per-row 0.01112 ms, with
  correctness checks passing in the published CSVs.
- Added compute-only serial and OpenMP CPU SpMV baselines, row-length
  characterization, and a checksum-verified matrix download manifest.
- Added short-row and generated 8- and 16-lane CUDA mappings, plus an
  interpretable adaptive dispatch rule. Clipper held-out FP64 measurements
  showed that adaptive dispatch often lost to a short-row or generated mapping
  on irregular matrices, with regret up to 2.0.
- Built CPU CI for correctness, OpenMP, and sanitizer configurations, and a
  Slurm workflow that rebuilds from source and fails if GPU tests are skipped.
