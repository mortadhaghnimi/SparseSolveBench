# Developer notes

These notes describe implementation choices in SparseSolveBench. They
complement the [CSR SpMV technical report](spmv_technical_report.md) and the
[cross-architecture study](cross_architecture_study.md).

## CSR and Matrix Market

CSR stores row pointers and is convenient for repeated SpMV. COO stores
triples and is convenient for assembly and Matrix Market input. Building CSR
from unsorted COO needs a conversion pass. The loader in
`cpp/src/matrix_market.cpp` converts Matrix Market input to CSR and can sum
duplicate entries. Symmetric Matrix Market files are expanded to the full
stored pattern before that conversion. Storage is defined in
`cpp/include/sparse/csr_matrix.hpp`.

## SpMV work and traffic

A CSR SpMV performs \(\Theta(\mathrm{nnz})\) arithmetic and must move CSR
arrays and vectors. The usual flop count is \(2 \times \mathrm{nnz}\) if a
multiply-add is counted as two flops. More nonzeros increase both flops and
bytes. The kernel often remains memory-sensitive: useful SpMV performance is
often limited by how quickly the kernel can move CSR and vector data. See
[spmv_technical_report.md](spmv_technical_report.md) for the byte model.
`scripts/analyze_spmv_results.py` reports both an `x`-once estimate and an
`x`-gathered estimate. Those figures are algorithmic models, not measured DRAM
traffic.

## Kernel mappings

Thread-per-row assigns one row to one thread. Warp-per-row assigns one row to
32 lanes and reduces inside the warp. Warp-per-row helps long rows and CSR
coalescing. Short rows waste lanes. Implementations are in
`cpp/cuda/src/cuda_spmv.cu`.

Threads in a warp that take different loop trip counts serialize those paths.
Thread-per-row diverges when neighboring rows have different lengths. Empty
rows still occupy a thread or warp and write \(y_i = 0\). Some GPU empty-matrix
paths still execute on the device rather than taking a host shortcut.

Consecutive threads should touch consecutive addresses when possible.
Warp-per-row reads consecutive CSR entries with consecutive lanes. Gathers
from `x[col_indices[k]]` can still be irregular, so two matrices with similar
nnz can have different effective bandwidth.

A Python generator emits two deterministic CUDA kernels with 8 or 16 lanes
per row: `scripts/generate_spmv_kernels.py` and
`cpp/cuda/src/generated_spmv.cuh`. Generation keeps those variants
reproducible. It is not a general compiler. CI checks the generated header
with `scripts/generate_spmv_kernels.py --check`.

Historical RTX 8000 CSVs from commit `207ca26` recorded warp-per-row as the
fastest kernel on BCSSTK14 and thread-per-row as the fastest kernel on
Poisson n=256. Those rankings belong to that revision and methodology. Current
held-out rankings are in [cross_architecture_study.md](cross_architecture_study.md).

## Occupancy, registers, and profiling

Occupancy is the fraction of possible warps resident on an SM. It depends on
registers, shared memory, and block size. Higher occupancy can hide latency,
but it is not the only limit. More live values per thread can reduce
occupancy, so a more aggressive kernel can lose occupancy. Confirm
register-limited occupancy from the compiler resource report or an Nsight
Compute occupancy section after querying the installed metric names with
`scripts/profile_nsight.sh --mode metrics`.

No Nsight report is archived in this repository.

## Precision and comparison

FP32 and FP64 are both implemented; see `cpp/include/sparse/types.hpp`. FP64
moves more bytes and usually has lower peak throughput. FP32 is cheaper, but
residual checks in a solver may still need FP64. Correctness tolerances are
looser in FP32 because the working precision has fewer bits.

Floating-point addition is not associative. Different summation orders can
change the rounded result, so bitwise equality is the wrong GPU-versus-CPU
test. Comparisons normalize by \(\sum_k |A_{ik}x_k|\) so a small residual
after cancellation does not fail a correct product. See
`cpp/include/sparse/compare.hpp`.

## cuSPARSE, streams, and transfers

The cuSPARSE generic API uses a handle, CSR sparse-matrix descriptor,
dense-vector descriptors, and a workspace buffer. Descriptor and workspace
setup belong outside kernel-only timing. When `nnz == 0`, the project does
not construct a cuSPARSE SpMV plan and defines the product as a zero fill.
See `cpp/cuda/src/cusparse_spmv.cu`.

A stream is an ordered queue of GPU work. The host SpMV API accepts a stream
and synchronizes that stream before copying `y` back. Launch wrappers avoid
host synchronization so the caller can overlap independent work. A later
dependent copy still needs a wait. Nondefault-stream cases are in
`cpp/tests/test_gpu.cpp`.

CUDA events time device work on a stream. Host clocks include launch overhead
and synchronization. Kernel-event time can be much smaller than per-call
latency. A single SpMV from host memory should be judged with
`per_call_wall` or `oneshot_wall`, not with `kernel_event` alone. Timed scopes
are implemented in `cpp/bench/gpu_benchmark.cu`.

The benchmark uses pinned host buffers for timed vector copies. Pinned memory
can make copies faster, but allocation is more expensive and the memory is
not pageable. Those copies appear in `per_call_wall` and `oneshot_wall`.
H2D of `x` and D2H of `y` can dominate a small SpMV. Keeping the matrix
resident helps a solver that applies SpMV many times more than a one-shot
product. Historical RTX 8000 CSVs under `results/spmv/rtx8000_207ca26/` show
Poisson one-shot times larger than the serial CPU reference median.

## Benchmark protocol

Compare like with like: kernel event versus kernel event, and host wall
versus host wall. New GPU-versus-CPU comparisons should use
`cpu_serial_compute` or `cpu_openmp_compute`. Historical CSVs used the
validation-heavy CPU reference. A failed correctness check aborts the
benchmark. The timed driver is `cpp/bench/spmv_benchmark.cpp`.

OpenMP uses static scheduling for regular rows and dynamic scheduling when
the longest row is much longer than the mean. Dynamic scheduling can reduce
imbalance and add overhead. On Slurm, the thread count is capped by
`SLURM_CPUS_PER_TASK` when that variable is set. See
`cpp/include/sparse/cpu_compute.hpp`.

## Tests and sanitizers

CPU and GPU tests cover empty rows, zero nnz, rectangular matrices,
duplicates, unsorted columns, invalid Matrix Market files, and overflow of
Poisson dimensions. Aliasing of `x` and `y` is rejected. Tests live in
`cpp/tests/test_cpu.cpp` and `cpp/tests/test_gpu.cpp`.

Compute Sanitizer memcheck looks for invalid device memory access. Racecheck
looks for shared-memory races. The driver is
`scripts/run_compute_sanitizer.sh`. Sanitizer runs are slower and are not
performance measurements. A skipped GPU test fails a sanitizer job because a
skip is not a pass. Recorded racecheck failures are in
[racecheck_investigation.md](racecheck_investigation.md).
