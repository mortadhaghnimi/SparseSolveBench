# SparseSolveBench: Technical Report

**Author:** Prepared for the Gene Golub SIAM Summer School 2027 application  
**Date:** December 18, 2026  
**Code & Artifacts:** `src/`, `tests/`, `results/benchmark_results.csv`, `results/environment.json`, `figures/`

---

## 1. Objective

SparseSolveBench is a compact, reproducible benchmark comparing sparse iterative linear solvers and preconditioners on two canonical 2D partial differential equation (PDE) discretizations:

1. **2D Poisson equation** (symmetric positive definite, SPD) solved with **Conjugate Gradient (CG)** using no preconditioning and Jacobi preconditioning.
2. **2D convection–diffusion equation** (genuinely nonsymmetric) solved with **restarted GMRES(50)** using no preconditioning, Jacobi, and two incomplete LU (ILU) configurations (`ilu_loose` and `ilu_tight`).

The goal is not to fabricate speedups, but to measure iteration counts, true residuals, discretization errors, memory fill-in, and separate setup vs. solve costs with strict experimental discipline—including documenting cases where preconditioning provides no benefit or slows down execution.

---

## 2. Mathematical Formulation

Both problem families are posed on the unit square \(\Omega = (0, 1)^2\) with homogeneous Dirichlet boundary conditions \(u = 0\) on \(\partial\Omega\). We discretize \(\Omega\) using a uniform \(n \times n\) interior grid with spacing \(h = 1 / (n + 1)\), total degrees of freedom \(N = n^2\), and coordinates \(x_i = i h\), \(y_j = j h\) for \(i, j = 1, \dots, n\).

### 2.1 Problem Family A: 2D Poisson Equation

\[
-\nabla^2 u(x, y) = f(x, y) \quad \text{in } (0, 1)^2, \qquad u = 0 \quad \text{on } \partial\Omega.
\]

Using the standard 5-point second-order centered finite-difference stencil, the assembled matrix is

\[
A = \frac{1}{h^2}\left(I_n \otimes T_n + T_n \otimes I_n\right), \qquad T_n = \mathrm{tridiag}(-1, 2, -1) \in \mathbb{R}^{n \times n},
\]

stored in Compressed Sparse Row (CSR) format with \(\mathrm{nnz}(A) = 5n^2 - 4n\). The matrix \(A\) is symmetric and strictly positive definite with known eigenvalues

\[
\lambda_{p,q} = \frac{4}{h^2}\left(\sin^2\frac{p\pi h}{2} + \sin^2\frac{q\pi h}{2}\right), \qquad p, q = 1, \dots, n,
\]

giving spectral condition number \(\kappa_2(A) = \mathcal{O}(h^{-2}) = \mathcal{O}(N)\).

### 2.2 Problem Family B: 2D Convection–Diffusion Equation

\[
-\varepsilon \nabla^2 u + \mathbf{v} \cdot \nabla u = f \quad \text{in } (0, 1)^2, \qquad u = 0 \quad \text{on } \partial\Omega,
\]

with constant diffusion \(\varepsilon > 0\) and convection velocity \(\mathbf{v} = (1.0, 0.5)\). Diffusion is discretized with the 5-point centered stencil. For convection, we test two schemes:

- **First-order upwind** (backward differences for \(v_x, v_y > 0\)): preserves diagonal dominance and the M-matrix property for any cell Péclet number \(\mathrm{Pe}_h = \max(|v_x|, |v_y|) h / \varepsilon\), at the cost of \(\mathcal{O}(h)\) accuracy (artificial numerical diffusion).
- **Second-order centered**: \(\mathcal{O}(h^2)\) accurate, but loses diagonal dominance when \(\mathrm{Pe}_h > 2\), making the linear system more difficult and potentially oscillatory on coarse grids.

We evaluate three controlled regimes:

| Regime | \(\varepsilon\) | Scheme | Grid sizes \(n\) | \(\mathrm{Pe}_h\) range |
| :--- | :---: | :---: | :---: | :---: |
| `convdiff_upwind_mod` | 0.05 | Upwind | 16, 32, 64, 96, 128 | 1.18 to 0.16 |
| `convdiff_upwind_strong` | 0.005 | Upwind | 16, 32, 64, 96, 128 | 11.76 to 1.55 |
| `convdiff_centered_hard` | 0.002 | Centered | 32, 64, 96 | 15.15 to 5.15 |

### 2.3 Manufactured Solution

To avoid degenerate 1-iteration convergence (a single sine mode \(\sin(\pi x)\sin(\pi y)\) is an exact eigenvector of the 5-point discrete Laplacian), we use the smooth multi-mode manufactured solution

\[
u^*(x, y) = \sin(\pi x)\sin(\pi y) + 0.5\sin(3\pi x)\sin(2\pi y) + x(1-x)y(1-y)e^x,
\]

which vanishes identically on \(\partial\Omega\). The polynomial–exponential term excites all discrete Fourier modes. The right-hand side \(b\) is computed from the exact analytic PDE operator applied to \(u^*\). Consequently, the reported `rel_solution_error` \(= \|x - u^*\|_2 / \|u^*\|_2\) measures the **combined discretization and algebraic error**; once the algebraic residual is driven below `1e-8`, `rel_solution_error` is dominated by finite-difference discretization error (\(\mathcal{O}(h^2)\) for Poisson and centered convection–diffusion; \(\mathcal{O}(h)\) for upwind). Pure algebraic accuracy on `b = A @ x_true` is verified separately in the `pytest` suite.

---

## 3. Solver, Preconditioner, and Benchmarking Methodology

### 3.1 Solver and Preconditioner Choices

- **CG (`scipy.sparse.linalg.cg`):** Optimal Krylov method for SPD systems in the \(A\)-norm, requiring \(\mathcal{O}(N)\) memory and \(\mathcal{O}(\mathrm{nnz})\) work per iteration. Its iteration count scales as \(\mathcal{O}(\sqrt{\kappa_2(A)})\).
- **GMRES (`scipy.sparse.linalg.gmres`, left-preconditioned, `restart=50`):** Minimizes the 2-norm of the preconditioned residual over the Krylov subspace for general nonsymmetric systems. Restarting at 50 bounds memory and orthogonalization cost, though it can slow convergence when many cycles are needed.
- **Jacobi:** Diagonal scaling \(M = D^{-1}\). Cheap \(\mathcal{O}(N)\) setup and application; explicitly checks for zero or non-finite diagonal entries.
- **ILU (`scipy.sparse.linalg.spilu`, SuperLU ILUTP):** Incomplete LU factorization with threshold pivoting and dropping. Two settings are tested:
  - `ilu_loose`: `drop_tol=1e-2`, `fill_factor=10.0`
  - `ilu_tight`: `drop_tol=1e-4`, `fill_factor=20.0`
  - Failures (`RuntimeError`, `ValueError`, `MemoryError`, e.g., exact zero pivot or fill exhaustion) are caught and recorded explicitly as `precond_failed` without aborting the sweep. Setup timing starts from the CSR matrix and includes the CSC conversion required by `spilu`.

### 3.2 Tolerances and Verified Callback Counting (SciPy 1.18.1)

All runs use `rtol = 1e-8` and `atol = 0.0` (with zero initial guess `x0 = 0`). Limits are `maxiter = 5000` for CG and `maxiter = 100` outer restart cycles (up to 5,000 inner Arnoldi iterations) for GMRES(50).

Callback semantics in SciPy 1.18.1 were inspected and codified in unit tests (`tests/test_sparsesolvebench.py`):

- `cg` invokes `callback(xk)` once per iteration (0 times if `x0` already satisfies tolerance). Per SciPy 1.18.1 source, `cg` checks the recursively updated residual using strict `<`: `||r||_2 < max(rtol * ||b||_2, atol)`.
- `gmres` with `callback_type='pr_norm'` invokes `callback(presid / bnrm2)` once per **inner** Arnoldi iteration while keeping `maxiter` as **outer** cycles (matching no-callback `gmres`). We explicitly avoid `callback_type='legacy'` because it changes `maxiter` semantics to count inner iterations.
- **SciPy `gmres` residual and restart semantics:** `gmres` passes `pr_norm = ||M(b - A x_k)||_2 / ||b||_2` (normalized by the *unpreconditioned* \(\|b\|_2\), not \(\|M b\|_2\)), while testing final convergence against the recomputed true residual `||b - A x||_2 <= max(rtol * ||b||_2, atol)`. Moreover, `gmres` uses an adaptive inner tolerance `ptol`; when `presid <= ptol` triggers an early exit from the inner Arnoldi loop *before* `restart` steps, yet the outer true-residual check fails, SciPy starts a new outer cycle early with a tightened `ptol`. Therefore, `ceil(iterations / restart)` can undercount outer cycles. We measure `outer_cycles` directly using a separate untimed deterministic pass with `callback_type='x'`, report `restarts = max(0, outer_cycles - 1)`, and verify the true relative residual \(\|b - A x\|_2 / \|b\|_2\) post-solve.

### 3.3 Timing Protocol and Environment

For every configuration, we run:
1. One diagnostic pass (with callback) to record status, exact iteration count, true residual, solution error, and (at \(n = 128\)) full residual history.
2. `n_warmup = 1` untimed warm-up pass.
3. `n_repeats = 3` timed repetitions for preconditioner setup and `n_repeats = 3` timed repetitions for the solve **without** any Python callback (to exclude callback overhead). Reported `total_time_median_s` is `setup_time_median_s + solve_time_median_s` (the sum of two independently timed medians, not the median of paired sums). Note: if a run fails to converge (`maxiter`), the harness automatically reduces timed repetitions to `1` (`n_warmup = 0`) to avoid repeating stalled solves; none of the 64 runs hit `maxiter`.

**Grid-size and repetition note:** An initial draft with \(n=256\) (Poisson), \(n=160\) (convection–diffusion), and 5 repeats exceeded 5 minutes on the host laptop under concurrent background CPU load; grid sizes were trimmed to \(n \le 192\) (Poisson), \(n \le 128\) (upwind convection–diffusion), \(n \le 96\) (centered convection–diffusion), and `n_repeats = 3` (174 s total wall time).

**Hardware & software (`results/environment.json`):**
- OS: Windows 11 (`10.0.26300-SP0`), AMD64, Intel Core i5-11300H (4 cores / 8 logical processors)
- Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, pytest 9.2.0

---

## 4. Results and Analysis

All 64 benchmark configurations converged (`rel_true_residual < 1e-8`). Full data are in `results/benchmark_results.csv`.

### 4.1 Problem Family A: 2D Poisson (CG)

| \(n\) | \(N\) | `nnz` | Precond | Iterations | True rel. residual | Rel. PDE error | Total median (ms) | Jacobi / None |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 16 | 256 | 1,216 | `none` | 37 | `6.74e-09` | `9.10e-03` | 1.98 | — |
| 16 | 256 | 1,216 | `jacobi` | 37 | `6.74e-09` | `9.10e-03` | 1.73 | 0.87× |
| 32 | 1,024 | 4,992 | `none` | 74 | `8.81e-09` | `2.39e-03` | 4.23 | — |
| 32 | 1,024 | 4,992 | `jacobi` | 74 | `8.81e-09` | `2.39e-03` | 6.57 | 1.55× |
| 64 | 4,096 | 20,224 | `none` | 149 | `7.93e-09` | `6.16e-04` | 17.47 | — |
| 64 | 4,096 | 20,224 | `jacobi` | 149 | `7.93e-09` | `6.16e-04` | 17.03 | 0.97× |
| 96 | 9,216 | 45,696 | `none` | 224 | `9.05e-09` | `2.76e-04` | 39.51 | — |
| 96 | 9,216 | 45,696 | `jacobi` | 224 | `9.05e-09` | `2.76e-04` | 43.23 | 1.09× |
| 128 | 16,384 | 81,408 | `none` | 300 | `9.27e-09` | `1.56e-04` | 301.19 | — |
| 128 | 16,384 | 81,408 | `jacobi` | 300 | `9.27e-09` | `1.56e-04` | 392.88 | 1.30× |
| 192 | 36,864 | 183,552 | `none` | 452 | `9.62e-09` | `6.98e-05` | 865.57 | — |
| 192 | 36,864 | 183,552 | `jacobi` | 452 | `9.62e-09` | `6.98e-05` | 907.07 | 1.05× |

**Key findings:**
- **Observed \(\mathcal{O}(N^{1/2})\) iteration scaling:** Doubling \(n\) roughly doubles CG iterations (`37 → 74 → 149 → 300`; `96 → 192`: `224 → 452`), matching the theoretical \(\mathcal{O}(\sqrt{\kappa_2(A)})\) bound.
- **Exact \(\mathcal{O}(h^2)\) discretization convergence:** `rel_solution_error` drops by a factor of ~4 per grid doubling (`9.10e-3 → 2.39e-3 → 6.16e-4 → 1.56e-4`).
- **Why Jacobi gives zero iteration reduction:** On a uniform grid with constant coefficients, every diagonal entry of \(A\) is identically \(4/h^2\). Thus \(M = D^{-1} = \frac{h^2}{4} I\) is a scalar multiple of the identity and leaves the Krylov subspace invariant. Both methods produce identical iteration counts and overlapping residual curves (`figures/poisson_convergence.png`). On larger grids, Jacobi adds vector-scaling overhead (1.05×–1.30× slower at \(n = 96, 128, 192\)).

![Poisson runtime](../figures/poisson_runtime.png)
![Poisson iterations](../figures/poisson_iterations.png)

### 4.2 Problem Family B: 2D Convection–Diffusion (GMRES(50))

Selected representative rows (largest grid per regime, plus \(n = 16\) for `convdiff_upwind_mod`):

| Regime | \(n\) | Precond | Inner it. (cycles / restarts) | Setup (ms) | Solve (ms) | Total (ms) | Setup % | Fill ratio | Total speedup vs. SciPy GMRES | True rel. res. |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `upwind_mod` | 16 | `none` | 51 (2 / 1) | 0.00 | 32.25 | 32.25 | 0.0% | — | 1.00× | `9.21e-09` |
| `upwind_mod` | 16 | `ilu_loose` | 6 (1 / 0) | 0.83 | 1.69 | 2.52 | 32.9% | 3.60× | 12.77× | `2.18e-09` |
| `upwind_mod` | 16 | `ilu_tight` | 3 (1 / 0) | 0.85 | 0.67 | 1.53 | 56.0% | 4.71× | 21.14× | `1.31e-11` |
| `upwind_mod` | 128 | `none` | 639 (13 / 12) | 0.00 | 4410.52 | 4410.52 | 0.0% | — | 1.00× | `9.83e-09` |
| `upwind_mod` | 128 | `jacobi` | 639 (13 / 12) | 0.85 | 4501.41 | 4502.27 | 0.02% | 0.20× | 0.98× | `9.83e-09` |
| `upwind_mod` | 128 | `ilu_loose` | 29 (2 / 1) | 133.97 | 187.40 | 321.37 | 41.7% | 5.47× | 13.72× | `4.74e-09` |
| `upwind_mod` | 128 | `ilu_tight` | 5 (2 / 1) | 166.16 | 40.46 | 206.62 | 80.4% | 11.93× | 21.35× | `1.45e-09` |
| `upwind_strong` | 128 | `none` | 745 (15 / 14) | 0.00 | 4996.53 | 4996.53 | 0.0% | — | 1.00× | `8.79e-09` |
| `upwind_strong` | 128 | `ilu_loose` | 12 (2 / 1) | 103.03 | 89.98 | 193.00 | 53.4% | 5.53× | 25.89× | `1.33e-09` |
| `upwind_strong` | 128 | `ilu_tight` | 4 (1 / 0) | 115.46 | 29.56 | 145.02 | 79.6% | 8.89× | 34.45× | `2.03e-10` |
| `centered_hard` | 96 | `none` | 910 (19 / 18) | 0.00 | 1079.19 | 1079.19 | 0.0% | — | 1.00× | `9.98e-09` |
| `centered_hard` | 96 | `ilu_loose` | 6 (2 / 1) | 50.39 | 18.27 | 68.66 | 73.4% | 5.37× | 15.72× | `7.49e-10` |
| `centered_hard` | 96 | `ilu_tight` | 3 (1 / 0) | 59.68 | 12.14 | 71.82 | 83.1% | 7.24× | 15.03× | `2.67e-11` |

*(Total speedup compares `total_time_median_s`—including ILU setup and CSR-to-CSC conversion—against unpreconditioned SciPy `gmres(..., restart=50)` on the host laptop under concurrent CPU load.)*

**Key findings:**
- **Jacobi again matches `none` in iterations:** Because \(\varepsilon\) and \(\mathbf{v}\) are spatially constant, the diagonal of \(A\) is constant in every convection–diffusion regime (`4ε/h² + (|vx|+|vy|)/h` for upwind; `4ε/h²` for centered). Thus Jacobi produces the exact same iteration counts as `none` across all grids (e.g., 639, 745, 910).
- **ILU collapses iteration counts (with occasional early restarts):** Unpreconditioned GMRES(50) requires 36–910 inner iterations (up to 19 outer cycles / 18 restarts). ILU solves every case in **3–29 inner iterations** (1–2 outer cycles). Notably, in **12 of the 26** ILU rows (9 `ilu_loose`, 3 `ilu_tight`), SciPy's adaptive inner tolerance `ptol` triggered an early exit before 50 steps and the outer true-residual check failed, forcing 1 early restart (2 outer cycles) despite `iterations < 50`.
- **Setup dominates ILU runtime:** For `ilu_tight`, factorization accounts for **46.0%–86.0%** of total runtime (e.g., 80.4% at `upwind_mod n=128`, 86.0% at `centered_hard n=64`).
- **When tighter ILU loses to looser ILU:** On `convdiff_centered_hard` at \(n=64\) (26.75 ms vs 32.09 ms) and \(n=96\) (68.66 ms vs 71.82 ms), and on `convdiff_upwind_strong` at \(n=32\) (7.17 ms vs 10.57 ms), `ilu_loose` is faster overall than `ilu_tight`. The extra setup cost of `ilu_tight` outweighs saving only 2–3 GMRES iterations.
- **Memory fill-in trade-off:** At `upwind_mod n=128`, `ilu_tight` stores `971,468` nonzeros (**11.93×** `nnz(A)`), compared to `445,381` (**5.47×**) for `ilu_loose`.
- **High-Péclet centered scheme (`centered_hard`):** Despite \(\mathrm{Pe}_h\) up to 15.15 (loss of diagonal dominance), `spilu` did not fail on any grid because SuperLU applies threshold partial pivoting (`diag_pivot_thresh=0.1` by default) and keeps modest fill (5.4×–7.8×). Upwind vs. centered discretization accuracy is also visible: at \(n=64\), `centered_hard` achieves `rel_solution_error = 1.65e-3` (vs `8.73e-2` for `upwind_strong`) because the manufactured solution \(u^*\) is smooth with no sharp boundary layer.

![ConvDiff runtime](../figures/convdiff_runtime.png)
![ConvDiff iterations](../figures/convdiff_iterations.png)
![ConvDiff time breakdown](../figures/convdiff_time_breakdown.png)
![ConvDiff convergence](../figures/convdiff_convergence.png)

*(Note on `convdiff_convergence.png`: the vertical shift of the Jacobi curve reflects SciPy's `pr_norm = ||M(b - A x_k)||_2 / ||b||_2` scaling by `1 / diag(A)` rather than `1 / ||M b||_2`.)*

---

## 5. When Do ILU Setup Costs Outweigh Its Benefits?

In our 2D single-RHS SciPy experiments, ILU outperformed unpreconditioned SciPy GMRES(50) on every tested grid (7.0×–39.7× total-time speedup, including ILU setup and CSR-to-CSC conversion). However, four caveats explain why ILU setup frequently outweighs its benefit in other settings (and why these speedups should not be treated as universal):

1. **Over-tight dropping tolerances (already observed here):** On `centered_hard` (\(n=64, 96\)), paying extra setup time for `drop_tol=1e-4` instead of `1e-2` increased total runtime while saving only 2–3 iterations.
2. **Well-conditioned systems or loose tolerances:** If unpreconditioned GMRES converges in tens of iterations (or `rtol = 1e-2`), the fixed factorization overhead exceeds the solve time saved—unless the same ILU factor is reused across **multiple right-hand sides** (e.g., implicit time stepping with a constant Jacobian).
3. **3D problems and memory limits:** In 3D, sparse LU/ILU fill-in grows much faster than in 2D (for optimal nested-dissection ordering, exact LU requires \(\mathcal{O}(N^{4/3})\) nonzeros and \(\mathcal{O}(N^2)\) flops in 3D vs. \(\mathcal{O}(N \log N)\) nonzeros and \(\mathcal{O}(N^{3/2})\) flops in 2D), causing both factorization time and memory footprint to grow rapidly.
4. **Python loop overhead vs. compiled C:** `scipy.sparse.linalg.gmres` executes its Arnoldi iteration loop in Python, while `spilu` runs in compiled C (SuperLU). At small \(n\) (e.g., `n=16`, 51 GMRES iterations in 32.25 ms), Python dispatch overhead inflates the baseline runtime and exaggerates ILU's speedup relative to a fully compiled C++/CUDA GMRES implementation.

---

## 6. Limitations and Future Work

### Implemented Limitations
- **Constant coefficients:** Constant-diagonal matrices make Jacobi a scalar multiple of \(I\). Variable-coefficient diffusion (\(-\nabla \cdot (k(x,y)\nabla u) = f\)) would provide a nontrivial test where Jacobi genuinely reduces iterations.
- **2D structured grids only:** 3D problems and unstructured finite-element meshes are not included.
- **Single-RHS timing without reuse:** Setup cost is charged to one solve; reuse across \(k\) right-hand sides is not benchmarked.
- **Host load & runtime jump:** Benchmarks ran on a 4-core laptop with concurrent background Python jobs and `n_repeats = 3`. The sharp runtime jump between \(n = 96\) and \(n = 128\) (e.g., Poisson `none` 39.5 ms → 301.2 ms) reflects both cache-capacity effects and background CPU contention; iteration counts and residuals are deterministic and unaffected.
- **ILU failure cases:** `spilu` succeeded on all 26 ILU benchmark rows (13 convection–diffusion grids × 2 ILU settings); failure handling is verified in `pytest` on singular matrices rather than triggered by a naturally singular benchmark PDE.

### Natural Extensions (Not Implemented)
- Variable-coefficient / anisotropic Poisson to demonstrate nontrivial Jacobi preconditioning.
- Symmetric preconditioners for CG: Incomplete Cholesky (IC) and Algebraic Multigrid (AMG, e.g., PyAMG) for mesh-independent \(\mathcal{O}(1)\) iterations.
- Right-preconditioned FGMRES / GMRES (minimizing the true residual directly) and BiCGSTAB.
- 3D scaling and multi-RHS amortization analysis.
- Compiled C++/CUDA/OpenMP backend comparison to eliminate Python Arnoldi-loop overhead and study memory-bandwidth-bound sparse triangular solves (`SpTRSV`).
