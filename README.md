# SparseSolveBench

**Benchmarking Sparse Linear Solvers and Preconditioners**

A compact, rigorous, reproducible Python benchmark comparing sparse iterative solvers and preconditioners on controlled 2D PDE discretizations with manufactured solutions. Built with NumPy, SciPy, Matplotlib, and pytest—no external datasets, cloud services, or heavy frameworks.

---

## What It Studies

### 1. Mathematical Problems
Both problems are discretized on the unit square \(\Omega = (0, 1)^2\) with homogeneous Dirichlet boundary conditions \(u = 0\) on \(\partial\Omega\), uniform interior grid size \(n \times n\), spacing \(h = 1/(n+1)\), and \(N = n^2\) unknowns:

- **2D Poisson equation (SPD):** \(-\nabla^2 u = f\), discretized with the 5-point centered finite-difference stencil (\(\mathrm{nnz} = 5n^2 - 4n\), \(\kappa_2(A) = \mathcal{O}(N)\)).
- **2D convection–diffusion equation (nonsymmetric):** \(-\varepsilon \nabla^2 u + \mathbf{v} \cdot \nabla u = f\) with \(\mathbf{v} = (1.0, 0.5)\), tested in three regimes:
  - `convdiff_upwind_mod`: \(\varepsilon = 0.05\), first-order upwind
  - `convdiff_upwind_strong`: \(\varepsilon = 0.005\), first-order upwind
  - `convdiff_centered_hard`: \(\varepsilon = 0.002\), second-order centered (cell Péclet number \(\mathrm{Pe}_h > 2\), loss of diagonal dominance)

Both families use the smooth multi-mode manufactured solution \(u^*(x, y) = \sin(\pi x)\sin(\pi y) + 0.5\sin(3\pi x)\sin(2\pi y) + x(1-x)y(1-y)e^x\), avoiding degenerate single-eigenmode convergence.

### 2. Why Sparse Iterative Methods Matter
PDE discretizations yield huge matrices where almost all entries are zero (here \(\le 5\) nonzeros per row). Dense direct solvers cost \(\mathcal{O}(N^3)\) flops and \(\mathcal{O}(N^2)\) memory, which quickly becomes prohibitive. Sparse iterative (Krylov subspace) methods rely only on sparse matrix–vector products (\(\mathcal{O}(\mathrm{nnz})\)) and \(\mathcal{O}(N)\) vector storage, scaling naturally to large 2D and 3D problems.

### 3. When CG vs. GMRES Is Appropriate
- **Conjugate Gradient (CG):** Requires a **symmetric positive definite (SPD)** matrix. It is mathematically optimal in the \(A\)-norm, uses short recurrences (\(\mathcal{O}(N)\) memory), and is the method of choice for Poisson and elliptic SPD systems.
- **GMRES:** Works for **general nonsymmetric** (and indefinite) matrices by minimizing the residual 2-norm over the Krylov subspace. Restarted `GMRES(m)` (here `m = 50`) caps memory and orthogonalization cost, at the price of slower convergence if many restarts are required.

### 4. What Preconditioning Does
Preconditioning transforms \(A x = b\) into an equivalent system (e.g., left-preconditioned \(M A x = M b\) with \(M \approx A^{-1}\)) that has a more favorable eigenvalue clustering or smaller condition number, reducing Krylov iterations. The engineering trade-off is **setup cost + per-iteration application cost + memory fill-in** versus **iterations saved**.

- **Jacobi:** \(M = \mathrm{diag}(A)^{-1}\). Minimal \(\mathcal{O}(N)\) cost, effective when diagonal entries vary widely; **no-op in iteration count** when `diag(A)` is constant (as confirmed below).
- **ILU (`scipy.sparse.linalg.spilu`):** Approximate sparse LU factorization with threshold dropping (`drop_tol`) and pivoting (`fill_factor`). Much stronger than Jacobi, but incurs significant setup time, memory fill-in, and potential breakdown (handled explicitly as `precond_failed`).

---

## Repository Structure

```text
.
├── src/
│   ├── __init__.py
│   ├── problems.py          # 2D Poisson & convection-diffusion builders + manufactured solution
│   ├── preconditioners.py   # None, Jacobi, ILU (spilu) with explicit failure handling
│   ├── solvers.py           # CG & GMRES wrappers, verified callback counting, timing separation
│   ├── benchmark.py         # Single entry point: runs experiments, writes CSV/JSON, plots figures
│   └── plotting.py          # Matplotlib figure generation from CSV/JSON outputs
├── tests/
│   └── test_sparsesolvebench.py  # 29 pytest checks (symmetry, SPD, accuracy, callbacks, failures)
├── results/
│   ├── benchmark_results.csv     # 64 rows of machine-readable benchmark outputs
│   ├── convergence_traces.json   # Residual histories at n = 128
│   └── environment.json          # OS, CPU, Python, package versions, config
├── figures/                      # Generated PNG plots
├── reports/
│   └── technical_report.md       # Full mathematical and experimental report
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Reproducing the Experiments

### Setup
Requires **Python >= 3.10** (tested on Python 3.12.10 with `numpy==2.5.5`, `scipy==1.18.1`, `matplotlib==3.11.2`, `pytest==9.2.0`).

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Run Tests (1 command)
```bash
pytest
```

### Run Full Benchmark & Regenerate All Figures (1 command)
```bash
python -m src.benchmark
```
Optional flags: `--warmup 1 --repeats 3 --skip-plots`.

---

## Summary of Measured Results

Measured on Windows 11, Intel Core i5-11300H (4 cores / 8 logical, under concurrent background CPU load), Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1 (`rtol = 1e-8`, `atol = 0.0`, 1 warm-up, median of 3 timed repeats; `Total` is the sum of independently timed median setup and median solve times). All 64 configurations converged with true relative residual `||b - Ax||_2 / ||b||_2 < 1e-8`. Note that `rel_solution_error` in `results/benchmark_results.csv` measures total error `||x - u*||_2 / ||u*||_2` against the continuous manufactured PDE solution (discretization + algebraic error), while pure algebraic accuracy is verified separately in `pytest`. See `reports/technical_report.md` and `results/benchmark_results.csv` for full tables.

| Problem / Regime | \(n\) (\(N\)) | Solver | Preconditioner | Iterations | Setup (ms) | Solve (ms) | Total (ms) | Fill ratio |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `poisson` | 192 (36,864) | CG | `none` | 452 | 0.00 | 865.57 | 865.57 | — |
| `poisson` | 192 (36,864) | CG | `jacobi` | 452 | 1.64 | 905.43 | 907.07 | 0.20× |
| `convdiff_upwind_mod` | 128 (16,384) | GMRES(50) | `none` | 639 | 0.00 | 4410.52 | 4410.52 | — |
| `convdiff_upwind_mod` | 128 (16,384) | GMRES(50) | `jacobi` | 639 | 0.85 | 4501.41 | 4502.27 | 0.20× |
| `convdiff_upwind_mod` | 128 (16,384) | GMRES(50) | `ilu_loose` | 29 | 133.97 | 187.40 | 321.37 | 5.47× |
| `convdiff_upwind_mod` | 128 (16,384) | GMRES(50) | `ilu_tight` | 5 | 166.16 | 40.46 | 206.62 | 11.93× |
| `convdiff_upwind_strong` | 128 (16,384) | GMRES(50) | `none` | 745 | 0.00 | 4996.53 | 4996.53 | — |
| `convdiff_upwind_strong` | 128 (16,384) | GMRES(50) | `ilu_loose` | 12 | 103.03 | 89.98 | 193.00 | 5.53× |
| `convdiff_upwind_strong` | 128 (16,384) | GMRES(50) | `ilu_tight` | 4 | 115.46 | 29.56 | 145.02 | 8.89× |
| `convdiff_centered_hard` | 96 (9,216) | GMRES(50) | `none` | 910 | 0.00 | 1079.19 | 1079.19 | — |
| `convdiff_centered_hard` | 96 (9,216) | GMRES(50) | `ilu_loose` | 6 | 50.39 | 18.27 | 68.66 | 5.37× |
| `convdiff_centered_hard` | 96 (9,216) | GMRES(50) | `ilu_tight` | 3 | 59.68 | 12.14 | 71.82 | 7.24× |

**Key takeaways:**
- **Jacobi produces zero iteration reduction** on all constant-coefficient uniform-grid problems because `diag(A)` is constant (so \(D^{-1}\) is a scalar multiple of \(I\)), adding slight runtime overhead on larger grids.
- **Poisson CG scales as \(\mathcal{O}(N^{1/2})\)** in iterations (`37 → 74 → 149 → 300` as \(n\) doubles from 16 to 128) and achieves \(\mathcal{O}(h^2)\) PDE discretization error.
- **ILU cuts GMRES iterations drastically** (down to 3–29 inner iterations, achieving 7.0×–39.7× total-time speedup—including ILU setup and CSR-to-CSC conversion—over unpreconditioned SciPy GMRES(50) on the tested hardware), **but setup dominates ILU cost** (46%–86% of total time for `ilu_tight`). In 12 of the 26 ILU rows, SciPy's adaptive inner tolerance `ptol` triggered 1 early restart (2 outer cycles) despite fewer than 50 inner iterations. On `convdiff_centered_hard` (\(n = 64, 96\)), `ilu_loose` beats `ilu_tight` in total runtime because extra factorization time outweighs saving 2–3 iterations.
- **SciPy baseline caveat:** `scipy.sparse.linalg.gmres` runs its Arnoldi loop in Python while `spilu` runs in compiled C (SuperLU), amplifying ILU's apparent speedup compared to a fully compiled C++/CUDA GMRES implementation.

---

## Implemented vs. Future Work

- **Implemented:** 2D Poisson and convection–diffusion (upwind & centered) builders with manufactured solution; CG and restarted GMRES(50) wrappers; Jacobi and ILUTP (`spilu`) preconditioners with explicit failure handling; verified SciPy 1.18.1 callback counting (including directly measured `outer_cycles` and `restarts`); separated setup/solve median timing; 29 pytest unit tests; CSV/JSON outputs; 7 Matplotlib figures; technical report.
- **Future work (not implemented):** Variable-coefficient/anisotropic PDEs (where Jacobi helps); Incomplete Cholesky and AMG for CG; right-preconditioned GMRES and BiCGSTAB; 3D and unstructured meshes; multi-RHS preconditioner amortization; compiled C++/CUDA/OpenMP backend comparison.

## Variable-coefficient diffusion extension

Run `python -m src.variable_benchmark` from the repository root. This writes
`results/variable_diffusion.csv` for 24 configurations. The model is
`-div(a grad u) = f` on the unit square with homogeneous Dirichlet boundaries,
where `a(x,y) = 1 + c*x` and c is 0, 9 or 99. Shared face coefficients give a
symmetric positive definite finite-difference operator. The forcing is derived
from the same continuous manufactured solution used by the Poisson experiment.
Compare CG with and without Jacobi at relative tolerance 1e-10.

At n=96, c=9, CG took 539 iterations without Jacobi and 348 with it.
At c=99, counts were 678 and 366. At c=0 both took 264.
These are observations for this coefficient family and tolerance. Timings in
the extension are exploratory, with three solve repeats and a single setup
measurement. They should not be compared directly with the original Windows run.
