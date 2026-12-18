# Final Review & Verification Summary — SparseSolveBench

**Date:** December 18, 2026  
**Scope:** Senior numerical linear algebra & scientific software audit prior to packaging `SparseSolveBench_SIAM_Final.zip`.

---

## 1. Issues Found and Fixes Applied

1. **Misnamed and undercounted GMRES `outer_restarts` metric (`src/solvers.py`, `src/plotting.py`, `results/benchmark_results.csv`):**
   - *Issue:* Previously, `outer_restarts` was computed as `ceil(iterations / restart)`. This was both misnamed (1 outer cycle means 0 restarts) and mathematically inaccurate when SciPy's adaptive inner tolerance `ptol` exits an inner Arnoldi loop early (`presid <= ptol`) while the outer true-residual check (`rnorm <= atol`) fails, triggering an extra outer cycle. Inspecting all 52 GMRES rows via `callback_type='x'` revealed **12/26 ILU rows** (9 `ilu_loose`, 3 `ilu_tight`) actually executed **2 outer cycles (1 restart)** despite `iterations < 50`.
   - *Fix:* Replaced `outer_restarts` with `outer_cycles` (measured directly via a separate untimed deterministic `callback_type='x'` pass) and `restarts = max(0, outer_cycles - 1)`. Updated `results/benchmark_results.csv` to the exact schema and verified counts while preserving all valid timed measurements. Corrected `reports/technical_report.md` (which had claimed ILU "never even triggered a restart").
2. **Arithmetic typo in ILU row count (`reports/technical_report.md`):**
   - *Issue:* Section 6 stated `spilu` succeeded on "36 ILU benchmark rows"; the actual count is **26** (13 convection–diffusion grids × 2 ILU settings).
   - *Fix:* Corrected to 26.
3. **Missing runtime guard against applying CG to nonsymmetric systems or ILU (`src/solvers.py`):**
   - *Issue:* `benchmark.py` only called CG on Poisson with `none`/`jacobi`, but `benchmark_configuration` did not enforce this programmatically.
   - *Fix:* Added explicit `ValueError` guards rejecting `solver="cg"` when `not system.is_symmetric_expected` or `precond_spec.kind == "ilu"`.
4. **Stricter post-solve residual verification & SciPy source documentation (`src/solvers.py`, `results/convergence_traces.json`):**
   - *Issue:* `cg` stops on strict `<` using the *recursively updated* residual `r`, whereas `gmres` stops on `<=` using the recomputed true residual `b - A x`. Also, `gmres` `pr_norm` divides `||M(b - A x_k)||_2` by the *unpreconditioned* `||b||_2`, not `||M b||_2`.
   - *Fix:* Updated `solve_diagnostic` to flag `converged_inexact_residual` if `info == 0` while `||b - A x||_2 / ||b||_2 > max(rtol, atol / ||b||_2)`. Renamed trace metadata `history_type` to `scipy_pr_norm_over_bnrm2` and documented the exact SciPy 1.18.1 source behavior.
5. **Timing, wording, and minor documentation precision (`reports/technical_report.md`, `README.md`, `requirements.txt`):**
   - Documented that `total_time_median_s = setup_time_median_s + solve_time_median_s` is the sum of two independently timed medians (not the median of paired sums).
   - Documented the `n_repeats = 1` cap on non-converged (`maxiter`) runs (none triggered in the 64 rows).
   - Qualified all speedups as **total-time speedup (including ILU setup and CSR-to-CSC conversion) vs. unpreconditioned SciPy GMRES(50)** on the host laptop under concurrent CPU load.
   - Fixed "three caveats" → "four caveats" in Section 5, softened "Exact O(N^{1/2})" → "Observed O(N^{1/2})", qualified 2D/3D exact LU fill-in complexity as *for optimal nested-dissection ordering*, and changed `0.0%` → `0.02%` for `jacobi` setup share at `n=128`.
   - Documented **Python >= 3.10** requirement (due to PEP 604 union syntax) in `requirements.txt` and `README.md`.
   - Clarified in `README.md` that `rel_solution_error` in the CSV is combined discretization + algebraic error against the continuous manufactured solution `u*`.
   - Verified zero machine-specific absolute paths in all project files and relative links for all figures.

---

## 2. Exact Test Results

Executed with `.venv\Scripts\python.exe -m pytest -q` (Python 3.12.10, pytest 9.2.0):
- **29 passed in 3.96s** (includes 3 new regression tests: exact GMRES `outer_cycles`/`restarts` beyond `ceil(it/restart)`, SciPy `pr_norm` unpreconditioned-RHS scaling, and CG rejection of nonsymmetric systems and ILU).

---

## 3. Benchmark Execution Status

- All **64** benchmark rows in `results/benchmark_results.csv` were verified programmatically for consistency (`n_dof = n^2`, `nnz = 5n^2 - 4n`, `h = 1/(n+1)`, `min <= median`, `total = setup + solve`, `fill_ratio = factor_nnz / nnz`, `rel_true_residual < rtol` for all 64 `converged` rows, and trace length equality across all 10 entries in `results/convergence_traces.json`).
- **Valid timings preserved:** Because none of the numerical solver/preconditioner computations or timed loops changed, the valid timing measurements from the completed 64-row run were preserved; only the `outer_restarts` column was replaced with the directly measured deterministic `outer_cycles` and `restarts` counts from `callback_type='x'`.
- Figures were verified and regenerated from the updated CSV schema.

---

## 4. Verified Key Findings

- **Jacobi is a no-op in iterations** on all 19 constant-coefficient uniform-grid problems because `diag(A)` is constant (`D^{-1} = c I`); it matched `none` in exact iteration count everywhere and was slightly slower on larger grids (e.g., Poisson `n=192`: `907.07 ms` vs. `865.57 ms`, `1.05×`).
- **Poisson CG (SPD):** Observed \(\mathcal{O}(N^{1/2})\) iteration scaling (`37 → 74 → 149 → 300` for `n = 16 → 32 → 64 → 128`; `452` at `n = 192`, `N = 36,864`) and \(\mathcal{O}(h^2)\) PDE discretization error (measured order `2.00–2.01`).
- **Convection–diffusion GMRES(50) (nonsymmetric):**
  - ILU reduced inner iterations from `36–910` (`1–19` outer cycles) down to `3–29` (`1–2` outer cycles), yielding `7.04×–39.67×` total-time speedup (including setup and CSR-to-CSC conversion) over unpreconditioned SciPy GMRES(50).
  - Setup time accounted for `46.0%–86.0%` of `ilu_tight` total time, with fill ratio up to `11.93×` (`upwind_mod n=128`).
  - `ilu_loose` beat `ilu_tight` in total runtime on `centered_hard` at `n=64` (`26.75 ms` vs. `32.09 ms`) and `n=96` (`68.66 ms` vs. `71.82 ms`), and on `upwind_strong` at `n=32` (`7.17 ms` vs. `10.57 ms`).
  - Upwind discretization order converged toward `1.0` (`0.88 → 0.97`); centered (`eps=0.002`) achieved order `2.00–2.02` on the smooth manufactured solution despite `Pe_h` up to `15.15`.

---

## 5. Remaining Limitations

- Timings were collected on a 4-core Windows 11 laptop under concurrent background CPU load (`n_repeats = 3`); the `n=96 → 128` runtime jump reflects both cache-capacity effects and CPU contention.
- `scipy.sparse.linalg.gmres` executes its Arnoldi loop in Python while `spilu` runs in compiled C (SuperLU), amplifying ILU's apparent speedup over unpreconditioned GMRES compared to a compiled C++/CUDA baseline.
- Constant-coefficient 2D structured grids only (no variable-coefficient PDEs, 3D grids, AMG/IC, or multi-RHS preconditioner amortization).
- `spilu` succeeded on all 26 ILU benchmark rows (thanks to threshold partial pivoting); failure handling is verified via `pytest` on singular matrices.

---

## 6. Two Accurate CV Bullets

- Built **SparseSolveBench**, a reproducible Python/SciPy benchmark evaluating CG and restarted GMRES(50) across 64 configurations of 2D Poisson (up to \(N = 36{,}864\)) and convection–diffusion PDEs (upwind and centered, \(\mathrm{Pe}_h\) up to 15.15) with manufactured solutions, separated setup/solve median timing, and 29 `pytest` verification tests.
- Quantified preconditioning trade-offs showing Jacobi preserves iteration counts on constant-diagonal 2D stencils while SuperLU ILUTP reduces GMRES(50) iterations from up to 910 to 3–29 (7.0×–39.7× total-time speedup including setup vs. unpreconditioned SciPy GMRES), with factorization taking 46%–86% of tight-ILU runtime and up to 11.9× fill-in.

---

## 7. Exact Reproduction Commands

```powershell
# 1. Create environment and install dependencies (Python >= 3.10)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run test suite
pytest -q

# 3. Run full benchmark and regenerate all figures
python -m src.benchmark
```
