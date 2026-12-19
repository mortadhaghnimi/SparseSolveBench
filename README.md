# SparseSolveBench
[![Numerical Tests](https://github.com/mortadhaghnimi/SparseSolveBench/actions/workflows/tests.yml/badge.svg)](https://github.com/mortadhaghnimi/SparseSolveBench/actions/workflows/tests.yml)

A reproducible benchmark of sparse linear solvers and preconditioners for two-dimensional PDEs. The experiments compare convergence, setup cost, solve time and factorization fill using controlled problems with known manufactured solutions.

Built with Python, NumPy and SciPy. The focus is on interpreting solver behavior and reproducing the measurements on a local machine.

## Results at a glance

The baseline contains 64 configurations for Poisson and convection–diffusion problems. A separate variable-coefficient experiment adds 24 configurations.

For variable diffusion on a 96 × 96 interior grid, CG required the following iterations at a relative tolerance of 1e-10.

| Coefficient parameter c | No preconditioner | Jacobi |
| --- | ---: | ---: |
| 0 | 264 | 264 |
| 9 | 539 | 348 |
| 99 | 678 | 366 |

The coefficient is a(x, y) = 1 + cx. At c = 99, Jacobi reduced the iteration count by about 46% for this manufactured problem. The constant-coefficient case provides a useful control. Results depend on the problem, right-hand side and tolerance.

![Convection–diffusion convergence](figures/convdiff_convergence.png)

## Experiments

- **Poisson:** five-point finite differences on a uniform square grid with homogeneous Dirichlet boundaries. CG is tested with and without Jacobi.
- **Convection–diffusion:** upwind and centered discretizations of a nonsymmetric operator. Restarted GMRES is compared with no preconditioner, Jacobi and two ILU settings.
- **Variable diffusion:** a conservative face-flux discretization of `-div(a grad u) = f`. Shared face coefficients preserve symmetry. Positive coefficients and homogeneous Dirichlet boundaries give an SPD system suitable for CG.

The forcing terms are derived from a smooth manufactured solution. The benchmark records true residuals and solution errors. For the baseline, setup and solve times are reported separately, along with ILU fill and GMRES restart counts.

## Run locally

Requires Python 3.10 or later.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell, instead
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

Run from the repository root.

```bash
# Baseline benchmark and figures
python -m src.benchmark

# Separate variable-coefficient experiment
python -m src.variable_benchmark
```

The benchmark writes outputs under `results/` and may overwrite the checked-in measurements. Copy those files first if you want to retain the original run. Timing depends on hardware, library versions and background load.

## Results and documentation

- [Baseline results](results/benchmark_results.csv) and [environment](results/environment.json)
- [Convergence traces](results/convergence_traces.json)
- [Variable-coefficient results](results/variable_diffusion.csv) and [experiment notes](reports/variable_diffusion.md)
- [Technical report](reports/technical_report.md) and [final review](FINAL_REVIEW.md)
- [Time breakdown](figures/convdiff_time_breakdown.png) and [Poisson iterations](figures/poisson_iterations.png)

The baseline timings were collected on a four-core Windows laptop under concurrent CPU load. Baseline total time is the sum of independently measured median setup and solve times. ILU setup includes conversion to CSC. The variable-coefficient timings use a separate procedure and should not be compared directly with the baseline timings.

## Project layout

```text
src/                    Problem builders, solvers and benchmark runners
tests/                  Numerical and regression tests
results/                CSV and JSON outputs
figures/                Generated plots
reports/                Mathematical and experimental notes
```

## Scope

The experiments use structured 2D grids and manufactured solutions. They do not test nonlinear multiphysics systems or establish performance on distributed hardware. ILU results reflect the SciPy implementation and the tested machine. Future work could include anisotropic operators, multigrid, multiple right-hand sides and compiled backends.
