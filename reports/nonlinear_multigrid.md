# Multigrid and a nonlinear problem

This study adds two things to the Python solver work: a geometric multigrid
preconditioner and a Newton–Krylov solver for a nonlinear PDE. It runs on the
CPU with SciPy sparse matrices and does not use the CUDA kernels.

## Problem

The Bratu problem on the unit square, with `u = 0` on the boundary:

```text
-Laplacian(u) - lambda * exp(u) = 0
```

It uses the same 5-point finite-difference Laplacian `A` as the Poisson study.
Solutions exist only up to `lambda` of about 6.81, so `lambda = 6.8` is a hard
case close to that limit.

## Method

**Newton.** Each step solves `J d = -F(u)`, where `F(u) = A u - lambda exp(u)`
and `J = A - lambda diag(exp(u))`. `J` is symmetric and, on the lower solution
branch, positive definite, so CG applies. A step is halved if it does not reduce
the residual enough. The start is `u = 0`. CG stops at a relative residual of
`1e-6` and Newton at `1e-9`.

**Multigrid.** One V-cycle per CG iteration: one damped-Jacobi sweep
(`omega = 0.8`), a correction from a grid with half the points per side, and one
more sweep. Interpolation is bilinear and coarse matrices are `P^T A P`. Grids
have `2^k - 1` points per side, and the 7 x 7 grid is solved directly.

The benchmark compares no preconditioner, Jacobi, multigrid rebuilt from `J` at
every Newton step (`mg`), and multigrid built once from `A` and reused
(`mg_fixed`).

## Results

Bratu, `lambda = 6`. Every run took 4 Newton steps.

| Grid | CG iterations: none | Jacobi | `mg` | `mg_fixed` | Time (ms): none | Jacobi | `mg` | `mg_fixed` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31 x 31 | 180 | 180 | 26 | 27 | 5.9 | 6.3 | 9.6 | 6.1 |
| 63 x 63 | 357 | 357 | 28 | 28 | 16.7 | 17.8 | 18.5 | 11.3 |
| 127 x 127 | 718 | 718 | 28 | 28 | 201 | 212 | 59 | 42 |
| 255 x 255 | 1457 | 1457 | 28 | 28 | 1036 | 1132 | 230 | 153 |

![Bratu iterations and time](../figures/bratu_newton_krylov.png)

- **Iterations stop growing with the grid.** Without multigrid they double each
  time the grid is refined. With it they stay at about 7 per Newton step.
- **Multigrid is not always faster.** On the 31 x 31 grid neither version beat
  plain CG, and on 63 x 63 the rebuilt version was still slower.
- **Reusing the preconditioner was faster than rebuilding it.** Both needed
  about the same iterations, so the extra setup did not pay off here.
- **Jacobi did not help.** The diagonal of `J` is almost constant because
  `4/h^2` is much larger than `lambda exp(u)`.
- **Near the limit Newton needs more steps.** At `lambda = 6.8` it took 7 or 8.
  Multigrid still needed about 8 CG iterations per step. No solution was found
  at `lambda = 8`, as expected.

The linear problems show the same pattern on the 255 x 255 grid (CG tolerance
`1e-8`):

| Problem | none | Jacobi | multigrid |
| --- | ---: | ---: | ---: |
| Poisson | 604 | 604 | 9 |
| Variable diffusion, `a = 1 + 99x` | 1592 | 830 | 10 |

## Checks

The tests confirm that the V-cycle is symmetric positive definite, that the
Jacobian matches finite differences, that Newton converges quadratically with a
tight linear tolerance, that the error against a manufactured solution falls
about four times per refinement, and that all four variants reach the same
solution.

## Limits

- Two-dimensional structured grids and one scalar equation. No coupled systems.
- `J` is assembled; this is not a matrix-free method.
- Times are medians of 5 runs on one Windows laptop and include all setup.
  Python overhead affects the small grids most.

## Reproduce

```bash
python -m pytest -q tests/test_nonlinear_multigrid.py
python -m src.nonlinear_benchmark
```

Data: [bratu_newton_krylov.csv](../results/bratu_newton_krylov.csv),
[multigrid_linear.csv](../results/multigrid_linear.csv),
[bratu_environment.json](../results/bratu_environment.json).
