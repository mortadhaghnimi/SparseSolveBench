# Variable-coefficient diffusion

The operator discretizes the flux `-div(a grad u)` using shared face values
for `a=1+c*x` on a uniform grid. The shared values make the matrix symmetric.
Positive coefficients and zero Dirichlet boundaries give positive definiteness.
The right-hand side is `-a*(u_xx+u_yy)-c*u_x` for the manufactured solution.

The experiment covers n=16,32,64,96 and c=0,9,99, comparing CG with and
without Jacobi. At n=96, c=9, iterations fell from 539 to 348, and at c=99
from 678 to 366. At c=0 both required 264 iterations. These counts depend on
the right-hand side and tolerance. Jacobi is not guaranteed to improve every
variable-coefficient system. The maximum measured relative true residual was
9.94e-11. Tests check symmetry, small-matrix positivity, the constant limit,
and second-order error reduction. Run `python -m src.variable_benchmark`
and `python -m pytest -q` to reproduce.
