"""Controlled 2D sparse linear system families with manufactured solutions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.sparse as sp


DiscretizationScheme = Literal["upwind", "centered"]


@dataclass(frozen=True)
class LinearSystem:
    """Container for an assembled sparse linear system A x = b."""

    name: str
    family: str
    grid_n: int
    n_dof: int
    nnz: int
    h: float
    matrix: sp.csr_matrix
    rhs: np.ndarray
    u_exact: np.ndarray
    is_symmetric_expected: bool
    metadata: dict[str, float | int | str]


def _interior_grid(n: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Return spacing h and interior (X, Y) meshgrids on (0, 1)^2."""
    if n < 1:
        raise ValueError(f"grid size n must be >= 1, got {n}")
    h = 1.0 / (n + 1)
    coords = np.linspace(h, 1.0 - h, n, dtype=np.float64)
    X, Y = np.meshgrid(coords, coords, indexing="xy")
    return h, X, Y


def manufactured_solution(
    X: np.ndarray, Y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a smooth manufactured solution u* and its partial derivatives.

    u*(x, y) = sin(pi x) sin(pi y)
             + 0.5 sin(3 pi x) sin(2 pi y)
             + x (1 - x) y (1 - y) exp(x)

    Vanishes identically on the boundary of (0, 1)^2. The polynomial-exponential
    term excites all discrete Fourier modes so the RHS is not a single eigenvector
    of the 5-point discrete Laplacian.

    Returns
    -------
    u, ux, uy, uxx, uyy : np.ndarray
    """
    pi = np.pi
    s1x, c1x = np.sin(pi * X), np.cos(pi * X)
    s1y, c1y = np.sin(pi * Y), np.cos(pi * Y)
    t1 = s1x * s1y
    t1_x = pi * c1x * s1y
    t1_y = pi * s1x * c1y
    t1_xx = -(pi**2) * t1
    t1_yy = -(pi**2) * t1

    s3x, c3x = np.sin(3.0 * pi * X), np.cos(3.0 * pi * X)
    s2y, c2y = np.sin(2.0 * pi * Y), np.cos(2.0 * pi * Y)
    t2 = 0.5 * s3x * s2y
    t2_x = 1.5 * pi * c3x * s2y
    t2_y = pi * s3x * c2y
    t2_xx = -9.0 * (pi**2) * t2
    t2_yy = -4.0 * (pi**2) * t2

    ex = np.exp(X)
    px = (X - X**2) * ex
    px_x = (1.0 - X - X**2) * ex
    px_xx = -X * (X + 3.0) * ex
    qy = Y - Y**2
    qy_y = 1.0 - 2.0 * Y
    qy_yy = -2.0

    t3 = px * qy
    t3_x = px_x * qy
    t3_y = px * qy_y
    t3_xx = px_xx * qy
    t3_yy = px * qy_yy

    u = t1 + t2 + t3
    ux = t1_x + t2_x + t3_x
    uy = t1_y + t2_y + t3_y
    uxx = t1_xx + t2_xx + t3_xx
    uyy = t1_yy + t2_yy + t3_yy
    return u, ux, uy, uxx, uyy


def _laplacian_2d_csr(n: int, h: float) -> sp.csr_matrix:
    """Assemble the SPD 5-point negative 2D Laplacian -(d_xx + d_yy) in CSR."""
    e = np.ones(n, dtype=np.float64)
    if n == 1:
        T = sp.csr_matrix(np.array([[2.0]], dtype=np.float64))
    else:
        T = sp.diags(
            [-e[:-1], 2.0 * e, -e[:-1]],
            offsets=[-1, 0, 1],
            shape=(n, n),
            format="csr",
            dtype=np.float64,
        )
    I = sp.eye(n, format="csr", dtype=np.float64)
    A = (sp.kron(I, T, format="csr") + sp.kron(T, I, format="csr")) * (1.0 / (h * h))
    A.sum_duplicates()
    A.sort_indices()
    return A


def _first_deriv_1d_csr(
    n: int, h: float, velocity: float, scheme: DiscretizationScheme
) -> sp.csr_matrix:
    """Assemble a 1D first-derivative matrix with homogeneous Dirichlet BCs."""
    e = np.ones(n, dtype=np.float64)
    if scheme == "upwind":
        if n == 1:
            val = 1.0 / h if velocity >= 0.0 else -1.0 / h
            return sp.csr_matrix(np.array([[val]], dtype=np.float64))
        if velocity >= 0.0:
            D = sp.diags(
                [-e[:-1], e],
                offsets=[-1, 0],
                shape=(n, n),
                format="csr",
                dtype=np.float64,
            )
        else:
            D = sp.diags(
                [-e, e[:-1]],
                offsets=[0, 1],
                shape=(n, n),
                format="csr",
                dtype=np.float64,
            )
        return (D * (1.0 / h)).tocsr()
    if scheme == "centered":
        if n == 1:
            return sp.csr_matrix((1, 1), dtype=np.float64)
        D = sp.diags(
            [-e[:-1], e[:-1]],
            offsets=[-1, 1],
            shape=(n, n),
            format="csr",
            dtype=np.float64,
        )
        return (D * (1.0 / (2.0 * h))).tocsr()
    raise ValueError(f"Unsupported discretization scheme: {scheme!r}")


def build_poisson_2d(n: int) -> LinearSystem:
    """Build the 2D Poisson problem -laplacian(u) = f on (0, 1)^2, u|_bdry = 0."""
    h, X, Y = _interior_grid(n)
    A = _laplacian_2d_csr(n, h)
    u, _, _, uxx, uyy = manufactured_solution(X, Y)
    f = -(uxx + uyy)
    u_vec = u.ravel(order="C")
    b_vec = f.ravel(order="C")
    return LinearSystem(
        name=f"poisson_n{n}",
        family="poisson",
        grid_n=n,
        n_dof=n * n,
        nnz=int(A.nnz),
        h=h,
        matrix=A,
        rhs=b_vec,
        u_exact=u_vec,
        is_symmetric_expected=True,
        metadata={"scheme": "centered_5pt"},
    )


def build_convection_diffusion_2d(
    n: int,
    epsilon: float = 0.05,
    vx: float = 1.0,
    vy: float = 0.5,
    scheme: DiscretizationScheme = "upwind",
    family_name: str | None = None,
) -> LinearSystem:
    """Build 2D convection-diffusion: -eps * laplacian(u) + v . grad(u) = f.

    Homogeneous Dirichlet boundary conditions on (0, 1)^2.
    """
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be > 0, got {epsilon}")
    h, X, Y = _interior_grid(n)
    L = _laplacian_2d_csr(n, h)
    Dx = _first_deriv_1d_csr(n, h, vx, scheme)
    Dy = _first_deriv_1d_csr(n, h, vy, scheme)
    I = sp.eye(n, format="csr", dtype=np.float64)
    A = (
        epsilon * L
        + vx * sp.kron(I, Dx, format="csr")
        + vy * sp.kron(Dy, I, format="csr")
    ).tocsr()
    A.sum_duplicates()
    A.sort_indices()

    u, ux, uy, uxx, uyy = manufactured_solution(X, Y)
    f = -epsilon * (uxx + uyy) + vx * ux + vy * uy
    pe_cell = max(abs(vx), abs(vy)) * h / epsilon
    fam = family_name or f"convdiff_{scheme}"
    return LinearSystem(
        name=f"{fam}_n{n}",
        family=fam,
        grid_n=n,
        n_dof=n * n,
        nnz=int(A.nnz),
        h=h,
        matrix=A,
        rhs=f.ravel(order="C"),
        u_exact=u.ravel(order="C"),
        is_symmetric_expected=False,
        metadata={
            "epsilon": epsilon,
            "vx": vx,
            "vy": vy,
            "scheme": scheme,
            "cell_peclet": pe_cell,
        },
    )
