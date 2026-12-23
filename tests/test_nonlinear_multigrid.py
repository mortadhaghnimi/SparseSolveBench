import numpy as np
import pytest
from scipy.sparse.linalg import cg

from src.multigrid import Multigrid, interpolation_1d
from src.nonlinear import PRECONDITIONERS, bratu_jacobian, bratu_residual, solve_bratu
from src.problems import _interior_grid, build_poisson_2d, manufactured_solution
from src.variable_diffusion import build_variable_diffusion


def cg_iterations(A, b, M=None):
    count = [0]
    x, info = cg(A, b, M=M, rtol=1e-8, atol=0.0, callback=lambda _: count.__setitem__(0, count[0] + 1))
    assert info == 0
    assert np.linalg.norm(b - A @ x) <= 2e-8 * np.linalg.norm(b)
    return count[0]


def test_interpolation_reproduces_linear_function_away_from_boundary():
    P = interpolation_1d(7)
    coarse = np.array([2.0, 4.0, 6.0])
    assert np.allclose((P @ coarse)[1:-1], [2, 3, 4, 5, 6])


@pytest.mark.parametrize("steps", [1, 2])
def test_v_cycle_is_symmetric_positive_definite(steps):
    A = build_variable_diffusion(15, 99.0).matrix
    op = Multigrid(A, 15, smoothing_steps=steps, coarsest_n=3).as_operator()
    M = op @ np.eye(15 * 15)
    assert np.allclose(M, M.T, atol=1e-12 * np.abs(M).max())
    assert np.linalg.eigvalsh((M + M.T) / 2).min() > 0


def test_v_cycle_reduces_every_error_component():
    A = build_poisson_2d(15).matrix
    M = Multigrid(A, 15, coarsest_n=3).as_operator() @ np.eye(15 * 15)
    error_operator = np.eye(15 * 15) - M @ A.toarray()
    assert np.abs(np.linalg.eigvals(error_operator)).max() < 0.5


@pytest.mark.parametrize("build", [build_poisson_2d, lambda n: build_variable_diffusion(n, 99.0)])
def test_multigrid_iterations_do_not_grow_with_the_grid(build):
    counts = []
    for n in (31, 63, 127):
        s = build(n)
        counts.append(cg_iterations(s.matrix, s.rhs, Multigrid(s.matrix, n).as_operator()))
    assert max(counts) <= 15
    assert max(counts) - min(counts) <= 2


def test_multigrid_rejects_bad_input():
    A = build_poisson_2d(16).matrix
    with pytest.raises(ValueError, match="2\\*\\*k - 1"):
        Multigrid(A, 16)
    with pytest.raises(ValueError, match="does not match"):
        Multigrid(A, 15)
    with pytest.raises(ValueError, match="positive"):
        Multigrid(-build_poisson_2d(15).matrix, 15)


def test_jacobian_matches_finite_differences():
    rng = np.random.default_rng(0)
    A = build_poisson_2d(7).matrix
    u, v = rng.random(49), rng.random(49)
    f, eps = np.zeros(49), 1e-6
    numeric = (bratu_residual(A, u + eps * v, 5.0, f) - bratu_residual(A, u - eps * v, 5.0, f)) / (2 * eps)
    assert np.allclose(bratu_jacobian(A, u, 5.0) @ v, numeric, rtol=1e-6)


def test_newton_has_second_order_discretization_error():
    errors = []
    for n in (15, 31, 63):
        _, X, Y = _interior_grid(n)
        u, _, _, uxx, uyy = manufactured_solution(X, Y)
        r = solve_bratu(n, 1.0, f=(-(uxx + uyy) - np.exp(u)).ravel())
        assert r.status == "converged"
        errors.append(np.linalg.norm(r.u - u.ravel()) / np.linalg.norm(u))
    assert all(3.5 < a / b < 4.5 for a, b in zip(errors, errors[1:]))


def test_all_preconditioners_reach_the_same_solution():
    solutions = []
    for name in PRECONDITIONERS:
        r = solve_bratu(31, 6.0, name)
        assert r.status == "converged"
        assert r.residual_norms[-1] <= 1e-9 * r.residual_norms[0]
        solutions.append(r.u)
    assert all(np.allclose(solutions[0], u, atol=1e-6) for u in solutions[1:])


def test_newton_converges_quadratically():
    r = solve_bratu(31, 6.0, linear_rtol=1e-12, newton_rtol=1e-10)
    norms = np.array(r.residual_norms) / r.residual_norms[0]
    orders = np.log(norms[2:] / norms[1:-1]) / np.log(norms[1:-1] / norms[:-2])
    assert orders[-2:].max() > 1.7


def test_zero_lambda_and_zero_source_has_zero_solution():
    r = solve_bratu(15, 0.0)
    assert r.status == "converged" and r.newton_iterations == 0 and not r.u.any()


@pytest.mark.parametrize("name", PRECONDITIONERS)
def test_no_solution_above_the_critical_parameter(name):
    assert solve_bratu(31, 8.0, name).status != "converged"


def test_bratu_rejects_bad_input():
    with pytest.raises(ValueError):
        solve_bratu(15, -1.0)
    with pytest.raises(ValueError):
        solve_bratu(15, 1.0, "ilu")
