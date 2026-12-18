"""Pytest verification suite for SparseSolveBench."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from src.preconditioners import PreconditionerSpec, build_preconditioner
from src.problems import build_convection_diffusion_2d, build_poisson_2d
from src.solvers import (
    benchmark_configuration,
    relative_error,
    relative_true_residual,
    solve_diagnostic,
)


class TestMatrixProperties:
    @pytest.mark.parametrize("n", [1, 4, 10])
    def test_poisson_dimensions_and_nnz(self, n: int) -> None:
        sys = build_poisson_2d(n)
        assert sys.matrix.shape == (n * n, n * n)
        assert sys.rhs.shape == (n * n,)
        assert sys.u_exact.shape == (n * n,)
        assert sys.n_dof == n * n
        assert sys.nnz == 5 * n * n - 4 * n
        assert sys.matrix.dtype == np.float64

    @pytest.mark.parametrize("n", [3, 8, 12])
    def test_poisson_is_symmetric_and_positive_definite(self, n: int) -> None:
        A = build_poisson_2d(n).matrix
        diff = (A - A.T).tocoo()
        max_asym = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
        assert max_asym == 0.0

        # Cholesky factorization succeeds iff dense symmetric matrix is strictly SPD.
        dense = A.toarray()
        np.linalg.cholesky(dense)
        eigvals = np.linalg.eigvalsh(dense)
        assert eigvals[0] > 0.0
        # Verify smallest eigenvalue matches analytic 8 / h^2 * sin^2(pi h / 2).
        h = 1.0 / (n + 1)
        expected_min = (8.0 / (h * h)) * np.sin(0.5 * np.pi * h) ** 2
        assert np.isclose(eigvals[0], expected_min, rtol=1e-12)

    @pytest.mark.parametrize("scheme", ["upwind", "centered"])
    @pytest.mark.parametrize("n", [4, 10])
    def test_convdiff_dimensions_and_nonsymmetry(self, scheme: str, n: int) -> None:
        sys = build_convection_diffusion_2d(n, epsilon=0.05, vx=1.0, vy=-0.7, scheme=scheme)
        A = sys.matrix
        assert A.shape == (n * n, n * n)
        assert not sys.is_symmetric_expected
        asym_norm = sp.linalg.norm(A - A.T, ord="fro")
        assert asym_norm > 0.0

    def test_convdiff_negative_velocity_upwind_diagonal_dominance(self) -> None:
        A = build_convection_diffusion_2d(8, epsilon=0.01, vx=-1.5, vy=-0.8, scheme="upwind").matrix
        dense = A.toarray()
        diag = np.diag(dense)
        off_sum = np.sum(np.abs(dense), axis=1) - np.abs(diag)
        assert np.all(diag > 0.0)
        assert np.all(diag >= off_sum - 1e-12)
        assert np.any(diag > off_sum)


class TestDiscretizationAndSolvers:
    def test_poisson_second_order_pde_convergence(self) -> None:
        errors = []
        hs = []
        for n in (8, 16, 32):
            sys = build_poisson_2d(n)
            out = solve_diagnostic("cg", sys.matrix, sys.rhs, u_exact=sys.u_exact, rtol=1e-12, maxiter=1000)
            assert out.status == "converged"
            assert out.rel_true_residual < 1e-11
            errors.append(out.rel_solution_error)
            hs.append(sys.h)
        rate1 = np.log(errors[0] / errors[1]) / np.log(hs[0] / hs[1])
        rate2 = np.log(errors[1] / errors[2]) / np.log(hs[1] / hs[2])
        assert rate1 > 1.9
        assert rate2 > 1.95

    def test_convdiff_convergence_orders(self) -> None:
        # Upwind: O(h); Centered (moderate eps): O(h^2)
        for scheme, min_rate in (("upwind", 0.9), ("centered", 1.9)):
            errs, hs = [], []
            for n in (12, 24, 48):
                sys = build_convection_diffusion_2d(n, epsilon=0.2, vx=1.0, vy=0.5, scheme=scheme)
                x_exact_disc = sp.linalg.spsolve(sys.matrix.tocsc(), sys.rhs)
                errs.append(relative_error(x_exact_disc, sys.u_exact))
                hs.append(sys.h)
            rate = np.log(errs[1] / errs[2]) / np.log(hs[1] / hs[2])
            assert rate > min_rate, f"{scheme} observed order {rate:.2f} < {min_rate}"

    def test_cg_none_vs_jacobi_identical_iterations_on_uniform_poisson(self) -> None:
        sys = build_poisson_2d(16)
        pc_none = build_preconditioner(sys.matrix, PreconditionerSpec("none", "none"))
        pc_jac = build_preconditioner(sys.matrix, PreconditionerSpec("jacobi", "jacobi"))
        out_none = solve_diagnostic("cg", sys.matrix, sys.rhs, M=pc_none.operator, rtol=1e-10, maxiter=500)
        out_jac = solve_diagnostic("cg", sys.matrix, sys.rhs, M=pc_jac.operator, rtol=1e-10, maxiter=500)
        assert out_none.status == "converged"
        assert out_jac.status == "converged"
        # Uniform-grid constant-coefficient Poisson has constant diagonal 4/h^2,
        # so Jacobi is a scalar multiple of I and does not change the Krylov subspace.
        assert out_none.iterations == out_jac.iterations
        assert out_none.iterations > 1

    def test_algebraic_error_on_known_solution_vector(self) -> None:
        rng = np.random.default_rng(12345)
        A = build_poisson_2d(12).matrix
        x_true = rng.standard_normal(A.shape[0])
        b = A @ x_true
        out = solve_diagnostic("cg", A, b, u_exact=x_true, rtol=1e-10, maxiter=500)
        assert out.status == "converged"
        assert out.rel_true_residual < 1e-10
        assert out.rel_solution_error is not None
        assert out.rel_solution_error < 1e-8

    @pytest.mark.parametrize(
        "spec",
        [
            PreconditionerSpec("none", "none"),
            PreconditionerSpec("jacobi", "jacobi"),
            PreconditionerSpec("ilu_loose", "ilu", drop_tol=1e-2, fill_factor=10.0),
            PreconditionerSpec("ilu_tight", "ilu", drop_tol=1e-4, fill_factor=20.0),
        ],
    )
    def test_gmres_preconditioners_converge_on_convdiff(self, spec: PreconditionerSpec) -> None:
        sys = build_convection_diffusion_2d(16, epsilon=0.05, vx=1.0, vy=0.5, scheme="upwind")
        built = build_preconditioner(sys.matrix, spec)
        assert built.success
        out = solve_diagnostic(
            "gmres",
            sys.matrix,
            sys.rhs,
            M=built.operator,
            u_exact=sys.u_exact,
            rtol=1e-10,
            restart=30,
            maxiter=50,
            record_history=True,
        )
        assert out.status == "converged"
        assert out.rel_true_residual < 1e-8
        assert out.residual_history is not None
        assert len(out.residual_history) == out.iterations
        assert out.iterations >= 1


class TestIterationCountingAndFailureHandling:
    def test_cg_non_convergence_and_exact_callback_count(self) -> None:
        sys = build_poisson_2d(16)
        out = solve_diagnostic("cg", sys.matrix, sys.rhs, rtol=1e-12, maxiter=5, record_history=True)
        assert out.status == "maxiter"
        assert out.info == 5
        assert out.iterations == 5
        assert out.residual_history is not None
        assert len(out.residual_history) == 5

    def test_gmres_non_convergence_and_inner_callback_count(self) -> None:
        sys = build_convection_diffusion_2d(16, epsilon=0.05, vx=1.0, vy=0.5, scheme="upwind")
        restart = 4
        maxiter_outer = 3
        out = solve_diagnostic(
            "gmres",
            sys.matrix,
            sys.rhs,
            rtol=1e-12,
            restart=restart,
            maxiter=maxiter_outer,
            record_history=True,
        )
        assert out.status == "maxiter"
        assert out.info == maxiter_outer
        assert out.iterations == restart * maxiter_outer
        assert out.outer_cycles == maxiter_outer
        assert out.restarts == maxiter_outer - 1
        assert out.residual_history is not None
        assert len(out.residual_history) == restart * maxiter_outer

    def test_gmres_measures_actual_outer_cycles_beyond_ceil_estimate(self) -> None:
        # On convdiff_upwind_mod (n=32, ilu_loose), SciPy's adaptive inner ptol
        # exits early before restart=50, triggering a second outer cycle even
        # though total inner iterations (9) are far below 50 (ceil(9/50) == 1).
        sys = build_convection_diffusion_2d(32, epsilon=0.05, vx=1.0, vy=0.5, scheme="upwind")
        built = build_preconditioner(
            sys.matrix, PreconditionerSpec("ilu_loose", "ilu", drop_tol=1e-2, fill_factor=10.0)
        )
        assert built.success
        out = solve_diagnostic(
            "gmres",
            sys.matrix,
            sys.rhs,
            M=built.operator,
            rtol=1e-8,
            atol=0.0,
            restart=50,
            maxiter=100,
        )
        assert out.status == "converged"
        assert out.iterations == 9
        assert out.outer_cycles == 2
        assert out.restarts == 1

    def test_gmres_pr_norm_normalized_by_unpreconditioned_rhs_norm(self) -> None:
        A = sp.diags([-1.0, 4.0, -2.0], [-1, 0, 1], shape=(16, 16), format="csr", dtype=np.float64)
        b = np.ones(16, dtype=np.float64)
        out_none = solve_diagnostic("gmres", A, b, rtol=1e-10, restart=16, maxiter=1, record_history=True)
        scale = 0.25
        M = sp.linalg.LinearOperator(A.shape, matvec=lambda v: scale * v, dtype=np.float64)
        out_scaled = solve_diagnostic("gmres", A, b, M=M, rtol=1e-10, restart=16, maxiter=1, record_history=True)
        assert out_none.residual_history is not None and out_scaled.residual_history is not None
        assert len(out_none.residual_history) == len(out_scaled.residual_history)
        assert np.allclose(
            np.asarray(out_scaled.residual_history),
            scale * np.asarray(out_none.residual_history),
            rtol=1e-12,
        )

    def test_cg_rejects_nonsymmetric_system_and_ilu_preconditioner(self) -> None:
        cd = build_convection_diffusion_2d(4, epsilon=0.05, vx=1.0, vy=0.5, scheme="upwind")
        with pytest.raises(ValueError, match="SPD"):
            benchmark_configuration(cd, solver="cg", precond_spec=PreconditionerSpec("none", "none"))

        pois = build_poisson_2d(4)
        with pytest.raises(ValueError, match="nonsymmetric"):
            benchmark_configuration(
                pois, solver="cg", precond_spec=PreconditionerSpec("ilu", "ilu", drop_tol=1e-2, fill_factor=5.0)
            )

    def test_exact_initial_guess_takes_zero_iterations(self) -> None:
        A = build_poisson_2d(6).matrix
        x_true = np.ones(A.shape[0], dtype=np.float64)
        b = A @ x_true
        for solver in ("cg", "gmres"):
            out = solve_diagnostic(solver, A, b, x0=x_true, rtol=1e-10, maxiter=10)
            assert out.status == "converged"
            assert out.iterations == 0
            assert out.rel_true_residual < 1e-14

    def test_jacobi_handles_zero_diagonal(self) -> None:
        A = sp.csr_matrix(np.array([[0.0, 1.0], [1.0, 2.0]], dtype=np.float64))
        built = build_preconditioner(A, PreconditionerSpec("jacobi", "jacobi"))
        assert not built.success
        assert built.error_message is not None
        assert "zero" in built.error_message.lower()

    def test_ilu_handles_singular_matrix_explicitly(self) -> None:
        A = sp.csr_matrix(np.array([[1.0, 2.0], [2.0, 4.0]], dtype=np.float64))
        built = build_preconditioner(A, PreconditionerSpec("ilu", "ilu", drop_tol=1e-4, fill_factor=5.0))
        assert not built.success
        assert built.error_message is not None
        assert "ilu failed" in built.error_message.lower()

    def test_benchmark_configuration_records_precond_failure(self) -> None:
        sys = build_poisson_2d(2)
        # Replace matrix with a singular one via a new LinearSystem instance.
        singular = type(sys)(
            name="singular_2x2",
            family="test",
            grid_n=2,
            n_dof=2,
            nnz=4,
            h=0.5,
            matrix=sp.csr_matrix(np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64)),
            rhs=np.array([2.0, 2.0], dtype=np.float64),
            u_exact=np.array([1.0, 1.0], dtype=np.float64),
            is_symmetric_expected=True,
            metadata={},
        )
        rec, trace = benchmark_configuration(
            singular,
            solver="gmres",
            precond_spec=PreconditionerSpec("ilu", "ilu", drop_tol=1e-4, fill_factor=5.0),
            n_warmup=0,
            n_repeats=1,
        )
        assert rec.status == "precond_failed"
        assert rec.iterations is None
        assert rec.total_time_median_s is None
        assert rec.error_message is not None
        assert trace is None

    def test_relative_true_residual_helper(self) -> None:
        A = sp.eye(3, format="csr", dtype=np.float64)
        b = np.array([3.0, 4.0, 0.0])
        x = np.array([3.0, 3.0, 0.0])
        assert np.isclose(relative_true_residual(A, x, b), 0.2)
