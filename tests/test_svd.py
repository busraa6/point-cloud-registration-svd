import numpy as np
import pytest

from registration.svd import lanczos, svd_jacobi, svd_lanczos, tridiagonal_eigen

SOLVERS = [svd_lanczos, svd_jacobi]


def check(M, solver, tol=1e-12):
    U, s, Vt = solver(M)
    size = max(np.abs(M).max(), 1e-300)
    k = min(M.shape)
    assert U.shape == (M.shape[0], k) and Vt.shape == (k, M.shape[1])
    assert np.abs(U @ np.diag(s) @ Vt - M).max() < tol * size * k
    assert np.abs(U.T @ U - np.eye(k)).max() < tol and np.abs(Vt @ Vt.T - np.eye(k)).max() < tol
    assert (np.diff(s) <= tol * size).all() and (s >= 0).all()
    np.testing.assert_allclose(s, np.linalg.svd(M, compute_uv=False), atol=tol * size * k)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("shape", [(1, 1), (3, 3), (7, 4), (4, 7), (25, 25)])
def test_random_matrices(solver, shape):
    rng = np.random.default_rng(0)
    for _ in range(10):
        check(rng.normal(size=shape), solver)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("M", [np.zeros((3, 3)), np.eye(3), -2 * np.eye(3), np.diag([2.0, 2.0, 0.0]),
                               np.outer([1.0, 2, 3], [1.0, 0, 2]), np.diag([1e8, 1.0, 1e-3]),
                               1e-9 * np.arange(9.0).reshape(3, 3)],
                         ids=["zero", "identity", "negative", "repeated", "rank one", "wide range", "tiny"])
def test_special_matrices(solver, M):
    # forming M^T M squares the condition number, so Lanczos keeps fewer digits on the wide range
    check(M, solver, 1e-8 if solver is svd_lanczos and M[0, 0] == 1e8 else 1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
def test_nearly_rank_deficient(solver):
    rng = np.random.default_rng(4)
    for _ in range(50):
        a, b = rng.normal(size=(30, 3)) * [40, 30, 0], np.linalg.qr(rng.normal(size=(3, 3)))[0]
        check(a.T @ (a @ b), solver)


def test_jacobi_keeps_small_singular_values():
    rng = np.random.default_rng(1)
    U, V = (np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(2))
    M = U @ np.diag([1, 1e-5, 1e-10]) @ V.T
    assert svd_jacobi(M)[1][2] == pytest.approx(1e-10, rel=1e-4)


def test_lanczos_and_tridiagonal_eigen():
    rng = np.random.default_rng(2)
    B = rng.normal(size=(12, 12))
    A = B + B.T
    Q, alpha, beta = lanczos(A)
    T = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
    np.testing.assert_allclose(Q @ T @ Q.T, A, atol=1e-12)
    values, vectors = tridiagonal_eigen(alpha, beta)
    np.testing.assert_allclose(values, np.linalg.eigvalsh(A)[::-1], atol=1e-12)
    np.testing.assert_allclose(T @ vectors, vectors * values, atol=1e-12)
