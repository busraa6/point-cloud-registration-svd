"""Singular value decomposition written from scratch, in two ways.

`svd_lanczos`  Lanczos tridiagonalisation of M^T M, then QR iterations with Wilkinson shifts.
`svd_jacobi`   one-sided Jacobi rotations on M itself; it never forms M^T M.

Both return (U, s, Vt) with M = U @ diag(s) @ Vt and s in descending order, like numpy.linalg.svd with
full_matrices=False. NumPy is used for matrix products only, not for any decomposition.
"""
import math

import numpy as np

EPS = np.finfo(float).eps


def lanczos(A: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Q, alpha, beta with A = Q T Q^T, where T is tridiagonal, for a symmetric matrix A.

    Every new vector is orthogonalised twice against all earlier ones. When the Krylov space is exhausted
    (beta = 0, for example with repeated eigenvalues) the iteration restarts from a new orthogonal direction.
    """
    n = len(A)
    rng = np.random.default_rng(seed)
    scale = np.abs(A).max() or 1.0
    Q, alpha, beta = np.zeros((n, n)), np.zeros(n), np.zeros(max(n - 1, 0))
    Q[:, 0] = _orthogonal_unit(rng.normal(size=n), Q[:, :0], rng)
    for j in range(n):
        v = A @ Q[:, j]
        alpha[j] = Q[:, j] @ v
        if j == n - 1:
            break
        basis = Q[:, :j + 1]
        for _ in range(2):
            v = v - basis @ (basis.T @ v)
        norm = math.sqrt(v @ v)
        if norm > n * EPS * scale:
            beta[j], Q[:, j + 1] = norm, v / norm
        else:
            Q[:, j + 1] = _orthogonal_unit(rng.normal(size=n), basis, rng)
    return Q, alpha, beta


def _orthogonal_unit(v, basis, rng):
    """A unit vector orthogonal to the columns of `basis`, starting from v."""
    while True:
        size = math.sqrt(v @ v)
        for _ in range(2):
            v = v - basis @ (basis.T @ v)
        norm = math.sqrt(v @ v)
        if norm > 1e-8 * size and norm > 0:
            return v / norm
        v = rng.normal(size=len(v))


def tridiagonal_eigen(alpha: np.ndarray, beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues and eigenvectors of a symmetric tridiagonal matrix by implicit QR with Wilkinson shifts."""
    d, e = alpha.astype(float).copy(), beta.astype(float).copy()
    n = len(d)
    Z = np.eye(n)
    hi, steps = n - 1, 0
    while hi > 0:
        for i in range(hi):
            if abs(e[i]) <= EPS * (abs(d[i]) + abs(d[i + 1])):
                e[i] = 0.0
        if e[hi - 1] == 0:
            hi -= 1                                    # one eigenvalue has converged
            continue
        lo = hi - 1
        while lo > 0 and e[lo - 1] != 0:
            lo -= 1
        steps += 1
        if steps > 60 * n:
            raise RuntimeError("QR iteration did not converge")
        half = (d[hi - 1] - d[hi]) / 2
        shift = d[hi] - e[hi - 1] ** 2 / (half + math.copysign(math.hypot(half, e[hi - 1]), half))
        x, z = d[lo] - shift, e[lo]
        for k in range(lo, hi):                        # chase the bulge with Givens rotations
            r = math.hypot(x, z)
            c, s = (x / r, z / r) if r else (1.0, 0.0)
            if k > lo:
                e[k - 1] = r
            a, b, off = d[k], d[k + 1], e[k]
            d[k] = c * c * a + 2 * c * s * off + s * s * b
            d[k + 1] = s * s * a - 2 * c * s * off + c * c * b
            e[k] = c * s * (b - a) + (c * c - s * s) * off
            Z[:, [k, k + 1]] = Z[:, [k, k + 1]] @ np.array([[c, -s], [s, c]])
            if k < hi - 1:
                x, z = e[k], s * e[k + 1]
                e[k + 1] *= c
    order = np.argsort(-d, kind="stable")
    return d[order], Z[:, order]


def _left_vectors(MV: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Singular values and left vectors from the columns M v_i; missing directions are filled in."""
    s = np.sqrt((MV ** 2).sum(axis=0))
    order = np.argsort(-s, kind="stable")
    U = np.zeros_like(MV)
    top = s.max() if len(s) else 0.0
    for k, i in enumerate(order):
        start = MV[:, i] / s[i] if s[i] > EPS * top and s[i] > 0 else rng.normal(size=len(MV))
        U[:, k] = _orthogonal_unit(start, U[:, :k], rng)
    return U, order, s[order]


def svd_lanczos(M: np.ndarray):
    """SVD from the eigenvectors of M^T M. Singular values are |M v|, which is more accurate than sqrt(eigenvalue)."""
    M = np.asarray(M, float)
    if M.shape[0] < M.shape[1]:
        U, s, Vt = svd_lanczos(M.T)
        return Vt.T, s, U.T
    Q, alpha, beta = lanczos(M.T @ M)
    _, Z = tridiagonal_eigen(alpha, beta)
    V = Q @ Z
    U, order, s = _left_vectors(M @ V, np.random.default_rng(1))
    return U, s, V[:, order].T


def svd_jacobi(M: np.ndarray, sweeps: int = 60):
    """SVD by one-sided Jacobi: rotate pairs of columns until all columns are orthogonal."""
    M = np.asarray(M, float)
    if M.shape[0] < M.shape[1]:
        U, s, Vt = svd_jacobi(M.T, sweeps)
        return Vt.T, s, U.T
    W, V = M.copy(), np.eye(M.shape[1])
    n = M.shape[1]
    small = max(M.shape) * EPS
    noise = small ** 2 * (M ** 2).sum()                # squared length below which a column is only rounding error
    for _ in range(sweeps):
        rotated = False
        for p in range(n - 1):
            for q in range(p + 1, n):
                a, b, g = W[:, p] @ W[:, p], W[:, q] @ W[:, q], W[:, p] @ W[:, q]
                if abs(g) <= small * math.sqrt(a * b) or min(a, b) <= noise:
                    continue
                rotated = True
                zeta = (b - a) / (2 * g)
                t = math.copysign(1.0, zeta) / (abs(zeta) + math.hypot(1.0, zeta))
                c = 1 / math.hypot(1.0, t)
                turn = np.array([[c, c * t], [-c * t, c]])
                W[:, [p, q]] = W[:, [p, q]] @ turn
                V[:, [p, q]] = V[:, [p, q]] @ turn
        if not rotated:
            break
    else:
        raise RuntimeError("Jacobi rotations did not converge")
    U, order, s = _left_vectors(W, np.random.default_rng(1))
    return U, s, V[:, order].T
