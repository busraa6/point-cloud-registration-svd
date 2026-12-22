"""Rigid alignment from matches that contain many wrong pairs."""
import numpy as np

from .rigid import apply, kabsch


def _frames(triangle: np.ndarray) -> np.ndarray:
    """An orthonormal frame (as columns) attached to every triangle."""
    x = triangle[:, 1] - triangle[:, 0]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    z = np.cross(x, triangle[:, 2] - triangle[:, 0])
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    return np.stack([x, np.cross(z, x), z], axis=2)


def ransac(source: np.ndarray, target: np.ndarray, threshold: float, trials: int = 20_000, seed: int = 0,
           min_spread: float = 0.0, similarity: float = 0.9):
    """Best rigid motion over random triples of matched points: (R, t), inlier mask.

    Rigid motions keep distances, so triples whose side lengths disagree are dropped first. The others
    give a pose directly, by matching the frames of the two triangles. The winner is refitted with Kabsch on all
    its inliers until the set of inliers stops changing.
    """
    n = len(source)
    if n < 3:
        raise ValueError("need at least three matches")
    rng = np.random.default_rng(seed)
    triples = rng.integers(0, n, (trials, 3))
    P, Q = source[triples], target[triples]
    a = np.linalg.norm(P - np.roll(P, 1, axis=1), axis=2)
    b = np.linalg.norm(Q - np.roll(Q, 1, axis=1), axis=2)
    keep = (np.minimum(a, b) > similarity * np.maximum(a, b)).all(axis=1) & (a.min(axis=1) > max(min_spread, 1e-9))
    P, Q = P[keep], Q[keep]
    if len(P) == 0:
        best = kabsch(source, target)
    else:
        R = np.einsum("nik,njk->nij", _frames(Q), _frames(P))
        t = Q.mean(axis=1) - np.einsum("nij,nj->ni", R, P.mean(axis=1))
        count = np.concatenate([
            (((source @ R[i:i + 256].transpose(0, 2, 1) + t[i:i + 256, None] - target) ** 2).sum(axis=2)
             < threshold ** 2).sum(axis=1) for i in range(0, len(R), 256)])
        best = R[count.argmax()], t[count.argmax()]
    inliers = np.linalg.norm(apply(*best, source) - target, axis=1) < threshold
    for _ in range(20):
        if inliers.sum() < 3:
            break
        best = kabsch(source[inliers], target[inliers])
        updated = np.linalg.norm(apply(*best, source) - target, axis=1) < threshold
        if (updated == inliers).all():
            break
        inliers = updated
    return best, inliers
