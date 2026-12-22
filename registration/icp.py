"""Iterative closest point, point-to-point and point-to-plane."""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .rigid import apply, compose, kabsch


@dataclass
class Result:
    R: np.ndarray
    t: np.ndarray
    fitness: float                    # share of source points with a neighbour inside the distance limit
    rmse: float                       # over those points
    iterations: int
    history: list = field(default_factory=list)       # pose after every iteration

    @property
    def pose(self):
        return self.R, self.t


def _plane_step(p, q, n):
    """Small motion that minimises the distances along the target normals (linearised rotation)."""
    A = np.hstack([np.cross(p, n), n])
    b = ((q - p) * n).sum(axis=1)
    x = np.linalg.solve(A.T @ A + 1e-9 * np.eye(6), A.T @ b)
    angle = np.linalg.norm(x[:3])
    if angle < 1e-15:
        return np.eye(3), x[3:]
    k = x[:3] / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K, x[3:]


def icp(source: np.ndarray, target: np.ndarray, max_distance: float, start=None, target_normals=None,
        iterations: int = 60, tolerance: float = 1e-6, tree: cKDTree | None = None) -> Result:
    """Refine a pose. With `target_normals` the error is measured along the normals (point-to-plane)."""
    tree = tree or cKDTree(target)
    R, t = start or (np.eye(3), np.zeros(3))
    history, previous = [(R, t)], np.inf
    size = np.linalg.norm(source - source.mean(axis=0), axis=1).mean()
    for step in range(iterations):
        moved = apply(R, t, source)
        dist, idx = tree.query(moved, distance_upper_bound=max_distance)
        ok = np.isfinite(dist)
        if ok.sum() < 6:
            break
        if target_normals is None:
            delta = kabsch(moved[ok], target[idx[ok]])
        else:
            delta = _plane_step(moved[ok], target[idx[ok]], target_normals[idx[ok]])
        R, t = compose(delta, (R, t))
        history.append((R, t))
        change = np.linalg.norm(delta[0] - np.eye(3)) * size + np.linalg.norm(delta[0] @ moved.mean(axis=0)
                                                                               + delta[1] - moved.mean(axis=0))
        if change < tolerance * size and previous < tolerance * size:
            break
        previous = change
    dist, _ = tree.query(apply(R, t, source), distance_upper_bound=max_distance)
    ok = np.isfinite(dist)
    rmse = float(np.sqrt((dist[ok] ** 2).mean())) if ok.any() else np.inf
    return Result(R, t, float(ok.mean()), rmse, len(history) - 1, history)
