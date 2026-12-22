"""Downsampling, surface normals and FPFH descriptors (Rusu et al., 2009)."""
import numpy as np
from scipy.spatial import cKDTree

BINS = 11


def voxel_downsample(points: np.ndarray, size: float) -> np.ndarray:
    """Mean of the points inside each cube of the given size."""
    keys = np.floor((points - points.min(axis=0)) / size).astype(np.int64)
    _, index, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    index = index.ravel()
    return np.stack([np.bincount(index, points[:, k]) for k in range(3)], axis=1) / count[:, None]


def normals(points: np.ndarray, view: np.ndarray | None = None, k: int = 20) -> np.ndarray:
    """Direction of least variance among the k nearest neighbours, turned towards the scanner direction `view`."""
    _, idx = cKDTree(points).query(points, k=min(k, len(points)))
    near = points[idx] - points[idx].mean(axis=1, keepdims=True)
    _, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", near, near))
    n = vectors[:, :, 0]
    reference = np.broadcast_to(view, n.shape) if view is not None else points - points.mean(axis=0)
    return np.where((n * reference).sum(axis=1, keepdims=True) < 0, -n, n)


def fpfh(points: np.ndarray, normal: np.ndarray, radius: float, k: int = 60) -> np.ndarray:
    """33-value descriptor of the surface around every point; it does not change under rigid motion."""
    dist, idx = cKDTree(points).query(points, k=min(k, len(points)), distance_upper_bound=radius)
    dist, idx = dist[:, 1:], idx[:, 1:]                              # the first neighbour is the point itself
    valid = np.isfinite(dist) & (dist > 0)
    idx = np.where(valid, idx, 0)
    safe = np.where(valid, dist, 1.0)
    line = (points[idx] - points[:, None]) / safe[..., None]
    u = np.broadcast_to(normal[:, None], line.shape)                 # the local frame u, v, w at the point
    v = np.cross(line, u)
    v /= np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-12)
    w = np.cross(u, v)
    other = normal[idx]
    alpha = (v * other).sum(axis=2)
    phi = (u * line).sum(axis=2)
    theta = np.arctan2((w * other).sum(axis=2), (u * other).sum(axis=2)) / np.pi

    n = len(points)
    rows = np.repeat(np.arange(n)[:, None], idx.shape[1], axis=1)
    simple = np.zeros((n, 3 * BINS))
    for j, value in enumerate((alpha, phi, theta)):
        bins = np.clip(((value + 1) / 2 * BINS).astype(int), 0, BINS - 1) + j * BINS
        np.add.at(simple, (rows[valid], bins[valid]), 1.0)
    simple /= np.maximum(valid.sum(axis=1, keepdims=True), 1)

    weight = np.where(valid, 1 / safe, 0.0)
    around = np.einsum("nk,nkf->nf", weight, simple[idx]) / np.maximum(weight.sum(axis=1, keepdims=True), 1e-12)
    out = simple + around
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def match(a: np.ndarray, b: np.ndarray, mutual: bool = True) -> np.ndarray:
    """Pairs (i, j) of nearest descriptors; with `mutual`, both points must choose each other."""
    forward = cKDTree(b).query(a)[1]
    pairs = np.column_stack([np.arange(len(a)), forward])
    if mutual:
        backward = cKDTree(a).query(b)[1]
        pairs = pairs[backward[forward] == pairs[:, 0]]
    return pairs
