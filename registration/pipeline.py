"""From raw scans to one aligned model, without given correspondences."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from .features import fpfh, match, normals, voxel_downsample
from .icp import icp
from .ransac import ransac
from .rigid import apply, compose, inverse

SCANNER = np.array([0.0, 0.0, 1.0])       # the range scanner looks along the z axis of every scan


@dataclass
class Cloud:
    """A scan prepared at two resolutions."""
    points: np.ndarray
    normal: np.ndarray
    coarse: np.ndarray
    coarse_normal: np.ndarray
    feature: np.ndarray
    tree: cKDTree


def prepare(points: np.ndarray, voxel: float = 3.0, fine: float = 1.5, view=SCANNER) -> Cloud:
    p, c = voxel_downsample(points, fine), voxel_downsample(points, voxel)
    cn = normals(c, view)
    return Cloud(p, normals(p, view), c, cn, fpfh(c, cn, 5 * voxel), cKDTree(p))


def register(source: Cloud, target: Cloud, voxel: float = 3.0, seed: int = 0):
    """Pose of source in the frame of target: matched descriptors, RANSAC, then point-to-plane ICP."""
    pairs = match(source.feature, target.feature)
    start, inliers = ransac(source.coarse[pairs[:, 0]], target.coarse[pairs[:, 1]], 1.5 * voxel, seed=seed,
                            min_spread=4 * voxel)
    result = icp(source.points, target.points, 2 * voxel, start, target.normal, tree=target.tree)
    result = icp(source.points, target.points, 0.7 * voxel, result.pose, target.normal, tree=target.tree)
    return result, int(inliers.sum()), len(pairs)


def reconstruct(clouds: dict[str, Cloud], root: str, voxel: float = 3.0, log=lambda *_: None):
    """Pose of every scan in the frame of `root`.

    All pairs are registered, and the most reliable ones (most RANSAC inliers) form a spanning tree. Then each
    scan is refined against all the others together, which spreads the error over the whole model.
    """
    names = list(clouds)
    edges = []
    for a, b in combinations(names, 2):
        result, inliers, matches = register(clouds[a], clouds[b], voxel)
        edges.append((inliers, a, b, result, matches))
        log(a, b, inliers, matches, result)
    edges.sort(key=lambda e: -e[0])

    poses, tree = {root: (np.eye(3), np.zeros(3))}, []
    while len(poses) < len(names):
        inliers, a, b, result, _ = next(e for e in edges if (e[1] in poses) != (e[2] in poses))
        if a in poses:
            poses[b] = compose(poses[a], inverse(*result.pose))
        else:
            poses[a] = compose(poses[b], result.pose)
        tree.append((a, b, inliers))
    first = dict(poses)

    for _ in range(10):
        for name in names:
            if name == root:
                continue
            others = [n for n in names if n != name]
            target = np.vstack([apply(*poses[n], clouds[n].points) for n in others])
            normal = np.vstack([clouds[n].normal @ poses[n][0].T for n in others])
            poses[name] = icp(clouds[name].points, target, 0.7 * voxel, poses[name], normal, iterations=5).pose
    return poses, first, tree
