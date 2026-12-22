"""Rigid transformations and the Kabsch-Umeyama algorithm."""
import numpy as np

from .svd import svd_jacobi


def kabsch(source: np.ndarray, target: np.ndarray, weights: np.ndarray | None = None, svd=svd_jacobi):
    """Rotation R and translation t that minimise sum w |R p + t - q|^2 over matched points p, q.

    The sign of the last singular direction is flipped when needed, so R is a rotation and never a reflection.
    """
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.shape != target.shape or len(source) < 3:
        raise ValueError("need at least three matched points")
    w = np.full(len(source), 1 / len(source)) if weights is None else np.asarray(weights, float) / np.sum(weights)
    p_mean, q_mean = w @ source, w @ target
    H = (source - p_mean).T @ ((target - q_mean) * w[:, None])
    U, _, Vt = svd(H)
    sign = np.sign(np.linalg.det(U) * np.linalg.det(Vt))
    R = Vt.T @ np.diag([1.0, 1.0, sign]) @ U.T
    return R, q_mean - R @ p_mean


def apply(R: np.ndarray, t: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ R.T + t


def compose(second, first):
    """The transformation that applies `first` and then `second`."""
    return second[0] @ first[0], second[0] @ first[1] + second[1]


def inverse(R: np.ndarray, t: np.ndarray):
    return R.T, -R.T @ t


def rotation_angle(R: np.ndarray) -> float:
    """Angle of a rotation in degrees, accurate also for very small angles."""
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return float(np.degrees(np.arctan2(np.linalg.norm(axis), np.trace(R) - 1)))


def pose_error(estimate, truth, points: np.ndarray) -> tuple[float, float]:
    """Rotation error in degrees and mean distance between the points under the two poses."""
    d = apply(*estimate, points) - apply(*truth, points)
    return rotation_angle(estimate[0] @ truth[0].T), float(np.linalg.norm(d, axis=1).mean())


def random_rotation(rng: np.random.Generator, degrees: float | None = None) -> np.ndarray:
    """Rotation about a random axis; uniform over all rotations when no angle is given."""
    if degrees is None:
        x, y, z, w = (q := rng.normal(size=4)) / np.linalg.norm(q)
        angle, axis = 2 * np.arctan2(np.linalg.norm([x, y, z]), w), np.array([x, y, z])
    else:
        angle, axis = np.radians(degrees), rng.normal(size=3)
    x, y, z = axis / np.linalg.norm(axis)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
