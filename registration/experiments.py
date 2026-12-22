"""Experiments: python -m registration.experiments [svd|noise|outliers|basin|scans ...] writes results/*.csv."""
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .data import load_scans
from .features import normals, voxel_downsample
from .icp import icp
from .pipeline import prepare, reconstruct
from .ransac import ransac
from .rigid import apply, compose, inverse, kabsch, pose_error, random_rotation
from .svd import lanczos, svd_jacobi, svd_lanczos, tridiagonal_eigen

RESULTS = Path("results")


def write(name: str, header: list[str], rows: list[tuple]) -> None:
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows([[f"{v:.6g}" if isinstance(v, float) else v for v in r] for r in rows])


def svd_accuracy():
    """Relative error of the smallest singular value of 3x3 matrices against a 50-digit reference."""
    import mpmath
    mpmath.mp.dps = 50
    rng = np.random.default_rng(0)

    def eigenvalue_only(M):
        Q, alpha, beta = lanczos(M.T @ M)
        return None, np.sqrt(np.maximum(tridiagonal_eigen(alpha, beta)[0], 0)), None

    solvers = {"Lanczos, sqrt(eigenvalue)": eigenvalue_only, "Lanczos, |M v|": svd_lanczos,
               "One-sided Jacobi": svd_jacobi, "LAPACK": lambda M: np.linalg.svd(M)}
    rows = []
    for power in range(15):
        errors = {k: [] for k in solvers}
        for _ in range(60):
            U, V = random_rotation(rng), random_rotation(rng)
            M = U @ np.diag([1, 10 ** (-power / 2), 10.0 ** -power]) @ V.T
            exact = float(min(mpmath.svd_r(mpmath.matrix(M.tolist()), compute_uv=False)))
            for name, f in solvers.items():
                errors[name].append(abs(f(M)[1][-1] - exact) / exact)
        rows += [(name, float(10 ** power), float(np.median(e)), float(np.max(e))) for name, e in errors.items()]
    write("svd_accuracy", ["solver", "condition", "median_error", "max_error"], rows)


def _model():
    """All ten scans in their reference poses, thinned to one point per 4 mm."""
    points = np.vstack([apply(R, t, p) for p, R, t in load_scans().values()])
    return voxel_downsample(points, 4.0)


def noise():
    """Kabsch with known matches under Gaussian noise: error against noise level and number of points."""
    model, rng, rows = _model(), np.random.default_rng(0), []
    for n in (10, 100, 1000):
        for sigma in (0.1, 0.3, 1.0, 3.0, 10.0):
            e = []
            for _ in range(200):
                p = model[rng.choice(len(model), n, replace=False)]
                truth = random_rotation(rng), rng.uniform(-100, 100, 3)
                e.append(pose_error(kabsch(p, apply(*truth, p) + rng.normal(0, sigma, p.shape)), truth, model))
            e = np.array(e)
            rows.append((n, sigma, *map(float, np.median(e, axis=0)), *map(float, np.percentile(e, 95, axis=0))))
    write("noise", ["points", "sigma_mm", "rotation_deg", "distance_mm", "rotation_deg_p95", "distance_mm_p95"], rows)


def _outlier_share(share: float) -> list[tuple]:
    model, rng, rows = _model(), np.random.default_rng([1, int(100 * share)]), []
    e = {"Kabsch": [], "RANSAC + Kabsch": []}
    for trial in range(100):
        p = model[rng.choice(len(model), 200, replace=False)]
        truth = random_rotation(rng), rng.uniform(-100, 100, 3)
        q = apply(*truth, p) + rng.normal(0, 0.5, p.shape)
        bad = rng.choice(200, round(share * 200), replace=False)
        q[bad] = apply(*truth, model[rng.choice(len(model), len(bad))])
        e["Kabsch"].append(pose_error(kabsch(p, q), truth, model))
        pose, _ = ransac(p, q, 2.0, seed=trial, min_spread=20)
        e["RANSAC + Kabsch"].append(pose_error(pose, truth, model))
    for name, v in e.items():
        v = np.array(v)
        rows.append((name, share, *map(float, np.median(v, axis=0)), *map(float, v.max(axis=0))))
    return rows


def outliers():
    """200 matches with 0.5 mm noise, of which a growing share is wrong: plain Kabsch against RANSAC."""
    with ProcessPoolExecutor(3) as pool:
        rows = [r for part in pool.map(_outlier_share, [k / 10 for k in range(10)]) for r in part]
    write("outliers", ["method", "outlier_share", "rotation_deg", "distance_mm", "rotation_deg_max",
                       "distance_mm_max"], rows)


def _basin_angle(angle: int) -> list[tuple]:
    scans, rows, trials = load_scans(), [], 40
    a, b = scans["bun045"], scans["bun000"]
    truth = compose(inverse(*b[1:]), a[1:])
    p, q = voxel_downsample(a[0], 5.0), voxel_downsample(b[0], 3.0)
    nq = normals(q, np.array([0, 0, 1.0]))
    centre = apply(*truth, p).mean(axis=0)
    tree = cKDTree(q)
    for method, n in (("Point-to-point", None), ("Point-to-plane", nq)):
        steps = []
        for trial in range(trials):
            R = random_rotation(np.random.default_rng([angle, trial]), angle)
            start = compose((R, centre - R @ centre), truth)
            wide = icp(p, q, 20.0, start, n, iterations=100, tolerance=1e-4, tree=tree)
            close = icp(p, q, 4.0, wide.pose, n, iterations=100, tolerance=1e-4, tree=tree)
            if pose_error(close.pose, truth, p)[0] < 2:
                steps.append(wide.iterations + close.iterations)
        rows.append((method, angle, len(steps) / trials, float(np.median(steps)) if steps else ""))
    return rows


def basin():
    """How far off may the first guess be? ICP on two real scans, 45 degrees apart, from rotated starts."""
    with ProcessPoolExecutor(3) as pool:
        rows = [r for part in pool.map(_basin_angle, (5, 10, 20, 30, 40, 50, 60, 75, 90, 120)) for r in part]
    write("basin", ["method", "start_angle_deg", "success_rate", "median_iterations"], rows)


def _surface_gap(clouds, poses) -> float:
    """Median distance between overlapping scans, measured along the surface normals."""
    placed = {k: apply(*poses[k], c.points) for k, c in clouds.items()}
    gaps = []
    for a in clouds:
        tree, normal = cKDTree(placed[a]), clouds[a].normal @ poses[a][0].T
        for b in clouds:
            if a != b:
                dist, idx = tree.query(placed[b], distance_upper_bound=2.0)
                ok = np.isfinite(dist)
                gaps.append(np.abs(((placed[b][ok] - placed[a][idx[ok]]) * normal[idx[ok]]).sum(axis=1)))
    return float(np.median(np.concatenate(gaps)))


def scans():
    """Register all pairs of the ten scans, rebuild the model and compare with the reference poses."""
    raw = load_scans()
    begin = time.perf_counter()
    clouds = {k: prepare(v[0]) for k, v in raw.items()}
    pairs = []

    def log(a, b, inliers, matches, result):
        truth = compose(inverse(*raw[b][1:]), raw[a][1:])
        reached = apply(*truth, clouds[a].points)
        overlap = float((clouds[b].tree.query(reached, distance_upper_bound=2.0)[0] < 2.0).mean())
        rot, dist = pose_error(result.pose, truth, clouds[a].points)
        pairs.append((a, b, overlap, matches, inliers, result.fitness, result.rmse, rot, dist))

    poses, first, tree = reconstruct(clouds, "bun000", log=log)
    seconds = time.perf_counter() - begin
    write("pairs", ["source", "target", "overlap", "matches", "inliers", "fitness", "rmse_mm", "rotation_deg",
                    "distance_mm"], pairs)
    rows = []
    for name in raw:
        truth = compose(inverse(*raw["bun000"][1:]), raw[name][1:])
        rows.append((name, len(raw[name][0]), *pose_error(first[name], truth, clouds[name].points),
                     *pose_error(poses[name], truth, clouds[name].points)))
    write("reconstruction", ["scan", "points", "tree_rotation_deg", "tree_distance_mm", "final_rotation_deg",
                             "final_distance_mm"], rows)
    (RESULTS / "poses.json").write_text(json.dumps({
        "root": "bun000", "tree": tree,
        "poses": {k: {"R": R.round(9).tolist(), "t": t.round(6).tolist()} for k, (R, t) in poses.items()}}, indent=1))
    reference = {k: compose(inverse(*raw["bun000"][1:]), v[1:]) for k, v in raw.items()}
    write("surface_gap", ["poses", "median_gap_mm"], [
        (name, _surface_gap(clouds, p)) for name, p in
        (("Spanning tree", first), ("After joint refinement", poses), ("Stanford reference", reference))])
    print(f"ten scans aligned in {seconds:.0f} s")


ALL = {"svd": svd_accuracy, "noise": noise, "outliers": outliers, "basin": basin, "scans": scans}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
