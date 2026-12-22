"""Align two point clouds from the command line.

    python -m registration.align source.txt target.txt --matches pairs.txt     known matches: Kabsch
    python -m registration.align source.ply target.ply                         no matches: FPFH, RANSAC, ICP

Writes rotation.txt, translation.txt and merged.txt (the target plus the source points it does not cover).
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .data import read_ply
from .pipeline import prepare, register
from .rigid import apply, kabsch


def load(path: str) -> np.ndarray:
    points = read_ply(Path(path)) if path.endswith(".ply") else np.loadtxt(path, ndmin=2)[:, :3]
    if not np.isfinite(points).all():
        raise SystemExit(f"{path} contains invalid numbers")
    return points


def merge(moved: np.ndarray, target: np.ndarray, gap: float) -> np.ndarray:
    """The target and those moved source points that are farther than `gap` from it."""
    return np.vstack([target, moved[cKDTree(target).query(moved)[0] > gap]])


def main(argv=None):
    a = argparse.ArgumentParser(prog="python -m registration.align", description=__doc__.split("\n")[0])
    a.add_argument("source")
    a.add_argument("target")
    a.add_argument("--matches", help="text file with two columns: row in source, row in target (from 0)")
    a.add_argument("--voxel", type=float, help="working resolution; default: 1/80 of the target's diagonal")
    a.add_argument("--view", type=float, nargs=3, metavar=("X", "Y", "Z"),
                   help="direction from the object to the scanner, the same in both scans; helps with range scans")
    a.add_argument("--out", default="aligned", help="output folder")
    args = a.parse_args(argv)

    source, target = load(args.source), load(args.target)
    voxel = args.voxel or float(np.linalg.norm(np.ptp(target, axis=0))) / 80
    if args.matches:
        pairs = np.loadtxt(args.matches, ndmin=2).astype(int)
        p, q = source[pairs[:, 0]], target[pairs[:, 1]]
        R, t = kabsch(p, q)
        print(f"{len(pairs)} matches, RMSE {np.sqrt(((apply(R, t, p) - q) ** 2).sum(axis=1).mean()):.6g}")
    else:
        view = None if args.view is None else np.array(args.view)
        result, inliers, matches = register(prepare(source, voxel, voxel / 2, view),
                                            prepare(target, voxel, voxel / 2, view), voxel)
        R, t = result.pose
        print(f"{inliers} of {matches} matches agree, overlap {result.fitness:.0%}, RMSE {result.rmse:.6g}")
        if inliers < 30:
            print("Warning: few matches agree; the scans may not overlap enough, so check the result.")
    print("rotation\n", R.round(6), "\ntranslation\n", t.round(6), sep="")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "rotation.txt", R)
    np.savetxt(out / "translation.txt", t)
    np.savetxt(out / "merged.txt", merge(apply(R, t, source), target, voxel / 4), fmt="%.8g")


if __name__ == "__main__":
    main()
