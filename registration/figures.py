"""Figures from the saved results: python -m registration.figures [model|animation|plots ...]"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .data import load_scans
from .features import normals
from .pipeline import SCANNER
from .render import COLOURS, render, turn
from .rigid import apply

matplotlib.use("Agg")
OUT, RESULTS = Path("docs"), Path("results")
BLUE, ORANGE, GREEN, GREY, INK = "#257de0", "#e76624", "#00a888", "#8a94a0", "#20262e"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.grid": True,
                     "grid.color": "#e7eaee", "axes.axisbelow": True, "legend.frameon": False})


def _middle(points: np.ndarray) -> np.ndarray:
    """Centre of the bounding box, ignoring a few stray points."""
    return np.percentile(points, [0.1, 99.9], axis=0).mean(axis=0)


def _scene(step: int = 1):
    """Points and normals of every scan with the estimated poses, plus the centre of the aligned model."""
    poses = json.loads((RESULTS / "poses.json").read_text())["poses"]
    scans = []
    for name, (p, _, _) in load_scans().items():
        p = p[cKDTree(p).query(p, k=8)[0][:, -1] < 4]                 # drop isolated points of the raw scan
        n = normals(p, SCANNER, k=16)
        scans.append((name, p[::step], n[::step], np.array(poses[name]["R"]), np.array(poses[name]["t"])))
    placed = np.vstack([apply(R, t, p) for _, p, _, R, t in scans])
    return scans, _middle(placed)


def _fraction(R: np.ndarray, share: float) -> np.ndarray:
    """The rotation about the same axis by a share of the angle."""
    values, vectors = np.linalg.eig(R)
    axis = np.real(vectors[:, np.argmin(np.abs(values - 1))])
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    angle = share * np.arctan2(-np.trace(K @ R) / 2, (np.trace(R) - 1) / 2)
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def _shrink(image: np.ndarray, factor: int = 2) -> Image.Image:
    im = Image.fromarray((255 * image).round().astype(np.uint8))
    return im.resize((im.width // factor, im.height // factor), Image.LANCZOS)


def model():
    """Raw scans as they come from the scanner, the aligned scans, and the merged surface from four sides."""
    scans, centre = _scene()
    tints = [np.broadcast_to(c, p.shape) for c, (_, p, _, _, _) in zip(COLOURS, scans)]
    raw = np.vstack([p for _, p, _, _, _ in scans])
    raw_n, tint = np.vstack([n for _, _, n, _, _ in scans]), np.vstack(tints)
    done = np.vstack([apply(R, t, p) for _, p, _, R, t in scans])
    done_n = np.vstack([n @ R.T for _, _, n, R, _ in scans])
    size, view = (1240, 1240), turn(0, 8)
    before = render(raw, raw_n, tint, view, _middle(raw), 5.4, size, 3)
    after = render(done, done_n, tint, view, centre, 6.6, size, 3)
    plain = render(done, done_n, np.array([0.86, 0.80, 0.72]), view, centre, 6.6, size, 3)
    _shrink(np.hstack([before, after, plain])).save(OUT / "alignment.png", optimize=True)
    around = [render(done, done_n, tint, turn(yaw, 8), centre, 4.6, (900, 900), 2) for yaw in (0, 90, 180, 270)]
    _shrink(np.hstack(around)).save(OUT / "four_sides.png", optimize=True)


def animation():
    """The scans move from their raw poses to the estimated ones, then the model turns once."""
    scans, centre = _scene(step=3)
    start_centre = [p.mean(axis=0) for _, p, _, _, _ in scans]
    angles = 2 * np.pi * np.arange(len(scans)) / len(scans)
    frames, clay = [], np.array([0.86, 0.80, 0.72])
    timeline = [("move", s) for s in [0] * 5 + list(np.linspace(0, 1, 26)) + [1] * 4]
    timeline += [("turn", s) for s in np.linspace(0, 1, 49)[1:]]
    for phase, s in timeline:
        ease = 3 * s ** 2 - 2 * s ** 3 if phase == "move" else 1.0
        P, N, C = [], [], []
        for k, (_, p, n, R, t) in enumerate(scans):
            Rk = _fraction(R, ease)
            ring = centre + 87 * np.array([np.cos(angles[k]), 0.82 * np.sin(angles[k]), 0])
            middle = (1 - ease) * ring + ease * (R @ start_centre[k] + t)
            P.append((p - start_centre[k]) @ Rk.T * (0.38 + 0.62 * ease) + middle)
            N.append(n @ Rk.T)
            fade = np.clip((s - 0.45) / 0.15, 0, 1) if phase == "turn" else 0
            C.append(np.broadcast_to((1 - fade) * COLOURS[k] + fade * clay, p.shape))
        yaw = 360 * s if phase == "turn" else 0
        image = render(np.vstack(P), np.vstack(N), np.vstack(C), turn(yaw, 8), centre, 3.9, (960, 960), 3)
        frames.append(_shrink(image))
    strip = Image.new("RGB", (480 * 3, 480))
    for i, k in enumerate((18, 40, -1)):
        strip.paste(frames[k], (480 * i, 0))
    palette = strip.quantize(96)
    frames = [f.quantize(palette=palette, dither=0) for f in frames]
    frames[0].save(OUT / "bunny.gif", save_all=True, append_images=frames[1:], duration=70, loop=0, optimize=True)


def _read(name: str) -> list[dict]:
    def number(v):
        try:
            return float(v)
        except ValueError:
            return v
    with open(RESULTS / f"{name}.csv", encoding="utf-8") as f:
        return [{k: number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _lines(ax, rows, by, x, y, styles):
    for name, (colour, marker) in styles.items():
        part = [r for r in rows if r[by] == name]
        ax.plot([r[x] for r in part], [r[y] for r in part], color=colour, marker=marker, ms=5, lw=2, label=name)


def plots():
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    rows = [{**r, "median_error": max(r["median_error"], 1e-16)} for r in _read("svd_accuracy")]
    _lines(ax, rows, "solver", "condition", "median_error", {
        "Lanczos, sqrt(eigenvalue)": (ORANGE, "o"), "Lanczos, |M v|": (GREEN, "s"),
        "One-sided Jacobi": (BLUE, "D"), "LAPACK": (GREY, "x")})
    ax.set(xscale="log", yscale="log", ylim=(5e-17, 1e6), xlabel="Condition number of the matrix",
           ylabel="Relative error of the smallest\nsingular value (median)")
    ax.axhline(1, color=GREY, lw=1)
    ax.text(1.2, 1.6, "no correct digit above this line", color="#5b6570", fontsize=9)
    ax.legend(loc="lower right")
    fig.savefig(OUT / "svd_accuracy.png", dpi=150)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4), layout="constrained")
    rows = [{**r, "outlier_share": 100 * r["outlier_share"]} for r in _read("outliers")]
    _lines(axes[0], rows, "method", "outlier_share", "rotation_deg",
           {"Kabsch": (ORANGE, "o"), "RANSAC + Kabsch": (BLUE, "D")})
    axes[0].set(yscale="log", xlabel="Wrong matches (%)", ylabel="Rotation error (degrees, median)")
    axes[0].set_title("Wrong matches", loc="left", weight="bold", fontsize=11)
    axes[0].legend(loc="center right")

    rows = [{**r, "success_rate": 100 * r["success_rate"]} for r in _read("basin")]
    _lines(axes[1], rows, "method", "start_angle_deg", "success_rate",
           {"Point-to-point": (ORANGE, "o"), "Point-to-plane": (BLUE, "D")})
    axes[1].set(ylim=(0, 104), xlabel="Rotation error of the first guess (degrees)", ylabel="ICP success (%)")
    axes[1].set_title("ICP needs a good first guess", loc="left", weight="bold", fontsize=11)
    axes[1].legend(loc="lower left")

    rows = _read("pairs")
    good = [r["rotation_deg"] < 2 for r in rows]
    for ok, colour, marker, name in ((True, BLUE, "D", "within 2 degrees"), (False, ORANGE, "o", "failed")):
        part = [r for r, g in zip(rows, good) if g == ok]
        axes[2].scatter([100 * r["overlap"] for r in part], [r["rotation_deg"] for r in part], c=colour,
                        marker=marker, s=34, edgecolors="white", linewidths=0.6, label=name)
    axes[2].set(yscale="log", xlabel="Overlap of the two scans (%)", ylabel="Rotation error (degrees)")
    axes[2].set_title("All 45 scan pairs, no first guess", loc="left", weight="bold", fontsize=11)
    axes[2].legend(loc="upper right")
    fig.savefig(OUT / "experiments.png", dpi=150)


ALL = {"model": model, "animation": animation, "plots": plots}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or ALL:
        ALL[name]()
