"""The Stanford Bunny range scans: python -m registration.data downloads them into data/bunny."""
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz"
FOLDER = Path("data")
SCANS = FOLDER / "bunny" / "data"


def download() -> None:
    if (SCANS / "bun.conf").exists():
        return
    FOLDER.mkdir(exist_ok=True)
    archive = FOLDER / "bunny.tar.gz"
    urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(FOLDER, filter="data")          # refuses paths outside the folder
    archive.unlink()


def read_ply(path: Path) -> np.ndarray:
    """Vertices of an ASCII PLY file."""
    with open(path, encoding="ascii", errors="replace") as f:
        count = 0
        for line in f:
            if line.startswith("element vertex"):
                count = int(line.split()[-1])
            if line.strip() == "end_header":
                break
        points = np.loadtxt(f, usecols=(0, 1, 2), max_rows=count, ndmin=2)
    if len(points) != count or count == 0:
        raise ValueError(f"no vertices in {path}")
    return points


def quaternion_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = x * x + y * y + z * z + w * w
    x, y, z, w = np.array([x, y, z, w]) / np.sqrt(n)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_scans() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Points in millimetres with the reference pose (R, t) of every scan: aligned = points @ R.T + t."""
    download()
    scans = {}
    for line in (SCANS / "bun.conf").read_text().splitlines():
        parts = line.split()
        if parts and parts[0] == "bmesh":
            t = 1000 * np.array(parts[2:5], float)
            # the file stores the inverse rotation, so the quaternion is conjugated
            R = quaternion_matrix(*map(float, parts[5:9])).T
            scans[Path(parts[1]).stem] = (1000 * read_ply(SCANS / parts[1]), R, t)
    return scans


if __name__ == "__main__":
    download()
    print(f"{len(load_scans())} scans in {SCANS}")
