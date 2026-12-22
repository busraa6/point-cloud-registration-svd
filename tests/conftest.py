import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def blob():
    """A closed bumpy surface without symmetry, about 100 units wide."""
    rng = np.random.default_rng(3)
    d = rng.normal(size=(9000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    bumps = rng.normal(size=(9, 3))
    bumps /= np.linalg.norm(bumps, axis=1, keepdims=True)
    height = rng.uniform(6, 22, 9)
    r = 40 + (height * np.exp(-(1 - d @ bumps.T) / 0.06)).sum(axis=1)
    return d * r[:, None] * [1.0, 0.8, 1.25]
