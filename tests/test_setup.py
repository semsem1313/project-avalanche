"""Environment and package smoke tests for Project Avalanche (Checkpoint 0)."""

import numpy as np

import avalanche


def test_package_imports_and_version() -> None:
    """Verify that the avalanche package imports cleanly with expected version."""
    assert avalanche.__version__ == "0.1.0"


def test_numpy_available() -> None:
    """Verify that NumPy is installed and functional in the environment."""
    arr = np.array([1.0, 2.0, 3.0])
    assert arr.shape == (3,)
    assert float(arr.sum()) == 6.0
