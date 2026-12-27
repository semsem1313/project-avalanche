"""Dataset downloading, IDX binary parsing, preprocessing, and mini-batch helpers.

Uses NumPy and Python's standard library only — no external ML frameworks.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
from pathlib import Path
import struct
from typing import Any, Iterator, Sequence, Tuple
import urllib.error
import urllib.request

import numpy as np

MNIST_MIRRORS: Tuple[str, ...] = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)

MNIST_FILES: Tuple[str, ...] = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)

FASHION_MNIST_MIRRORS: Tuple[str, ...] = (
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
)

FASHION_MNIST_CLASSES: Tuple[str, ...] = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)


@dataclass
class ImageDataset:
    """Container holding train, validation, and test splits plus normalization stats."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    mean: float = 0.0
    std: float = 1.0


def _parse_idx_images(gz_path: Path) -> np.ndarray:
    """Parse a gzipped IDX3 image file into a uint8 array of shape ``(N, H, W)``."""
    with gzip.open(gz_path, "rb") as f:
        header = f.read(16)
        if len(header) != 16:
            raise ValueError(f"Invalid IDX3 image header in {gz_path}.")
        magic, num_images, rows, cols = struct.unpack(">IIII", header)
        if magic != 2051:
            raise ValueError(
                f"Expected IDX3 magic number 2051 in {gz_path}, got {magic}."
            )
        raw = f.read()

    expected_bytes = num_images * rows * cols
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Expected {expected_bytes} image bytes in {gz_path}, got {len(raw)}."
        )
    return np.frombuffer(raw, dtype=np.uint8).reshape(num_images, rows, cols)


def _parse_idx_labels(gz_path: Path) -> np.ndarray:
    """Parse a gzipped IDX1 label file into an int64 array of shape ``(N,)``."""
    with gzip.open(gz_path, "rb") as f:
        header = f.read(8)
        if len(header) != 8:
            raise ValueError(f"Invalid IDX1 label header in {gz_path}.")
        magic, num_labels = struct.unpack(">II", header)
        if magic != 2049:
            raise ValueError(
                f"Expected IDX1 magic number 2049 in {gz_path}, got {magic}."
            )
        raw = f.read()

    if len(raw) != num_labels:
        raise ValueError(
            f"Expected {num_labels} label bytes in {gz_path}, got {len(raw)}."
        )
    return np.frombuffer(raw, dtype=np.uint8).astype(np.int64)


def _download_file(mirrors: Sequence[str], filename: str, dest_dir: Path) -> Path:
    """Download ``filename`` into ``dest_dir`` unless already cached locally."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    target_path = dest_dir / filename
    if target_path.exists() and target_path.stat().st_size > 0:
        return target_path

    last_error: Exception | None = None
    for base_url in mirrors:
        url = base_url.rstrip("/") + "/" + filename
        try:
            tmp_path = target_path.with_suffix(target_path.suffix + ".part")
            urllib.request.urlretrieve(url, tmp_path)
            tmp_path.replace(target_path)
            return target_path
        except (urllib.error.URLError, OSError) as exc:
            last_error = exc

    raise RuntimeError(
        f"Failed to download {filename} from all configured mirrors: {mirrors}. "
        f"Last error: {last_error}"
    )


def _prepare_image_dataset(
    raw_train_x: np.ndarray,
    raw_train_y: np.ndarray,
    raw_test_x: np.ndarray,
    raw_test_y: np.ndarray,
    normalize: bool = True,
    flatten: bool = True,
    add_channel_dim: bool = False,
    val_split: int = 5000,
    seed: int = 42,
    dtype: Any = np.float32,
) -> ImageDataset:
    """Scale pixels to [0, 1], split train/val, standardize from train only, and optionally flatten."""
    if val_split < 0 or val_split >= len(raw_train_x):
        raise ValueError(
            f"val_split must be in [0, {len(raw_train_x) - 1}], got {val_split}."
        )

    all_train_x = raw_train_x.astype(dtype) / dtype(255.0)
    test_x = raw_test_x.astype(dtype) / dtype(255.0)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(all_train_x))
    val_idx = perm[:val_split]
    train_idx = perm[val_split:]

    x_train = all_train_x[train_idx]
    y_train = raw_train_y[train_idx].astype(np.int64, copy=False)
    x_val = all_train_x[val_idx]
    y_val = raw_train_y[val_idx].astype(np.int64, copy=False)
    y_test = raw_test_y.astype(np.int64, copy=False)

    if normalize:
        # Compute mean & std strictly from the training split to prevent data leakage.
        mean = float(np.mean(x_train))
        std = float(np.std(x_train))
        if std == 0.0:
            std = 1.0
        x_train = ((x_train - mean) / std).astype(dtype, copy=False)
        x_val = ((x_val - mean) / std).astype(dtype, copy=False)
        test_x = ((test_x - mean) / std).astype(dtype, copy=False)
    else:
        mean = 0.0
        std = 1.0

    if flatten:
        x_train = x_train.reshape(len(x_train), -1)
        x_val = x_val.reshape(len(x_val), -1)
        test_x = test_x.reshape(len(test_x), -1)
    elif add_channel_dim:
        # Shape (N, H, W) -> (N, 1, H, W) for Conv2D layers.
        x_train = x_train[:, None, :, :]
        x_val = x_val[:, None, :, :]
        test_x = test_x[:, None, :, :]

    return ImageDataset(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=test_x,
        y_test=y_test,
        mean=mean,
        std=std,
    )


def load_mnist(
    data_dir: str | Path = "datasets/mnist",
    normalize: bool = True,
    flatten: bool = True,
    val_split: int = 5000,
    seed: int = 42,
    dtype: Any = np.float32,
) -> ImageDataset:
    """Download (if needed), parse, split, and preprocess the MNIST digit dataset."""
    dest = Path(data_dir)
    paths = [_download_file(MNIST_MIRRORS, fname, dest) for fname in MNIST_FILES]
    raw_train_x = _parse_idx_images(paths[0])
    raw_train_y = _parse_idx_labels(paths[1])
    raw_test_x = _parse_idx_images(paths[2])
    raw_test_y = _parse_idx_labels(paths[3])

    return _prepare_image_dataset(
        raw_train_x=raw_train_x,
        raw_train_y=raw_train_y,
        raw_test_x=raw_test_x,
        raw_test_y=raw_test_y,
        normalize=normalize,
        flatten=flatten,
        val_split=val_split,
        seed=seed,
        dtype=dtype,
    )


def load_fashion_mnist(
    data_dir: str | Path = "datasets/fashion_mnist",
    normalize: bool = True,
    flatten: bool = False,
    add_channel_dim: bool = True,
    val_split: int = 5000,
    seed: int = 42,
    dtype: Any = np.float32,
) -> ImageDataset:
    """Download (if needed), parse, split, and preprocess Fashion-MNIST.

    Defaults to 4D ``(N, 1, 28, 28)`` layout ready for ``nn.Conv2D``.
    """
    dest = Path(data_dir)
    paths = [_download_file(FASHION_MNIST_MIRRORS, fname, dest) for fname in MNIST_FILES]
    raw_train_x = _parse_idx_images(paths[0])
    raw_train_y = _parse_idx_labels(paths[1])
    raw_test_x = _parse_idx_images(paths[2])
    raw_test_y = _parse_idx_labels(paths[3])

    return _prepare_image_dataset(
        raw_train_x=raw_train_x,
        raw_train_y=raw_train_y,
        raw_test_x=raw_test_x,
        raw_test_y=raw_test_y,
        normalize=normalize,
        flatten=flatten,
        add_channel_dim=add_channel_dim,
        val_split=val_split,
        seed=seed,
        dtype=dtype,
    )


def batch_iterator(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
    rng: np.random.Generator | None = None,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield consecutive mini-batches ``(x_batch, y_batch)`` over a dataset."""
    if len(x) != len(y):
        raise ValueError(
            f"x and y must have the same length, got {len(x)} and {len(y)}."
        )
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    num_samples = len(x)
    if shuffle:
        generator = rng if rng is not None else np.random.default_rng()
        indices = generator.permutation(num_samples)
    else:
        indices = np.arange(num_samples)

    for start in range(0, num_samples, batch_size):
        batch_idx = indices[start : start + batch_size]
        yield x[batch_idx], y[batch_idx]
