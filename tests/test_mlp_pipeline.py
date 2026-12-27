"""Offline unit tests for IDX parsing, batching, MLP architecture, and training loops."""

import gzip
from pathlib import Path
import struct

import numpy as np
import pytest

from avalanche import Tensor, data, losses, models, optim, training


def _write_idx3_gz(path: Path, images: np.ndarray) -> None:
    """Write a ``(N, H, W)`` uint8 array as a valid gzipped IDX3 file."""
    n, h, w = images.shape
    header = struct.pack(">IIII", 2051, n, h, w)
    with gzip.open(path, "wb") as f:
        f.write(header)
        f.write(images.astype(np.uint8).tobytes())


def _write_idx1_gz(path: Path, labels: np.ndarray) -> None:
    """Write a ``(N,)`` integer array as a valid gzipped IDX1 file."""
    header = struct.pack(">II", 2049, len(labels))
    with gzip.open(path, "wb") as f:
        f.write(header)
        f.write(labels.astype(np.uint8).tobytes())


def test_parse_idx_images_and_labels(tmp_path: Path) -> None:
    """Verify binary IDX3/IDX1 parsing round-trips exact arrays and rejects bad magic."""
    rng = np.random.default_rng(1)
    imgs = rng.integers(0, 256, size=(12, 4, 4), dtype=np.uint8)
    lbls = rng.integers(0, 10, size=(12,), dtype=np.uint8)

    img_path = tmp_path / "images.gz"
    lbl_path = tmp_path / "labels.gz"
    _write_idx3_gz(img_path, imgs)
    _write_idx1_gz(lbl_path, lbls)

    parsed_imgs = data._parse_idx_images(img_path)
    parsed_lbls = data._parse_idx_labels(lbl_path)
    assert np.array_equal(parsed_imgs, imgs)
    assert parsed_lbls.dtype == np.int64
    assert np.array_equal(parsed_lbls, lbls)

    # Corrupted magic number must raise ValueError
    bad_path = tmp_path / "bad.gz"
    with gzip.open(bad_path, "wb") as f:
        f.write(struct.pack(">II", 9999, 2))
        f.write(b"\x00\x01")
    with pytest.raises(ValueError, match="magic number"):
        data._parse_idx_labels(bad_path)


def test_prepare_image_dataset_split_normalize_no_leakage() -> None:
    """Verify pixel scaling, train-only standardization, and flattening."""
    rng = np.random.default_rng(2)
    train_x = rng.integers(0, 256, size=(20, 4, 4), dtype=np.uint8)
    train_y = rng.integers(0, 3, size=(20,), dtype=np.int64)
    test_x = rng.integers(0, 256, size=(5, 4, 4), dtype=np.uint8)
    test_y = rng.integers(0, 3, size=(5,), dtype=np.int64)

    ds = data._prepare_image_dataset(
        train_x, train_y, test_x, test_y, normalize=True, flatten=True, val_split=4, seed=7
    )
    assert ds.x_train.shape == (16, 16)
    assert ds.x_val.shape == (4, 16)
    assert ds.x_test.shape == (5, 16)
    assert ds.x_train.dtype == np.float32
    # Standardized strictly on x_train => train mean ≈ 0 and train std ≈ 1
    assert abs(float(np.mean(ds.x_train))) < 1e-5
    assert abs(float(np.std(ds.x_train)) - 1.0) < 1e-4


def test_batch_iterator_coverage_and_determinism() -> None:
    """Verify batch_iterator covers every sample including final partial batch."""
    x = np.arange(25, dtype=np.float32).reshape(25, 1)
    y = np.arange(25, dtype=np.int64)

    batches = list(data.batch_iterator(x, y, batch_size=8, shuffle=True, rng=np.random.default_rng(9)))
    sizes = [len(by) for _, by in batches]
    assert sizes == [8, 8, 8, 1]

    seen_y = np.concatenate([by for _, by in batches])
    assert np.array_equal(np.sort(seen_y), y)

    # Same seed yields identical shuffle order
    b1 = [by for _, by in data.batch_iterator(x, y, batch_size=8, shuffle=True, rng=np.random.default_rng(42))]
    b2 = [by for _, by in data.batch_iterator(x, y, batch_size=8, shuffle=True, rng=np.random.default_rng(42))]
    assert all(np.array_equal(a, b) for a, b in zip(b1, b2))

    with pytest.raises(ValueError, match="batch_size"):
        list(data.batch_iterator(x, y, batch_size=0))
    with pytest.raises(ValueError, match="same length"):
        list(data.batch_iterator(x[:5], y, batch_size=2))


def test_mlp_architecture_and_float32_preservation() -> None:
    """Verify MLP construction with hidden layers and empty hidden_dims."""
    mlp = models.MLP(10, [16, 8], 3, dtype=np.float32, rng=np.random.default_rng(5))
    assert len(mlp.parameters()) == 6  # 3 Linear layers * (weight + bias)

    x = Tensor(np.random.default_rng(6).normal(size=(4, 10)).astype(np.float32))
    out = mlp(x)
    assert out.shape == (4, 3)
    assert out.dtype == np.float32

    loss = out.mean()
    loss.backward()
    for p in mlp.parameters():
        assert p.dtype == np.float32
        assert p.grad is not None and p.grad.dtype == np.float32

    mlp.zero_grad()
    assert all(p.grad is None for p in mlp.parameters())

    # Linear classifier case: hidden_dims=[]
    lin_only = models.MLP(10, [], 3, dtype=np.float32, rng=np.random.default_rng(5))
    assert len(lin_only.parameters()) == 2
    assert lin_only(x).shape == (4, 3)


def test_fit_and_evaluate_synthetic_multiclass() -> None:
    """Verify fit() and evaluate() converge cleanly on a synthetic 3-class task."""
    rng = np.random.default_rng(15)
    centers = [(-2.0, -2.0), (2.0, -1.5), (0.0, 2.2)]
    xs, ys = [], []
    for cls_id, (cx, cy) in enumerate(centers):
        xs.append(rng.normal(loc=(cx, cy), scale=0.45, size=(60, 2)).astype(np.float32))
        ys.append(np.full(60, cls_id, dtype=np.int64))
    x_all = np.vstack(xs)
    y_all = np.concatenate(ys)
    perm = rng.permutation(len(x_all))
    x_train, y_train = x_all[perm[:140]], y_all[perm[:140]]
    x_val, y_val = x_all[perm[140:]], y_all[perm[140:]]

    model = models.MLP(2, [16], 3, dtype=np.float32, rng=np.random.default_rng(16))
    criterion = losses.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.05)

    history = training.fit(
        model,
        x_train,
        y_train,
        criterion,
        optimizer,
        epochs=15,
        batch_size=32,
        x_val=x_val,
        y_val=y_val,
        seed=16,
        lr_decay_epoch=10,
        lr_decay_factor=0.5,
        verbose=False,
    )

    assert len(history["train_loss"]) == 15
    assert len(history["val_acc"]) == 15
    assert history["lr"][9] == pytest.approx(0.025)
    assert history["train_loss"][-1] < history["train_loss"][0] * 0.2

    val_loss, val_acc = training.evaluate(model, x_val, y_val, criterion)
    assert np.isfinite(val_loss)
    assert val_acc >= 0.95
