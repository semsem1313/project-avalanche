"""Reusable training and evaluation loops for Project Avalanche (NumPy-only)."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Tuple

import numpy as np

from . import nn, optim
from .data import batch_iterator
from .tensor import Tensor


def evaluate(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    criterion: nn.Module,
    batch_size: int = 256,
) -> Tuple[float, float]:
    """Evaluate average loss and top-1 classification accuracy without updating weights."""
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x_batch, y_batch in batch_iterator(x, y, batch_size=batch_size, shuffle=False):
        n = len(y_batch)
        logits = model(Tensor(x_batch, requires_grad=False))
        loss = criterion(logits, y_batch)

        preds = np.argmax(logits.data, axis=1)
        total_loss += loss.item() * n
        total_correct += int(np.sum(preds == y_batch))
        total_samples += n

    if total_samples == 0:
        raise ValueError("Cannot evaluate on an empty dataset.")
    return total_loss / total_samples, total_correct / total_samples


def train_epoch(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    batch_size: int = 128,
    rng: np.random.Generator | None = None,
    augment_fn: Callable[[np.ndarray, np.random.Generator], np.ndarray] | None = None,
) -> Tuple[float, float]:
    """Run one full pass (epoch) over shuffled mini-batches and update parameters."""
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    generator = rng if rng is not None else np.random.default_rng()

    for x_batch, y_batch in batch_iterator(
        x_train, y_train, batch_size=batch_size, shuffle=True, rng=generator
    ):
        if augment_fn is not None:
            x_batch = augment_fn(x_batch, generator)
        n = len(y_batch)
        optimizer.zero_grad()
        logits = model(Tensor(x_batch, requires_grad=False))
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        preds = np.argmax(logits.data, axis=1)
        total_loss += loss.item() * n
        total_correct += int(np.sum(preds == y_batch))
        total_samples += n

    if total_samples == 0:
        raise ValueError("Cannot train on an empty dataset.")
    return total_loss / total_samples, total_correct / total_samples


def fit(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    epochs: int,
    batch_size: int = 128,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    seed: int = 42,
    lr_decay_epoch: int | None = None,
    lr_decay_factor: float = 0.5,
    augment_fn: Callable[[np.ndarray, np.random.Generator], np.ndarray] | None = None,
    verbose: bool = True,
) -> Dict[str, List[float]]:
    """Train ``model`` for ``epochs`` epochs and return per-epoch metric history."""
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}.")
    if (x_val is None) != (y_val is None):
        raise ValueError("Both x_val and y_val must be provided together, or neither.")

    rng = np.random.default_rng(seed)
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_time_sec": [],
        "lr": [],
    }

    for epoch in range(1, epochs + 1):
        if lr_decay_epoch is not None and epoch == lr_decay_epoch:
            optimizer.lr *= lr_decay_factor

        start = time.perf_counter()
        train_loss, train_acc = train_epoch(
            model,
            x_train,
            y_train,
            criterion,
            optimizer,
            batch_size=batch_size,
            rng=rng,
            augment_fn=augment_fn,
        )
        elapsed = time.perf_counter() - start

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["epoch_time_sec"].append(elapsed)
        history["lr"].append(optimizer.lr)

        msg = (
            f"Epoch {epoch:02d}/{epochs:02d} | lr={optimizer.lr:.2e} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc * 100:.2f}%"
        )
        if x_val is not None and y_val is not None:
            val_loss, val_acc = evaluate(model, x_val, y_val, criterion)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            msg += f" | val_loss={val_loss:.4f} | val_acc={val_acc * 100:.2f}%"
        msg += f" | {elapsed:.2f}s"

        if verbose:
            print(msg, flush=True)

    return history
