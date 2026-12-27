"""Numerically stable probability activations and loss functions (NumPy-only)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .nn import Module
from .tensor import Tensor


def softmax(logits: Tensor, axis: int = -1) -> Tensor:
    """Convert raw logits into probabilities along ``axis`` without overflow.

    Subtracts the per-slice maximum (treated as a constant) before calling
    ``exp()``. Because ``exp(z - m) / sum(exp(z - m)) == exp(z) / sum(exp(z))``,
    the output probabilities and gradients are mathematically identical while
    the largest exponent is safely ``exp(0) = 1``.
    """
    max_vals = np.max(logits.data, axis=axis, keepdims=True)
    shifted = logits - max_vals
    exps = shifted.exp()
    return exps / exps.sum(axis=axis, keepdims=True)


def log_softmax(logits: Tensor, axis: int = -1) -> Tensor:
    """Compute ``log(softmax(logits))`` stably using the Log-Sum-Exp trick.

    Directly computes ``(z - m) - log(sum(exp(z - m)))`` instead of taking
    ``log()`` of probabilities, preventing both ``exp(1000) = inf`` overflow
    and ``log(0) = -inf`` underflow.
    """
    max_vals = np.max(logits.data, axis=axis, keepdims=True)
    shifted = logits - max_vals
    log_sum_exp = shifted.exp().sum(axis=axis, keepdims=True).log()
    return shifted - log_sum_exp


def _build_one_hot_targets(logits: Tensor, targets: Any) -> np.ndarray:
    """Validate integer class labels and build a matching one-hot mask array."""
    raw_targets = targets.data if isinstance(targets, Tensor) else targets
    target_arr = np.asarray(raw_targets)

    if np.issubdtype(target_arr.dtype, np.floating):
        if not np.all(np.equal(target_arr, np.floor(target_arr))):
            raise ValueError("targets must contain integer class indices.")
    elif not (
        np.issubdtype(target_arr.dtype, np.integer)
        or np.issubdtype(target_arr.dtype, np.bool_)
    ):
        raise ValueError(f"Unsupported targets dtype: {target_arr.dtype}.")

    target_idx = target_arr.astype(np.int64)
    num_classes = logits.shape[-1]

    if logits.ndim == 1:
        if target_idx.ndim != 0:
            raise ValueError(
                f"Expected scalar target for 1D logits of shape {logits.shape}, "
                f"got shape {target_idx.shape}."
            )
        cls_id = int(target_idx)
        if cls_id < 0 or cls_id >= num_classes:
            raise ValueError(
                f"Target class {cls_id} is out of range for {num_classes} classes."
            )
        one_hot = np.zeros(logits.shape, dtype=logits.dtype)
        one_hot[cls_id] = 1.0
        return one_hot

    if logits.ndim == 2:
        batch_size = logits.shape[0]
        if target_idx.shape != (batch_size,):
            raise ValueError(
                f"Expected targets shape ({batch_size},) for logits shape {logits.shape}, "
                f"got {target_idx.shape}."
            )
        if np.any(target_idx < 0) or np.any(target_idx >= num_classes):
            raise ValueError(
                f"Target class indices must lie in [0, {num_classes - 1}]."
            )
        one_hot = np.zeros(logits.shape, dtype=logits.dtype)
        one_hot[np.arange(batch_size), target_idx] = 1.0
        return one_hot

    raise ValueError(
        f"cross_entropy expects 1D or 2D logits, got shape {logits.shape}."
    )


def cross_entropy(
    logits: Tensor, targets: Any, reduction: str = "mean"
) -> Tensor:
    """Compute cross-entropy loss directly from raw logits via Log-Sum-Exp.

    Args:
        logits: Raw unnormalized scores of shape ``(C,)`` or ``(N, C)``.
        targets: Integer class index (scalar for 1D logits) or 1D array of
            shape ``(N,)`` with values in ``[0, C - 1]``.
        reduction: How to combine per-sample losses: ``"mean"``, ``"sum"``, or
            ``"none"``.
    """
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(
            f"Invalid reduction {reduction!r}; expected 'mean', 'sum', or 'none'."
        )

    one_hot = _build_one_hot_targets(logits, targets)
    log_probs = log_softmax(logits, axis=-1)
    per_sample_loss = -(log_probs * one_hot).sum(axis=-1)

    if reduction == "none":
        return per_sample_loss
    if reduction == "sum":
        return per_sample_loss.sum()
    return per_sample_loss.mean()


class CrossEntropyLoss(Module):
    """Module wrapper around numerically stable logits-based ``cross_entropy``."""

    def __init__(self, reduction: str = "mean") -> None:
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(
                f"Invalid reduction {reduction!r}; expected 'mean', 'sum', or 'none'."
            )
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Any) -> Tensor:
        return cross_entropy(logits, targets, reduction=self.reduction)

    def __repr__(self) -> str:
        return f"CrossEntropyLoss(reduction={self.reduction!r})"
