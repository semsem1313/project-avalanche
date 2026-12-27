"""Gradient-based optimizers for Project Avalanche (NumPy-only)."""

from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np

from .tensor import Tensor


class Optimizer:
    """Base class for all parameter optimizers."""

    def __init__(self, params: Iterable[Tensor], lr: float) -> None:
        if lr <= 0.0:
            raise ValueError(f"Learning rate must be positive, got {lr}.")
        self.params: List[Tensor] = list(params)
        self.lr: float = float(lr)

    def zero_grad(self) -> None:
        """Reset accumulated gradients on all managed parameters to ``None``."""
        for param in self.params:
            param.zero_grad()

    def step(self) -> None:
        raise NotImplementedError("Subclasses must implement step().")


class SGD(Optimizer):
    """Stochastic Gradient Descent optimizer with optional momentum & L2 decay.

    Update rule for parameter ``p`` with gradient ``g``:
        g = g + weight_decay * p               (if weight_decay > 0)
        v = momentum * v + g                   (if momentum > 0)
        p = p - lr * v                         (or p - lr * g if momentum == 0)
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-2,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr)
        if momentum < 0.0:
            raise ValueError(f"momentum must be non-negative, got {momentum}.")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative, got {weight_decay}.")

        self.momentum: float = float(momentum)
        self.weight_decay: float = float(weight_decay)
        self._velocities: List[np.ndarray | None] = [None] * len(self.params)

    def step(self) -> None:
        for idx, param in enumerate(self.params):
            if param.grad is None:
                continue

            g = param.grad
            if self.weight_decay != 0.0:
                g = g + self.weight_decay * param.data

            if self.momentum != 0.0:
                prev_v = self._velocities[idx]
                v = g.copy() if prev_v is None else (self.momentum * prev_v + g)
                self._velocities[idx] = v.astype(param.dtype, copy=False)
                update = self._velocities[idx]
            else:
                update = g

            param.data = (param.data - self.lr * update).astype(param.dtype, copy=False)


class Adam(Optimizer):
    """Adaptive Moment Estimation (Adam) optimizer with bias correction.

    Tracks per-parameter exponential moving averages of the gradient (``m``,
    1st moment / momentum) and squared gradient (``v``, 2nd moment / adaptive
    scale), applies bias correction for early steps, and updates each parameter
    with its own adapted step size:
        t     = t + 1
        m     = beta1 * m + (1 - beta1) * g
        v     = beta2 * v + (1 - beta2) * g^2
        m_hat = m / (1 - beta1^t)
        v_hat = v / (1 - beta2^t)
        p     = p - lr * m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr)
        beta1, beta2 = betas
        if not (0.0 <= beta1 < 1.0):
            raise ValueError(f"beta1 must be in [0, 1), got {beta1}.")
        if not (0.0 <= beta2 < 1.0):
            raise ValueError(f"beta2 must be in [0, 1), got {beta2}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative, got {weight_decay}.")

        self.beta1: float = float(beta1)
        self.beta2: float = float(beta2)
        self.eps: float = float(eps)
        self.weight_decay: float = float(weight_decay)

        self._steps: List[int] = [0] * len(self.params)
        self._m: List[np.ndarray] = [np.zeros_like(p.data) for p in self.params]
        self._v: List[np.ndarray] = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for idx, param in enumerate(self.params):
            if param.grad is None:
                continue

            self._steps[idx] += 1
            t = self._steps[idx]

            g = param.grad
            if self.weight_decay != 0.0:
                g = g + self.weight_decay * param.data

            m = (self.beta1 * self._m[idx] + (1.0 - self.beta1) * g).astype(
                param.dtype, copy=False
            )
            v = (self.beta2 * self._v[idx] + (1.0 - self.beta2) * (g * g)).astype(
                param.dtype, copy=False
            )
            self._m[idx] = m
            self._v[idx] = v

            m_hat = m / (1.0 - self.beta1 ** t)
            v_hat = v / (1.0 - self.beta2 ** t)
            param.data = (
                param.data - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            ).astype(param.dtype, copy=False)
