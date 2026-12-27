"""Reusable neural network architectures built from Avalanche layers."""

from __future__ import annotations

from typing import Any, List, Sequence

import numpy as np

from . import nn
from .tensor import Tensor


class MLP(nn.Module):
    """Configurable Multilayer Perceptron outputting raw class logits.

    Stacks ``Linear -> ReLU`` for each width in ``hidden_dims``, followed by a
    final ``Linear`` layer mapping to ``num_classes`` logits (without Softmax,
    so it pairs directly with numerically stable ``CrossEntropyLoss``).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        num_classes: int,
        dtype: Any = np.float32,
        rng: np.random.Generator | None = None,
    ) -> None:
        if input_dim <= 0 or num_classes <= 0:
            raise ValueError(
                f"input_dim and num_classes must be positive, got ({input_dim}, {num_classes})."
            )

        self.input_dim: int = input_dim
        self.hidden_dims: List[int] = list(hidden_dims)
        self.num_classes: int = num_classes

        layers: List[nn.Module] = []
        prev_dim = input_dim
        for h_dim in self.hidden_dims:
            if h_dim <= 0:
                raise ValueError(f"Hidden dimension must be positive, got {h_dim}.")
            layers.append(nn.Linear(prev_dim, h_dim, dtype=dtype, rng=rng))
            layers.append(nn.ReLU())
            prev_dim = h_dim

        # Output layer produces raw logits (no Softmax needed with CrossEntropyLoss).
        layers.append(nn.Linear(prev_dim, num_classes, dtype=dtype, rng=rng))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

    def __repr__(self) -> str:
        dims = [self.input_dim, *self.hidden_dims, self.num_classes]
        return f"MLP(dims={dims})"
