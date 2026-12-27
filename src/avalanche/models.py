"""Reusable neural network architectures built from Avalanche layers."""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple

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


class SimpleCNN(nn.Module):
    """Compact 2-block CNN for 28x28 grayscale classification (e.g. Fashion-MNIST).

    Architecture (default ``conv_channels=(16, 32), hidden_dim=128``):
        Conv2D(1 -> 16, k=3, p=1) -> ReLU -> MaxPool2D(2, 2)   # 28x28 -> 14x14
        Conv2D(16 -> 32, k=3, p=1) -> ReLU -> MaxPool2D(2, 2)  # 14x14 -> 7x7
        Flatten -> Linear(32 * 7 * 7 -> 128) -> ReLU -> Linear(128 -> 10)
    """

    def __init__(
        self,
        in_channels: int = 1,
        conv_channels: Tuple[int, int] = (16, 32),
        hidden_dim: int = 128,
        num_classes: int = 10,
        image_size: int = 28,
        dtype: Any = np.float32,
        rng: np.random.Generator | None = None,
    ) -> None:
        c1, c2 = conv_channels
        if image_size % 4 != 0:
            raise ValueError(
                f"image_size must be divisible by 4 for two 2x2 pools, got {image_size}."
            )
        pooled_size = image_size // 4
        flat_dim = c2 * pooled_size * pooled_size

        self.in_channels = in_channels
        self.conv_channels = (c1, c2)
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.image_size = image_size

        self.net = nn.Sequential(
            nn.Conv2D(in_channels, c1, kernel_size=3, stride=1, padding=1, dtype=dtype, rng=rng),
            nn.ReLU(),
            nn.MaxPool2D(kernel_size=2, stride=2),
            nn.Conv2D(c1, c2, kernel_size=3, stride=1, padding=1, dtype=dtype, rng=rng),
            nn.ReLU(),
            nn.MaxPool2D(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(flat_dim, hidden_dim, dtype=dtype, rng=rng),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes, dtype=dtype, rng=rng),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

    def __repr__(self) -> str:
        return (
            f"SimpleCNN(in_channels={self.in_channels}, "
            f"conv_channels={self.conv_channels}, hidden_dim={self.hidden_dim}, "
            f"num_classes={self.num_classes})"
        )
