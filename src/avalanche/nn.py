"""Neural network building blocks built on top of Avalanche Tensors (NumPy-only)."""

from __future__ import annotations

from typing import Any, List, Set, Tuple

import numpy as np

from .conv import _pair, conv2d, max_pool2d
from .tensor import Tensor


class Module:
    """Base class for all neural network layers and models.

    Subclasses implement ``forward()`` and store learnable ``Tensor`` parameters
    (or nested ``Module`` objects / lists / tuples of them) as attributes.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Tensor:
        raise NotImplementedError("Subclasses must implement forward().")

    def parameters(self) -> List[Tensor]:
        """Recursively collect all unique trainable ``Tensor`` parameters."""
        params: List[Tensor] = []
        seen: Set[int] = set()

        def _collect(obj: Any) -> None:
            if isinstance(obj, Tensor):
                if obj.requires_grad and id(obj) not in seen:
                    seen.add(id(obj))
                    params.append(obj)
            elif isinstance(obj, Module):
                for value in obj.__dict__.values():
                    _collect(value)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    _collect(item)

        _collect(self)
        return params

    def zero_grad(self) -> None:
        """Reset accumulated gradients on every trainable parameter to ``None``."""
        for param in self.parameters():
            param.zero_grad()


class Linear(Module):
    """Fully connected layer computing ``output = input @ weight + bias``.

    Weights have shape ``(in_features, out_features)`` and are initialized with
    He/Kaiming normal scaling ``sqrt(2 / in_features)`` so activations stay well
    scaled when paired with ReLU. Biases start at zero.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        dtype: Any = np.float64,
        rng: np.random.Generator | None = None,
    ) -> None:
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                f"in_features and out_features must be positive, got ({in_features}, {out_features})."
            )

        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias

        generator = rng if rng is not None else np.random.default_rng()
        scale = np.sqrt(2.0 / in_features)
        w_data = generator.normal(0.0, scale, size=(in_features, out_features)).astype(dtype)
        self.weight = Tensor(w_data, requires_grad=True, dtype=dtype)

        if bias:
            b_data = np.zeros(out_features, dtype=dtype)
            self.bias: Tensor | None = Tensor(b_data, requires_grad=True, dtype=dtype)
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out

    def __repr__(self) -> str:
        return (
            f"Linear(in_features={self.in_features}, "
            f"out_features={self.out_features}, bias={self.use_bias})"
        )


class ReLU(Module):
    """Rectified Linear Unit activation layer: ``output = max(0, input)``."""

    def forward(self, x: Tensor) -> Tensor:
        return x.relu()

    def __repr__(self) -> str:
        return "ReLU()"


class Softmax(Module):
    """Numerically stable Softmax activation layer along ``axis``."""

    def __init__(self, axis: int = -1) -> None:
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        # Local import avoids any circular dependency between nn.py and losses.py.
        from .losses import softmax

        return softmax(x, axis=self.axis)

    def __repr__(self) -> str:
        return f"Softmax(axis={self.axis})"


class Conv2D(Module):
    """2D convolutional layer using fast vectorized ``im2col`` + matmul.

    Input shape:  ``(N, in_channels, H, W)``
    Weight shape: ``(out_channels, in_channels, K_h, K_w)`` (He/Kaiming normal init)
    Bias shape:   ``(out_channels,)`` (zeros)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Tuple[int, int],
        stride: int | Tuple[int, int] = 1,
        padding: int | Tuple[int, int] = 0,
        bias: bool = True,
        dtype: Any = np.float64,
        rng: np.random.Generator | None = None,
    ) -> None:
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError(
                f"Channels must be positive, got in={in_channels}, out={out_channels}."
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.use_bias = bias

        k_h, k_w = self.kernel_size
        generator = rng if rng is not None else np.random.default_rng()
        scale = np.sqrt(2.0 / (in_channels * k_h * k_w))
        w_data = generator.normal(
            0.0, scale, size=(out_channels, in_channels, k_h, k_w)
        ).astype(dtype)
        self.weight = Tensor(w_data, requires_grad=True, dtype=dtype)

        if bias:
            self.bias: Tensor | None = Tensor(
                np.zeros(out_channels, dtype=dtype), requires_grad=True, dtype=dtype
            )
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        return conv2d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
        )

    def __repr__(self) -> str:
        return (
            f"Conv2D({self.in_channels}, {self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding}, bias={self.use_bias})"
        )


class MaxPool2D(Module):
    """2D max pooling layer downsampling spatial dimensions ``(H, W)``."""

    def __init__(
        self,
        kernel_size: int | Tuple[int, int] = 2,
        stride: int | Tuple[int, int] | None = None,
        padding: int | Tuple[int, int] = 0,
    ) -> None:
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(kernel_size if stride is None else stride)
        self.padding = _pair(padding)

    def forward(self, x: Tensor) -> Tensor:
        return max_pool2d(
            x,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
        )

    def __repr__(self) -> str:
        return (
            f"MaxPool2D(kernel_size={self.kernel_size}, "
            f"stride={self.stride}, padding={self.padding})"
        )


class Flatten(Module):
    """Flatten dimensions from ``start_dim`` onward (keeps batch axis by default)."""

    def __init__(self, start_dim: int = 1) -> None:
        self.start_dim = start_dim

    def forward(self, x: Tensor) -> Tensor:
        return x.reshape(x.shape[: self.start_dim] + (-1,))

    def __repr__(self) -> str:
        return f"Flatten(start_dim={self.start_dim})"


class Sequential(Module):
    """Container that chains layers together in order."""

    def __init__(self, *layers: Module) -> None:
        self.layers: List[Module] = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        out = x
        for layer in self.layers:
            out = layer(out)
        return out

    def __repr__(self) -> str:
        inner = ",\n  ".join(repr(layer) for layer in self.layers)
        if not inner:
            return "Sequential()"
        return f"Sequential(\n  {inner}\n)"
