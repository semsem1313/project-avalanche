"""Core Tensor and reverse-mode automatic differentiation engine (NumPy-only)."""

from __future__ import annotations
from typing import Any, Callable, Tuple
import numpy as np


def unbroadcast(grad: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
    """Reduce a broadcasted gradient so its shape matches ``target_shape``.

    When NumPy broadcasts a smaller tensor to match a larger one during the
    forward pass (for example, adding a ``(3,)`` bias vector to a ``(2, 3)``
    matrix), each element of the smaller tensor contributes to multiple output
    elements. The backward pass must sum the upstream gradients over every dimension that was stretched or prepended.

    Args:
        grad: Upstream gradient array produced by the forward output's shape.
        target_shape: Original shape of the parent tensor receiving the gradient.

    Returns:
        A gradient array whose shape is guaranteed to equal ``target_shape``.
    """
    # Fast path: shapes already match, so no reduction is needed.
    if grad.shape == target_shape:
        return grad

    # Step 1: Sum away any extra leading dimensions added by NumPy broadcasting.
    # Example: grad shape (2, 3) -> target_shape (3,) has 1 leading axis (axis 0).
    ndim_added = grad.ndim - len(target_shape)
    if ndim_added > 0:
        grad = grad.sum(axis=tuple(range(ndim_added)))

    # Step 2: Sum along any axis where target_shape had size 1 and was stretched.
    # keepdims=True preserves those size-1 dimensions in the final shape.
    axes_to_sum = tuple(
        idx
        for idx, (t_dim, g_dim) in enumerate(zip(target_shape, grad.shape))
        if t_dim == 1 and g_dim != 1
    )
    if axes_to_sum:
        grad = grad.sum(axis=axes_to_sum, keepdims=True)

    return np.asarray(grad, dtype=grad.dtype)


def _accumulate_grad(tensor: "Tensor", grad: np.ndarray) -> None:
    """Reduce `grad` to `tensor.shape` and add it into `tensor.grad`.

    Always copies on initial assignment instead of aliasing `grad` directly,
    and uses accumulation (`+`) so tensors reused along multiple paths in a
    computational graph receive the sum of all branch gradients.
    """
    reduced = unbroadcast(grad, tensor.shape)
    if reduced.dtype != tensor.dtype:
        reduced = reduced.astype(tensor.dtype, copy=False)

    if tensor.grad is None:
        tensor.grad = reduced.copy()
    else:
        tensor.grad = tensor.grad + reduced


def _ensure_tensor(value: Any, dtype: np.dtype) -> "Tensor":
    """Convert Python scalars, lists, or NumPy arrays into a constant Tensor."""
    if isinstance(value, Tensor):
        return value
    return Tensor(value, requires_grad=False, dtype=dtype)


def _expand_reduced_grad(
    grad: np.ndarray,
    target_shape: Tuple[int, ...],
    axis: int | Tuple[int, ...] | None,
    keepdims: bool,
) -> np.ndarray:
    """Broadcast a gradient from a reduced output back to ``target_shape``."""
    if axis is None:
        expanded = grad
    else:
        axes = (axis,) if isinstance(axis, int) else tuple(axis)
        norm_axes = sorted(a % len(target_shape) for a in axes)
        if not keepdims and norm_axes:
            expanded = np.expand_dims(grad, axis=tuple(norm_axes))
        else:
            expanded = grad
    return np.broadcast_to(expanded, target_shape)


class Tensor:
    """Multi-dimensional array with reverse-mode automatic differentiation.

    Attributes:
        data: Underlying NumPy floating-point array holding tensor values.
        requires_grad: Whether operations involving this tensor build a graph
            and compute gradients during ``backward()``.
        grad: Accumulated gradient array matching ``self.shape``, or ``None``
            before backpropagation / after ``zero_grad()``.
    """

    # Tell NumPy not to intercept operations like `np.array(...) + Tensor(...)`
    # with its own ufuncs so Python calls Tensor.__radd__ / Tensor.__rmul__.
    __array_ufunc__ = None

    def __init__(
        self,
        data: Any,
        requires_grad: bool = False,
        dtype: Any = None,
        _children: Tuple["Tensor", ...] = (),
        _op: str = "",
    ) -> None:
        if isinstance(data, Tensor):
            raw = data.data
        else:
            raw = np.asarray(data)

        if dtype is None:
            # Preserve an existing floating-point dtype; promote ints/bools to float64.
            target_dtype = raw.dtype if np.issubdtype(raw.dtype, np.floating) else np.float64
        else:
            target_dtype = np.dtype(dtype)

        self.data: np.ndarray = np.array(raw, dtype=target_dtype, copy=True)
        self.requires_grad: bool = bool(requires_grad)
        self.grad: np.ndarray | None = None

        # Autograd graph metadata (hidden internal state).
        self._prev: Tuple[Tensor, ...] = tuple(_children)
        self._op: str = _op
        self._backward: Callable[[], None] = lambda: None

    @property
    def shape(self) -> Tuple[int, ...]:
        """Dimensions of the underlying NumPy array."""
        return self.data.shape

    @property
    def ndim(self) -> int:
        """Number of array dimensions (rank of the tensor)."""
        return self.data.ndim

    @property
    def size(self) -> int:
        """Total number of scalar elements in the tensor."""
        return self.data.size

    @property
    def dtype(self) -> np.dtype:
        """NumPy floating-point data type of the tensor."""
        return self.data.dtype

    def item(self) -> float:
        """Extract the Python float from a single-element tensor."""
        if self.size != 1:
            raise ValueError(
                f"item() can only be called on a 1-element tensor, got shape {self.shape}."
            )
        return float(self.data.reshape(()))

    def zero_grad(self) -> None:
        """Reset accumulated gradients to ``None`` before the next backward pass."""
        self.grad = None

    def __repr__(self) -> str:
        op_info = f", grad_fn=<{self._op}>" if self._op else ""
        return (
            f"Tensor({self.data!r}, requires_grad={self.requires_grad}{op_info})"
        )

    def __add__(self, other: Any) -> "Tensor":
        """Element-wise addition: ``out = self + other``."""
        other_tensor = _ensure_tensor(other, dtype=self.dtype)
        requires_grad = self.requires_grad or other_tensor.requires_grad
        children = (self, other_tensor) if requires_grad else ()
        op = "+" if requires_grad else ""

        out = Tensor(
            self.data + other_tensor.data,
            requires_grad=requires_grad,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward() -> None:
                if out.grad is None:
                    return
                # d(a + b)/da = 1 and d(a + b)/db = 1, so upstream grad passes unchanged
                # (subject to unbroadcasting if shapes differed).
                if self.requires_grad:
                    _accumulate_grad(self, out.grad)
                if other_tensor.requires_grad:
                    _accumulate_grad(other_tensor, out.grad)

            out._backward = _backward

        return out

    def __radd__(self, other: Any) -> "Tensor":
        """Reflected addition for ``scalar_or_array + Tensor``."""
        return self.__add__(other)

    def __mul__(self, other: Any) -> "Tensor":
        """Element-wise multiplication: ``out = self * other``."""
        other_tensor = _ensure_tensor(other, dtype=self.dtype)
        requires_grad = self.requires_grad or other_tensor.requires_grad
        children = (self, other_tensor) if requires_grad else ()
        op = "*" if requires_grad else ""

        out = Tensor(
            self.data * other_tensor.data,
            requires_grad=requires_grad,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward() -> None:
                if out.grad is None:
                    return
                # Product rule: d(a * b)/da = b and d(a * b)/db = a.
                if self.requires_grad:
                    _accumulate_grad(self, out.grad * other_tensor.data)
                if other_tensor.requires_grad:
                    _accumulate_grad(other_tensor, out.grad * self.data)

            out._backward = _backward

        return out

    def __rmul__(self, other: Any) -> "Tensor":
        """Reflected multiplication for ``scalar_or_array * Tensor``."""
        return self.__mul__(other)

    def __neg__(self) -> "Tensor":
        """Unary negation: ``out = -self``."""
        requires_grad = self.requires_grad
        children = (self,) if requires_grad else ()
        op = "neg" if requires_grad else ""

        out = Tensor(
            -self.data,
            requires_grad=requires_grad,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward() -> None:
                if out.grad is None:
                    return
                # d(-x)/dx = -1, so flip the sign of the upstream gradient.
                _accumulate_grad(self, -out.grad)

            out._backward = _backward

        return out

    def __sub__(self, other: Any) -> "Tensor":
        """Element-wise subtraction: ``out = self - other``."""
        other_tensor = _ensure_tensor(other, dtype=self.dtype)
        requires_grad = self.requires_grad or other_tensor.requires_grad
        children = (self, other_tensor) if requires_grad else ()
        op = "-" if requires_grad else ""

        out = Tensor(
            self.data - other_tensor.data,
            requires_grad=requires_grad,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward() -> None:
                if out.grad is None:
                    return
                # d(a - b)/da = +1 and d(a - b)/db = -1.
                if self.requires_grad:
                    _accumulate_grad(self, out.grad)
                if other_tensor.requires_grad:
                    _accumulate_grad(other_tensor, -out.grad)

            out._backward = _backward

        return out

    def __rsub__(self, other: Any) -> "Tensor":
        """Reflected subtraction for ``scalar_or_array - Tensor`` (non-commutative)."""
        return _ensure_tensor(other, dtype=self.dtype).__sub__(self)

    def __truediv__(self, other: Any) -> "Tensor":
        """Element-wise division: ``out = self / other``."""
        other_tensor = _ensure_tensor(other, dtype=self.dtype)
        requires_grad = self.requires_grad or other_tensor.requires_grad
        children = (self, other_tensor) if requires_grad else ()
        op = "/" if requires_grad else ""

        out = Tensor(
            self.data / other_tensor.data,
            requires_grad=requires_grad,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward() -> None:
                if out.grad is None:
                    return
                # Quotient rule:
                #   d(a / b)/da =  1 / b
                #   d(a / b)/db = -a / b^2
                if self.requires_grad:
                    _accumulate_grad(self, out.grad / other_tensor.data)
                if other_tensor.requires_grad:
                    _accumulate_grad(
                        other_tensor, -out.grad * self.data / (other_tensor.data ** 2)
                    )

            out._backward = _backward

        return out

    def __rtruediv__(self, other: Any) -> "Tensor":
        """Reflected division for ``scalar_or_array / Tensor`` (non-commutative)."""
        return _ensure_tensor(other, dtype=self.dtype).__truediv__(self)

    def __pow__(self, other: Any) -> "Tensor":
        """Element-wise power: ``out = self ** other``."""
        other_tensor = _ensure_tensor(other, dtype=self.dtype)
        requires_grad = self.requires_grad or other_tensor.requires_grad
        children = (self, other_tensor) if requires_grad else ()
        op = "**" if requires_grad else ""

        out = Tensor(
            self.data ** other_tensor.data,
            requires_grad=requires_grad,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward() -> None:
                if out.grad is None:
                    return
                # Power rule w.r.t. base: d(a^b)/da = b * a^(b - 1).
                # Safeguard exponent == 0 so 0 ** 0 produces grad 0 instead of 0 * inf = nan.
                if self.requires_grad:
                    exp_is_zero = other_tensor.data == 0
                    safe_exp_minus_one = np.where(
                        exp_is_zero, 1.0, other_tensor.data - 1.0
                    )
                    local_grad_self = np.where(
                        exp_is_zero,
                        0.0,
                        other_tensor.data * (self.data ** safe_exp_minus_one),
                    )
                    _accumulate_grad(self, out.grad * local_grad_self)

                # Exponential rule w.r.t. exponent: d(a^b)/db = a^b * ln(a).
                # Only evaluated when the exponent itself requires gradients.
                if other_tensor.requires_grad:
                    _accumulate_grad(
                        other_tensor, out.grad * out.data * np.log(self.data)
                    )

            out._backward = _backward

        return out

    def __rpow__(self, other: Any) -> "Tensor":
        """Reflected power for ``scalar_or_array ** Tensor`` (non-commutative)."""
        return _ensure_tensor(other, dtype=self.dtype).__pow__(self)

    def __matmul__(self, other: Any) -> "Tensor":
        """Matrix multiplication / dot product: ``out = self @ other``."""
        other_tensor = _ensure_tensor(other, dtype=self.dtype)
        requires_grad = self.requires_grad or other_tensor.requires_grad
        children = (self, other_tensor) if requires_grad else ()
        op = "@" if requires_grad else ""

        out = Tensor(
            self.data @ other_tensor.data,
            requires_grad=requires_grad,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward() -> None:
                if out.grad is None:
                    return
                a_1d = self.ndim == 1
                b_1d = other_tensor.ndim == 1

                if a_1d and b_1d:
                    # 1D dot product: d(a · b)/da = b, d(a · b)/db = a.
                    if self.requires_grad:
                        _accumulate_grad(self, out.grad * other_tensor.data)
                    if other_tensor.requires_grad:
                        _accumulate_grad(other_tensor, out.grad * self.data)
                else:
                    # Treat 1D operands temporarily as 2D row/column matrices so
                    # the same rule dL/dA = dL/dC @ B^T, dL/dB = A^T @ dL/dC applies.
                    a_mat = self.data[None, :] if a_1d else self.data
                    b_mat = other_tensor.data[:, None] if b_1d else other_tensor.data
                    g_mat = out.grad
                    if a_1d:
                        g_mat = g_mat[..., None, :]
                    if b_1d:
                        g_mat = g_mat[..., :, None]

                    if self.requires_grad:
                        grad_a = g_mat @ np.swapaxes(b_mat, -1, -2)
                        if a_1d:
                            grad_a = np.squeeze(grad_a, axis=-2)
                        _accumulate_grad(self, grad_a)
                    if other_tensor.requires_grad:
                        grad_b = np.swapaxes(a_mat, -1, -2) @ g_mat
                        if b_1d:
                            grad_b = np.squeeze(grad_b, axis=-1)
                        _accumulate_grad(other_tensor, grad_b)

            out._backward = _backward

        return out

    def __rmatmul__(self, other: Any) -> "Tensor":
        """Reflected matrix multiplication for ``ndarray @ Tensor`` (non-commutative)."""
        return _ensure_tensor(other, dtype=self.dtype).__matmul__(self)

    def sum(
        self, axis: int | Tuple[int, ...] | None = None, keepdims: bool = False
    ) -> "Tensor":
        """Sum elements over the given ``axis`` (or all elements if ``None``)."""
        requires_grad = self.requires_grad
        children = (self,) if requires_grad else ()
        op = "sum" if requires_grad else ""

        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            requires_grad=requires_grad,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward() -> None:
                if out.grad is None:
                    return
                # Each summed input contributes equally (local derivative = 1).
                _accumulate_grad(
                    self, _expand_reduced_grad(out.grad, self.shape, axis, keepdims)
                )

            out._backward = _backward

        return out

    def mean(
        self, axis: int | Tuple[int, ...] | None = None, keepdims: bool = False
    ) -> "Tensor":
        """Mean of elements over the given ``axis`` (or all elements if ``None``)."""
        requires_grad = self.requires_grad
        children = (self,) if requires_grad else ()
        op = "mean" if requires_grad else ""

        out = Tensor(
            self.data.mean(axis=axis, keepdims=keepdims),
            requires_grad=requires_grad,
            _children=children,
            _op=op,
        )

        if requires_grad:
            count = self.size // out.size if out.size > 0 else 1

            def _backward() -> None:
                if out.grad is None:
                    return
                # Each averaged element has local derivative 1 / count.
                _accumulate_grad(
                    self,
                    _expand_reduced_grad(out.grad, self.shape, axis, keepdims) / count,
                )

            out._backward = _backward

        return out

    def exp(self) -> "Tensor":
        """Element-wise natural exponential: ``out = e ** self``."""
        requires_grad = self.requires_grad
        children = (self,) if requires_grad else ()
        op = "exp" if requires_grad else ""

        out = Tensor(
            np.exp(self.data),
            requires_grad=requires_grad,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward() -> None:
                if out.grad is None:
                    return
                # d(e^x)/dx = e^x = out.data.
                _accumulate_grad(self, out.grad * out.data)

            out._backward = _backward

        return out

    def log(self) -> "Tensor":
        """Element-wise natural logarithm: ``out = ln(self)``."""
        requires_grad = self.requires_grad
        children = (self,) if requires_grad else ()
        op = "log" if requires_grad else ""

        out = Tensor(
            np.log(self.data),
            requires_grad=requires_grad,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward() -> None:
                if out.grad is None:
                    return
                # d(ln(x))/dx = 1 / x.
                _accumulate_grad(self, out.grad / self.data)

            out._backward = _backward

        return out

    def relu(self) -> "Tensor":
        """Element-wise Rectified Linear Unit: ``out = max(0, self)``."""
        requires_grad = self.requires_grad
        children = (self,) if requires_grad else ()
        op = "relu" if requires_grad else ""

        out = Tensor(
            np.maximum(self.data, 0).astype(self.dtype, copy=False),
            requires_grad=requires_grad,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward() -> None:
                if out.grad is None:
                    return
                # d(ReLU(x))/dx = 1 where x > 0, and 0 where x <= 0.
                mask = (self.data > 0).astype(self.dtype)
                _accumulate_grad(self, out.grad * mask)

            out._backward = _backward

        return out

    def reshape(self, *shape: Any) -> "Tensor":
        """Return a tensor with the same data rearranged into ``shape``."""
        new_shape = (
            shape[0]
            if len(shape) == 1 and isinstance(shape[0], (tuple, list))
            else shape
        )
        requires_grad = self.requires_grad
        children = (self,) if requires_grad else ()
        op = "reshape" if requires_grad else ""

        out = Tensor(
            self.data.reshape(new_shape),
            requires_grad=requires_grad,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward() -> None:
                if out.grad is None:
                    return
                # Reshaping moves elements without changing values, so reshape grad back.
                _accumulate_grad(self, out.grad.reshape(self.shape))

            out._backward = _backward

        return out

    def transpose(self, *axes: Any) -> "Tensor":
        """Permute tensor axes (reverses all axes if no ``axes`` are given)."""
        if not axes or (len(axes) == 1 and axes[0] is None):
            perm: Tuple[int, ...] | None = None
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            perm = tuple(axes[0])
        else:
            perm = tuple(axes)

        requires_grad = self.requires_grad
        children = (self,) if requires_grad else ()
        op = "transpose" if requires_grad else ""

        forward_data = self.data.transpose() if perm is None else self.data.transpose(perm)
        out = Tensor(
            forward_data,
            requires_grad=requires_grad,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward() -> None:
                if out.grad is None:
                    return
                if perm is None:
                    _accumulate_grad(self, out.grad.transpose())
                else:
                    # Apply the inverse permutation so every gradient returns to its original axis.
                    norm_perm = tuple(a % self.ndim for a in perm)
                    inv_perm = tuple(int(i) for i in np.argsort(norm_perm))
                    _accumulate_grad(self, out.grad.transpose(inv_perm))

            out._backward = _backward

        return out

    @property
    def T(self) -> "Tensor":
        """Transpose with all axes reversed."""
        return self.transpose()

    def backward(self, grad: np.ndarray | float | None = None) -> None:
        """Compute gradients of this tensor w.r.t. all graph leaves via backprop.

        Args:
            grad: Upstream gradient seed matching ``self.shape``. Required when
                this tensor has more than one element; defaults to ``1.0`` for
                scalar (1-element) tensors.
        """
        if not self.requires_grad:
            raise RuntimeError(
                "Cannot call backward() on a Tensor with requires_grad=False."
            )

        if grad is None:
            if self.size != 1:
                raise RuntimeError(
                    "grad can be implicitly created only for scalar (1-element) outputs; "
                    f"got shape {self.shape}."
                )
            grad_arr = np.ones_like(self.data)
        else:
            grad_arr = np.asarray(grad, dtype=self.dtype)
            if grad_arr.shape != self.shape:
                raise ValueError(
                    f"grad shape {grad_arr.shape} does not match tensor shape {self.shape}."
                )

        # Build topological order: every parent appears before its children.
        topo: list[Tensor] = []
        visited: set[int] = set()

        def build_topo(node: Tensor) -> None:
            node_id = id(node)
            if node_id not in visited:
                visited.add(node_id)
                for parent in node._prev:
                    build_topo(parent)
                topo.append(node)

        build_topo(self)

        # Seed this output tensor's gradient and propagate backward from output to leaves.
        _accumulate_grad(self, grad_arr)
        for node in reversed(topo):
            node._backward()
