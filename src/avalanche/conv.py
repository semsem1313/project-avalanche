"""2D Convolution (naive reference + vectorized im2col/col2im) and MaxPool2D.

Built strictly with NumPy and Avalanche Tensors — no external ML frameworks.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .tensor import Tensor, _accumulate_grad


def _pair(val: int | Tuple[int, int]) -> Tuple[int, int]:
    """Normalize an int or 2-tuple hyperparameter into ``(height, width)``."""
    if isinstance(val, int):
        return (val, val)
    if isinstance(val, tuple) and len(val) == 2:
        return (int(val[0]), int(val[1]))
    raise ValueError(f"Expected int or 2-tuple of ints, got {val!r}.")


def conv2d_naive(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    stride: int | Tuple[int, int] = 1,
    padding: int | Tuple[int, int] = 0,
) -> np.ndarray:
    """Reference nested-loop 2D forward convolution (NCHW input, OIHW weights).

    Kept intentionally simple for learning and verifying our fast ``im2col``
    implementation against an obvious textbook definition.
    """
    if x.ndim != 4 or weight.ndim != 4:
        raise ValueError(
            f"conv2d_naive expects 4D x (N,C,H,W) and weight (O,I,Kh,Kw), "
            f"got {x.shape} and {weight.shape}."
        )
    s_h, s_w = _pair(stride)
    p_h, p_w = _pair(padding)
    n_batch, c_in, h_in, w_in = x.shape
    c_out, w_cin, k_h, k_w = weight.shape
    if c_in != w_cin:
        raise ValueError(f"Input channels {c_in} != weight in_channels {w_cin}.")

    if p_h > 0 or p_w > 0:
        x_pad = np.pad(x, ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)), mode="constant")
    else:
        x_pad = x

    h_out = (h_in + 2 * p_h - k_h) // s_h + 1
    w_out = (w_in + 2 * p_w - k_w) // s_w + 1
    out = np.zeros((n_batch, c_out, h_out, w_out), dtype=x.dtype)

    for n in range(n_batch):
        for co in range(c_out):
            b_val = bias[co] if bias is not None else 0.0
            for i in range(h_out):
                h_start = i * s_h
                for j in range(w_out):
                    w_start = j * s_w
                    patch = x_pad[n, :, h_start : h_start + k_h, w_start : w_start + k_w]
                    out[n, co, i, j] = np.sum(patch * weight[co]) + b_val

    return out


def im2col(
    x: np.ndarray,
    kernel_h: int,
    kernel_w: int,
    stride: int | Tuple[int, int] = 1,
    padding: int | Tuple[int, int] = 0,
    pad_value: float = 0.0,
) -> Tuple[np.ndarray, int, int]:
    """Rearrange sliding 2D patches into rows of a 2D matrix for fast BLAS matmul.

    Args:
        x: Input array of shape ``(N, C, H, W)``.
        kernel_h: Patch height.
        kernel_w: Patch width.
        stride: Step size ``int`` or ``(s_h, s_w)``.
        padding: Zero-border (or ``pad_value``) padding ``int`` or ``(p_h, p_w)``.
        pad_value: Constant fill value for padding (``-np.inf`` for max pooling).

    Returns:
        Tuple ``(cols, h_out, w_out)`` where ``cols`` has shape
        ``(N * h_out * w_out, C * kernel_h * kernel_w)``.
    """
    s_h, s_w = _pair(stride)
    p_h, p_w = _pair(padding)
    n_batch, c_in, h_in, w_in = x.shape

    h_pad = h_in + 2 * p_h
    w_pad = w_in + 2 * p_w
    h_out = (h_pad - kernel_h) // s_h + 1
    w_out = (w_pad - kernel_w) // s_w + 1
    if h_out <= 0 or w_out <= 0:
        raise ValueError(
            f"Kernel ({kernel_h}, {kernel_w}) too large for padded input ({h_pad}, {w_pad})."
        )

    if p_h > 0 or p_w > 0:
        x_pad = np.pad(
            x,
            ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)),
            mode="constant",
            constant_values=pad_value,
        )
    else:
        x_pad = x

    # Vectorized extraction: loop ONLY over kernel elements (e.g. 9 slices for 3x3),
    # never over batch, channels, or spatial output positions.
    col = np.empty((n_batch, c_in, kernel_h, kernel_w, h_out, w_out), dtype=x.dtype)
    for kh in range(kernel_h):
        h_max = kh + s_h * h_out
        for kw in range(kernel_w):
            w_max = kw + s_w * w_out
            col[:, :, kh, kw, :, :] = x_pad[:, :, kh:h_max:s_h, kw:w_max:s_w]

    cols = col.transpose(0, 4, 5, 1, 2, 3).reshape(
        n_batch * h_out * w_out, c_in * kernel_h * kernel_w
    )
    return cols, h_out, w_out


def col2im(
    cols: np.ndarray,
    x_shape: Tuple[int, int, int, int],
    kernel_h: int,
    kernel_w: int,
    stride: int | Tuple[int, int] = 1,
    padding: int | Tuple[int, int] = 0,
) -> np.ndarray:
    """Inverse of ``im2col``: accumulate patch gradients back into image shape.

    Overlapping sliding patches share pixels, so their gradients add (``+=``)
    back into the corresponding padded image locations.
    """
    s_h, s_w = _pair(stride)
    p_h, p_w = _pair(padding)
    n_batch, c_in, h_in, w_in = x_shape
    h_pad = h_in + 2 * p_h
    w_pad = w_in + 2 * p_w
    h_out = (h_pad - kernel_h) // s_h + 1
    w_out = (w_pad - kernel_w) // s_w + 1

    dcol = cols.reshape(n_batch, h_out, w_out, c_in, kernel_h, kernel_w).transpose(
        0, 3, 4, 5, 1, 2
    )
    dx_pad = np.zeros((n_batch, c_in, h_pad, w_pad), dtype=cols.dtype)
    for kh in range(kernel_h):
        h_max = kh + s_h * h_out
        for kw in range(kernel_w):
            w_max = kw + s_w * w_out
            dx_pad[:, :, kh:h_max:s_h, kw:w_max:s_w] += dcol[:, :, kh, kw, :, :]

    if p_h > 0 or p_w > 0:
        return dx_pad[:, :, p_h : p_h + h_in, p_w : p_w + w_in]
    return dx_pad


def conv2d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int | Tuple[int, int] = 1,
    padding: int | Tuple[int, int] = 0,
) -> Tensor:
    """Vectorized 2D convolution using ``im2col`` + matrix multiplication with autograd.

    Args:
        x: Input ``Tensor`` of shape ``(N, C_in, H, W)``.
        weight: Filter ``Tensor`` of shape ``(C_out, C_in, K_h, K_w)``.
        bias: Optional bias ``Tensor`` of shape ``(C_out,)``.
        stride: Convolution stride (``int`` or ``(s_h, s_w)``).
        padding: Zero-padding size (``int`` or ``(p_h, p_w)``).
    """
    if x.ndim != 4 or weight.ndim != 4:
        raise ValueError(
            f"conv2d expects 4D x (N,C,H,W) and weight (O,I,Kh,Kw), "
            f"got {x.shape} and {weight.shape}."
        )
    n_batch, c_in, _, _ = x.shape
    c_out, w_cin, k_h, k_w = weight.shape
    if c_in != w_cin:
        raise ValueError(f"Input channels {c_in} != weight in_channels {w_cin}.")
    if bias is not None and bias.shape != (c_out,):
        raise ValueError(f"Expected bias shape ({c_out},), got {bias.shape}.")

    cols, h_out, w_out = im2col(x.data, k_h, k_w, stride=stride, padding=padding)
    w_col = weight.data.reshape(c_out, -1).T  # (C_in * K_h * K_w, C_out)
    out_2d = cols @ w_col  # (N * H_out * W_out, C_out)
    if bias is not None:
        out_2d = out_2d + bias.data

    out_data = out_2d.reshape(n_batch, h_out, w_out, c_out).transpose(0, 3, 1, 2)

    requires_grad = (
        x.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    )
    children_list = [x, weight]
    if bias is not None:
        children_list.append(bias)
    children = tuple(children_list) if requires_grad else ()
    op = "conv2d" if requires_grad else ""

    out = Tensor(
        out_data.astype(x.dtype, copy=False),
        requires_grad=requires_grad,
        dtype=x.dtype,
        _children=children,
        _op=op,
    )

    if requires_grad:

        def _backward() -> None:
            if out.grad is None:
                return
            dout_2d = out.grad.transpose(0, 2, 3, 1).reshape(
                n_batch * h_out * w_out, c_out
            )
            if bias is not None and bias.requires_grad:
                _accumulate_grad(bias, dout_2d.sum(axis=0))
            if weight.requires_grad:
                dw_col = cols.T @ dout_2d  # (C_in * K_h * K_w, C_out)
                _accumulate_grad(weight, dw_col.T.reshape(weight.shape))
            if x.requires_grad:
                dcols = dout_2d @ w_col.T  # (N * H_out * W_out, C_in * K_h * K_w)
                dx = col2im(dcols, x.shape, k_h, k_w, stride=stride, padding=padding)
                _accumulate_grad(x, dx)

        out._backward = _backward

    return out


def max_pool2d(
    x: Tensor,
    kernel_size: int | Tuple[int, int] = 2,
    stride: int | Tuple[int, int] | None = None,
    padding: int | Tuple[int, int] = 0,
) -> Tensor:
    """2D max pooling with exact gradient routing to each window's winning maximum.

    Uses a zero-loop reshape fast path for the standard non-overlapping case
    (``stride == kernel_size``, ``padding == 0``, divisible height & width), and
    falls back to ``im2col``/``col2im`` (padded with ``-inf``) for general configs.
    """
    if x.ndim != 4:
        raise ValueError(f"max_pool2d expects 4D input (N,C,H,W), got {x.shape}.")

    k_h, k_w = _pair(kernel_size)
    s_h, s_w = _pair(kernel_size if stride is None else stride)
    p_h, p_w = _pair(padding)
    n_batch, c_in, h_in, w_in = x.shape

    requires_grad = x.requires_grad
    children = (x,) if requires_grad else ()
    op = "max_pool2d" if requires_grad else ""

    # Ultra-fast zero-copy strided path for the most common 2x2, stride=2 pool.
    if (
        k_h == 2
        and k_w == 2
        and s_h == 2
        and s_w == 2
        and p_h == 0
        and p_w == 0
        and h_in % 2 == 0
        and w_in % 2 == 0
    ):
        x00 = x.data[:, :, 0::2, 0::2]
        x01 = x.data[:, :, 0::2, 1::2]
        x10 = x.data[:, :, 1::2, 0::2]
        x11 = x.data[:, :, 1::2, 1::2]
        out_data = np.maximum(np.maximum(x00, x01), np.maximum(x10, x11))

        out = Tensor(
            out_data,
            requires_grad=requires_grad,
            dtype=x.dtype,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward_2x2() -> None:
                if out.grad is None:
                    return
                # Exact row-major tie-breaking: first matching corner wins.
                m00 = x00 == out_data
                m01 = (~m00) & (x01 == out_data)
                m10 = (~m00) & (~m01) & (x10 == out_data)
                m11 = (~m00) & (~m01) & (~m10)
                zero = np.array(0, dtype=x.dtype)
                dx = np.empty_like(x.data)
                dx[:, :, 0::2, 0::2] = np.where(m00, out.grad, zero)
                dx[:, :, 0::2, 1::2] = np.where(m01, out.grad, zero)
                dx[:, :, 1::2, 0::2] = np.where(m10, out.grad, zero)
                dx[:, :, 1::2, 1::2] = np.where(m11, out.grad, zero)
                _accumulate_grad(x, dx)

            out._backward = _backward_2x2

        return out

    fast_path = (
        s_h == k_h
        and s_w == k_w
        and p_h == 0
        and p_w == 0
        and h_in % k_h == 0
        and w_in % k_w == 0
    )

    if fast_path:
        h_out = h_in // k_h
        w_out = w_in // k_w
        patches = x.data.reshape(n_batch, c_in, h_out, k_h, w_out, k_w).transpose(
            0, 1, 2, 4, 3, 5
        ).reshape(n_batch, c_in, h_out, w_out, k_h * k_w)
        # np.argmax picks the first occurrence on ties, matching PyTorch MaxPool2d.
        argmax = np.argmax(patches, axis=-1)
        out_data = np.take_along_axis(patches, argmax[..., None], axis=-1)[..., 0]

        out = Tensor(
            out_data,
            requires_grad=requires_grad,
            dtype=x.dtype,
            _children=children,
            _op=op,
        )

        if requires_grad:

            def _backward_fast() -> None:
                if out.grad is None:
                    return
                dpatches = np.zeros_like(patches)
                np.put_along_axis(dpatches, argmax[..., None], out.grad[..., None], axis=-1)
                dx = (
                    dpatches.reshape(n_batch, c_in, h_out, w_out, k_h, k_w)
                    .transpose(0, 1, 2, 4, 3, 5)
                    .reshape(x.shape)
                )
                _accumulate_grad(x, dx)

            out._backward = _backward_fast

        return out

    # General path: overlapping windows, odd spatial dimensions, or non-zero padding.
    # Pad with -inf so padded cells never beat negative feature-map activations.
    x_reshaped = x.data.reshape(n_batch * c_in, 1, h_in, w_in)
    cols, h_out, w_out = im2col(
        x_reshaped, k_h, k_w, stride=(s_h, s_w), padding=(p_h, p_w), pad_value=-np.inf
    )
    argmax = np.argmax(cols, axis=1)
    out_data = cols[np.arange(len(argmax)), argmax].reshape(n_batch, c_in, h_out, w_out)

    out = Tensor(
        out_data,
        requires_grad=requires_grad,
        dtype=x.dtype,
        _children=children,
        _op=op,
    )

    if requires_grad:

        def _backward_general() -> None:
            if out.grad is None:
                return
            dcols = np.zeros_like(cols)
            dcols[np.arange(len(argmax)), argmax] = out.grad.reshape(-1)
            dx = col2im(
                dcols,
                x_reshaped.shape,
                k_h,
                k_w,
                stride=(s_h, s_w),
                padding=(p_h, p_w),
            ).reshape(x.shape)
            _accumulate_grad(x, dx)

        out._backward = _backward_general

    return out
