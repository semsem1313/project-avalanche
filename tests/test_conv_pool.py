"""Unit tests for conv2d (naive & im2col), max_pool2d, Flatten, and SimpleCNN."""

import time

import numpy as np
import pytest
import torch
import torch.nn as tnn

from avalanche import Tensor, conv, models, nn
from tests.gradcheck import assert_gradcheck


def test_im2col_conv2d_matches_naive_and_benchmark() -> None:
    """Verify im2col conv2d matches naive reference loops and measure real speedup."""
    rng = np.random.default_rng(101)
    x_val = rng.normal(size=(4, 3, 7, 6))
    w_val = rng.normal(size=(5, 3, 3, 2))
    b_val = rng.normal(size=(5,))

    for stride, padding in [((1, 1), (0, 0)), ((1, 1), (1, 1)), ((2, 1), (1, 0))]:
        ref = conv.conv2d_naive(x_val, w_val, b_val, stride=stride, padding=padding)
        fast = conv.conv2d(
            Tensor(x_val), Tensor(w_val), Tensor(b_val), stride=stride, padding=padding
        ).data
        assert np.allclose(ref, fast, atol=1e-12, rtol=1e-12)

    # Benchmark naive loops vs vectorized im2col on a realistic small batch
    bx = rng.normal(size=(8, 4, 16, 16)).astype(np.float32)
    bw = rng.normal(size=(16, 4, 3, 3)).astype(np.float32)
    bb = rng.normal(size=(16,)).astype(np.float32)

    t0 = time.perf_counter()
    naive_out = conv.conv2d_naive(bx, bw, bb, stride=1, padding=1)
    t_naive = time.perf_counter() - t0

    tx, tw, tb = Tensor(bx), Tensor(bw), Tensor(bb)
    t1 = time.perf_counter()
    fast_out = conv.conv2d(tx, tw, tb, stride=1, padding=1).data
    t_fast = time.perf_counter() - t1

    assert np.allclose(naive_out, fast_out, atol=1e-4, rtol=1e-4)
    speedup = t_naive / max(t_fast, 1e-9)
    print(
        f"\n[im2col speedup] naive={t_naive * 1000:.2f}ms vs "
        f"im2col={t_fast * 1000:.2f}ms -> {speedup:.1f}x faster!"
    )
    assert speedup > 5.0


@pytest.mark.parametrize(
    "kernel_size,stride,padding,use_bias",
    [
        (3, 1, 1, True),
        (3, 2, 1, True),
        (2, 1, 0, False),
        ((2, 3), 1, 0, True),
    ],
)
def test_conv2d_forward_backward_against_pytorch_and_gradcheck(
    kernel_size: int | tuple[int, int],
    stride: int,
    padding: int,
    use_bias: bool,
) -> None:
    """Verify Conv2D forward and gradients match torch.nn.Conv2d and gradcheck."""
    rng = np.random.default_rng(102)
    x_val = rng.normal(size=(3, 2, 6, 7))
    layer = nn.Conv2D(
        2, 4, kernel_size=kernel_size, stride=stride, padding=padding, bias=use_bias, rng=rng
    )

    x = Tensor(x_val, requires_grad=True)
    y = layer(x)
    upstream = rng.normal(size=y.shape)
    y.backward(upstream)

    t_layer = tnn.Conv2d(
        2,
        4,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        bias=use_bias,
        dtype=torch.float64,
    )
    with torch.no_grad():
        t_layer.weight.copy_(torch.tensor(layer.weight.data, dtype=torch.float64))
        if use_bias:
            t_layer.bias.copy_(torch.tensor(layer.bias.data, dtype=torch.float64))

    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    ty = t_layer(tx)
    ty.backward(torch.tensor(upstream, dtype=torch.float64))

    dx = float(np.max(np.abs(x.grad - tx.grad.numpy())))
    dw = float(np.max(np.abs(layer.weight.grad - t_layer.weight.grad.numpy())))
    print(
        f"\n[Conv2D k={kernel_size} s={stride} p={padding} bias={use_bias}] "
        f"out={y.shape} diffs=(x:{dx:.2e}, W:{dw:.2e})"
    )

    assert np.allclose(y.data, ty.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(layer.weight.grad, t_layer.weight.grad.numpy(), atol=1e-7, rtol=1e-6)
    if use_bias:
        assert np.allclose(layer.bias.grad, t_layer.bias.grad.numpy(), atol=1e-7, rtol=1e-6)
        assert_gradcheck(
            lambda fx, fw, fb: (conv.conv2d(fx, fw, fb, stride, padding) * upstream).sum(),
            [x_val, layer.weight.data, layer.bias.data],
        )
    else:
        assert_gradcheck(
            lambda fx, fw: (conv.conv2d(fx, fw, None, stride, padding) * upstream).sum(),
            [x_val, layer.weight.data],
        )


@pytest.mark.parametrize(
    "in_shape,kernel_size,stride,padding,label",
    [
        ((2, 3, 4, 4), 2, 2, 0, "fast 2x2 s=2"),
        ((2, 2, 5, 5), 3, 2, 0, "overlapping 3x3 s=2"),
        ((2, 2, 5, 5), 2, 2, 0, "odd spatial 5x5"),
        ((2, 2, 4, 4), 3, 1, 1, "padded negative values (-inf pad)"),
    ],
)
def test_maxpool2d_fast_general_and_gradcheck(
    in_shape: tuple[int, ...],
    kernel_size: int,
    stride: int,
    padding: int,
    label: str,
) -> None:
    """Verify MaxPool2D fast path, general path, -inf padding, and gradcheck."""
    rng = np.random.default_rng(103)
    # Build strictly well-spaced distinct values so finite differences never hit ties.
    total = int(np.prod(in_shape))
    x_val = (rng.permutation(total).astype(np.float64) - total * 0.8).reshape(in_shape) * 0.1

    pool = nn.MaxPool2D(kernel_size=kernel_size, stride=stride, padding=padding)
    x = Tensor(x_val, requires_grad=True)
    y = pool(x)
    upstream = rng.normal(size=y.shape)
    y.backward(upstream)

    t_pool = tnn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding)
    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    ty = t_pool(tx)
    ty.backward(torch.tensor(upstream, dtype=torch.float64))

    dx = float(np.max(np.abs(x.grad - tx.grad.numpy())))
    print(f"\n[MaxPool2D {label}] {in_shape} -> {y.shape} grad_diff={dx:.2e}")

    assert np.allclose(y.data, ty.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)

    assert_gradcheck(
        lambda fx: (conv.max_pool2d(fx, kernel_size, stride, padding) * upstream).sum(),
        [x_val],
    )


def test_maxpool2d_tie_breaking_matches_pytorch() -> None:
    """Verify duplicate max values route gradients to the first winning index."""
    x_val = np.array([[[[5.0, 5.0], [1.0, 2.0]]]])
    up = np.array([[[[3.0]]]])

    x = Tensor(x_val, requires_grad=True)
    y = nn.MaxPool2D(2, 2)(x)
    y.backward(up)

    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    ty = tnn.MaxPool2d(2, 2)(tx)
    ty.backward(torch.tensor(up, dtype=torch.float64))

    assert np.array_equal(x.grad, tx.grad.numpy())


def test_flatten_and_simple_cnn_against_pytorch_and_float32() -> None:
    """Verify Flatten & SimpleCNN match an identical PyTorch CNN and keep float32."""
    rng = np.random.default_rng(104)
    # Use small 12x12 images (divisible by 4) for fast exact float64 verification.
    x_val = rng.normal(size=(3, 1, 12, 12))
    a_cnn = models.SimpleCNN(
        in_channels=1,
        conv_channels=(4, 8),
        hidden_dim=16,
        num_classes=5,
        image_size=12,
        dtype=np.float64,
        rng=rng,
    )

    x = Tensor(x_val, requires_grad=True)
    loss = a_cnn(x).mean()
    loss.backward()

    # Build matching PyTorch CNN
    c1, _, _, c2, _, _, _, l1, _, l2 = a_cnn.net.layers
    tc1 = tnn.Conv2d(1, 4, kernel_size=3, stride=1, padding=1, dtype=torch.float64)
    tc2 = tnn.Conv2d(4, 8, kernel_size=3, stride=1, padding=1, dtype=torch.float64)
    tl1 = tnn.Linear(8 * 3 * 3, 16, dtype=torch.float64)
    tl2 = tnn.Linear(16, 5, dtype=torch.float64)
    with torch.no_grad():
        tc1.weight.copy_(torch.tensor(c1.weight.data, dtype=torch.float64))
        tc1.bias.copy_(torch.tensor(c1.bias.data, dtype=torch.float64))
        tc2.weight.copy_(torch.tensor(c2.weight.data, dtype=torch.float64))
        tc2.bias.copy_(torch.tensor(c2.bias.data, dtype=torch.float64))
        tl1.weight.copy_(torch.tensor(l1.weight.data.T, dtype=torch.float64))
        tl1.bias.copy_(torch.tensor(l1.bias.data, dtype=torch.float64))
        tl2.weight.copy_(torch.tensor(l2.weight.data.T, dtype=torch.float64))
        tl2.bias.copy_(torch.tensor(l2.bias.data, dtype=torch.float64))

    t_cnn = tnn.Sequential(
        tc1, tnn.ReLU(), tnn.MaxPool2d(2, 2),
        tc2, tnn.ReLU(), tnn.MaxPool2d(2, 2),
        tnn.Flatten(),
        tl1, tnn.ReLU(), tl2,
    )
    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    t_loss = t_cnn(tx).mean()
    t_loss.backward()

    print(
        f"\n[SimpleCNN vs PyTorch] loss={loss.item():.6f} vs {t_loss.item():.6f} | "
        f"c1_W_diff={np.max(np.abs(c1.weight.grad - tc1.weight.grad.numpy())):.2e}, "
        f"l2_W_diff={np.max(np.abs(l2.weight.grad - tl2.weight.grad.numpy().T)):.2e}"
    )

    assert np.allclose(loss.data, t_loss.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(c1.weight.grad, tc1.weight.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(c2.weight.grad, tc2.weight.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(l1.weight.grad, tl1.weight.grad.numpy().T, atol=1e-7, rtol=1e-6)
    assert np.allclose(l2.weight.grad, tl2.weight.grad.numpy().T, atol=1e-7, rtol=1e-6)

    # float32 preservation check
    f32_cnn = models.SimpleCNN(image_size=28, dtype=np.float32, rng=np.random.default_rng(105))
    f32_x = Tensor(rng.normal(size=(2, 1, 28, 28)).astype(np.float32))
    f32_loss = f32_cnn(f32_x).mean()
    f32_loss.backward()
    assert f32_loss.dtype == np.float32
    for p in f32_cnn.parameters():
        assert p.dtype == np.float32
        assert p.grad is not None and p.grad.dtype == np.float32
