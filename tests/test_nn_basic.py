"""Unit tests for Module, Linear, ReLU, and Sequential (Checkpoint 2 — Task 2.1)."""

import numpy as np
import pytest
import torch
import torch.nn as tnn

from avalanche import Tensor, nn
from tests.gradcheck import assert_gradcheck


def test_relu_values_zero_kink_and_pytorch() -> None:
    """Verify ReLU forward/backward including x == 0.0 kink matches PyTorch."""
    x_val = np.array([-3.0, -0.1, 0.0, 0.5, 4.0])
    up = np.array([2.0, -1.0, 5.0, 0.5, -3.0])

    x = Tensor(x_val, requires_grad=True)
    y = nn.ReLU()(x)
    y.backward(up)

    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    ty = tnn.ReLU()(tx)
    ty.backward(torch.tensor(up, dtype=torch.float64))

    print(
        f"\n[ReLU kink] Avalanche out={y.data}, grad={x.grad} | "
        f"PyTorch out={ty.detach().numpy()}, grad={tx.grad.numpy()}"
    )

    assert np.allclose(y.data, ty.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)

    # 2D matrix + requires_grad=False behavior
    m_val = np.array([[-1.0, 2.0, 0.0], [3.5, -0.5, 1.2]])
    m_up = np.ones_like(m_val)
    m = Tensor(m_val, requires_grad=True)
    my = m.relu()
    my.backward(m_up)

    tm = torch.tensor(m_val, dtype=torch.float64, requires_grad=True)
    tmy = torch.relu(tm)
    tmy.backward(torch.tensor(m_up, dtype=torch.float64))
    assert np.allclose(my.data, tmy.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(m.grad, tm.grad.numpy(), atol=1e-7, rtol=1e-6)

    const = Tensor(m_val, requires_grad=False)
    const_out = const.relu()
    assert not const_out.requires_grad
    assert const_out._prev == ()


def test_relu_gradcheck() -> None:
    """Finite-difference check for ReLU on inputs strictly away from 0.0."""
    x = np.array([[-1.5, -0.4, 0.3], [2.1, -0.8, 1.2]])
    weights = np.array([[1.2, -0.7, 0.5], [-1.1, 2.0, 0.8]])

    def fn(tx: Tensor) -> Tensor:
        return (tx.relu() * weights).sum()

    diffs = assert_gradcheck(fn, [x])
    print(f"\n[ReLU gradcheck] max_diff={diffs[0]:.2e}")


@pytest.mark.parametrize("x_shape", [(5, 4), (2, 5, 4)])
def test_linear_forward_backward_2d_and_3d(x_shape: tuple[int, ...]) -> None:
    """Verify Linear layer forward and backward match torch.nn.Linear and gradcheck."""
    rng = np.random.default_rng(11)
    x_val = rng.normal(size=x_shape)
    out_features = 3
    layer = nn.Linear(4, out_features, bias=True, rng=rng)
    y = layer(Tensor(x_val, requires_grad=True))
    upstream = rng.normal(size=y.shape)

    # Run clean forward/backward storing input leaf
    x = Tensor(x_val, requires_grad=True)
    layer.zero_grad()
    y = layer(x)
    y.backward(upstream)

    # PyTorch stores weight as (out_features, in_features), so transpose when copying.
    t_layer = tnn.Linear(4, out_features, bias=True, dtype=torch.float64)
    with torch.no_grad():
        t_layer.weight.copy_(torch.tensor(layer.weight.data.T, dtype=torch.float64))
        t_layer.bias.copy_(torch.tensor(layer.bias.data, dtype=torch.float64))

    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    ty = t_layer(tx)
    ty.backward(torch.tensor(upstream, dtype=torch.float64))

    dx = float(np.max(np.abs(x.grad - tx.grad.numpy())))
    dw = float(np.max(np.abs(layer.weight.grad - t_layer.weight.grad.numpy().T)))
    db = float(np.max(np.abs(layer.bias.grad - t_layer.bias.grad.numpy())))
    print(
        f"\n[Linear {x_shape}] out_shape={y.shape} "
        f"diffs=(x:{dx:.2e}, W:{dw:.2e}, b:{db:.2e})"
    )

    assert np.allclose(y.data, ty.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(layer.weight.grad, t_layer.weight.grad.numpy().T, atol=1e-7, rtol=1e-6)
    assert np.allclose(layer.bias.grad, t_layer.bias.grad.numpy(), atol=1e-7, rtol=1e-6)

    # Independent finite-difference check w.r.t. input, weight, and bias
    def fn(fx: Tensor, fw: Tensor, fb: Tensor) -> Tensor:
        return ((fx @ fw + fb) * upstream).sum()

    assert_gradcheck(fn, [x_val, layer.weight.data, layer.bias.data])


def test_linear_without_bias() -> None:
    """Verify Linear(bias=False) has no bias parameter and matches PyTorch."""
    rng = np.random.default_rng(12)
    layer = nn.Linear(4, 2, bias=False, rng=rng)
    assert layer.bias is None
    assert len(layer.parameters()) == 1

    x_val = rng.normal(size=(3, 4))
    upstream = rng.normal(size=(3, 2))
    x = Tensor(x_val, requires_grad=True)
    y = layer(x)
    y.backward(upstream)

    t_layer = tnn.Linear(4, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        t_layer.weight.copy_(torch.tensor(layer.weight.data.T, dtype=torch.float64))
    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    ty = t_layer(tx)
    ty.backward(torch.tensor(upstream, dtype=torch.float64))

    assert np.allclose(y.data, ty.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(layer.weight.grad, t_layer.weight.grad.numpy().T, atol=1e-7, rtol=1e-6)


def test_linear_initialization_reproducibility_and_float32() -> None:
    """Verify seeded reproducibility, He normal scaling, and float32 preservation."""
    l1 = nn.Linear(256, 128, rng=np.random.default_rng(42))
    l2 = nn.Linear(256, 128, rng=np.random.default_rng(42))
    assert np.array_equal(l1.weight.data, l2.weight.data)

    expected_std = np.sqrt(2.0 / 256)
    actual_std = float(np.std(l1.weight.data))
    print(f"\n[He init] expected_std={expected_std:.4f}, actual_std={actual_std:.4f}")
    assert abs(actual_std - expected_std) < 0.01
    assert np.all(l1.bias.data == 0.0)

    # float32 dtype preservation through Linear -> ReLU
    f32_model = nn.Sequential(
        nn.Linear(4, 6, dtype=np.float32, rng=np.random.default_rng(99)),
        nn.ReLU(),
    )
    x32 = Tensor(np.random.default_rng(99).normal(size=(3, 4)).astype(np.float32), requires_grad=True)
    loss32 = f32_model(x32).mean()
    loss32.backward()

    assert loss32.dtype == np.float32
    assert x32.grad is not None and x32.grad.dtype == np.float32
    for p in f32_model.parameters():
        assert p.dtype == np.float32
        assert p.grad is not None and p.grad.dtype == np.float32


def test_sequential_mlp_parameters_zero_grad_and_pytorch() -> None:
    """Verify Sequential MLP matches PyTorch, gradcheck, and resets grads cleanly."""
    rng = np.random.default_rng(21)
    model = nn.Sequential(
        nn.Linear(4, 6, rng=rng),
        nn.ReLU(),
        nn.Linear(6, 3, rng=rng),
    )
    params = model.parameters()
    assert len(params) == 4

    l1, _, l2 = model.layers
    x_val = rng.normal(size=(5, 4))
    # Ensure pre-ReLU hidden units stay safely away from the 0.0 kink for gradcheck.
    pre_relu = x_val @ l1.weight.data + l1.bias.data
    assert float(np.min(np.abs(pre_relu))) > 1e-2

    x = Tensor(x_val, requires_grad=True)
    loss = model(x).mean()
    loss.backward()

    # Build matching PyTorch Sequential
    t_l1 = tnn.Linear(4, 6, dtype=torch.float64)
    t_l2 = tnn.Linear(6, 3, dtype=torch.float64)
    with torch.no_grad():
        t_l1.weight.copy_(torch.tensor(l1.weight.data.T, dtype=torch.float64))
        t_l1.bias.copy_(torch.tensor(l1.bias.data, dtype=torch.float64))
        t_l2.weight.copy_(torch.tensor(l2.weight.data.T, dtype=torch.float64))
        t_l2.bias.copy_(torch.tensor(l2.bias.data, dtype=torch.float64))
    t_model = tnn.Sequential(t_l1, tnn.ReLU(), t_l2)

    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    t_loss = t_model(tx).mean()
    t_loss.backward()

    dw1 = float(np.max(np.abs(l1.weight.grad - t_l1.weight.grad.numpy().T)))
    db1 = float(np.max(np.abs(l1.bias.grad - t_l1.bias.grad.numpy())))
    dw2 = float(np.max(np.abs(l2.weight.grad - t_l2.weight.grad.numpy().T)))
    db2 = float(np.max(np.abs(l2.bias.grad - t_l2.bias.grad.numpy())))
    print(
        f"\n[Sequential MLP] loss={loss.item():.6f} vs {t_loss.item():.6f} | "
        f"diffs=(W1:{dw1:.2e}, b1:{db1:.2e}, W2:{dw2:.2e}, b2:{db2:.2e})"
    )

    assert np.allclose(loss.data, t_loss.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(l1.weight.grad, t_l1.weight.grad.numpy().T, atol=1e-7, rtol=1e-6)
    assert np.allclose(l1.bias.grad, t_l1.bias.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(l2.weight.grad, t_l2.weight.grad.numpy().T, atol=1e-7, rtol=1e-6)
    assert np.allclose(l2.bias.grad, t_l2.bias.grad.numpy(), atol=1e-7, rtol=1e-6)

    # Independent finite-difference check on the full MLP forward graph
    def mlp_fn(fx: Tensor, w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor) -> Tensor:
        return (((fx @ w1 + b1).relu()) @ w2 + b2).mean()

    assert_gradcheck(
        mlp_fn,
        [x_val, l1.weight.data, l1.bias.data, l2.weight.data, l2.bias.data],
    )

    # Verify model.zero_grad() resets every parameter's .grad to None
    model.zero_grad()
    for p in model.parameters():
        assert p.grad is None
