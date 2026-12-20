"""Unit tests for Tensor arithmetic ops: neg, sub, div, pow, and broadcasting."""

import numpy as np
import pytest
import torch

from avalanche import Tensor


def test_negation_scalar_and_matrix() -> None:
    """Verify unary negation (-x) matches PyTorch on scalar and 2D matrix inputs."""
    s = Tensor(4.5, requires_grad=True)
    s_out = -s
    s_out.backward()

    ts = torch.tensor(4.5, dtype=torch.float64, requires_grad=True)
    ts_out = -ts
    ts_out.backward()

    assert np.allclose(s_out.data, ts_out.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(s.grad, ts.grad.numpy(), atol=1e-7, rtol=1e-6)

    x_val = np.array([[1.0, -2.5, 3.0], [0.0, 4.2, -1.7]])
    upstream = np.array([[2.0, -1.0, 0.5], [3.0, 0.25, -4.0]])

    x = Tensor(x_val, requires_grad=True)
    out = -x
    out.backward(upstream)

    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    tout = -tx
    tout.backward(torch.tensor(upstream, dtype=torch.float64))

    print(
        f"\n[Neg -x] scalar grad={s.grad} vs {ts.grad.item()} | "
        f"matrix max_diff={np.max(np.abs(x.grad - tx.grad.numpy())):.2e}"
    )

    assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize(
    "shape_a,shape_b",
    [
        ((2, 3), (2, 3)),
        ((2, 3), (3,)),
        ((2, 3), (2, 1)),
    ],
)
def test_subtraction_and_broadcasting(
    shape_a: tuple[int, ...], shape_b: tuple[int, ...]
) -> None:
    """Verify subtraction (a - b) and broadcasted gradients match PyTorch."""
    rng = np.random.default_rng(10)
    a_val = rng.normal(size=shape_a)
    b_val = rng.normal(size=shape_b)
    upstream = rng.normal(size=np.broadcast_shapes(shape_a, shape_b))

    a = Tensor(a_val, requires_grad=True)
    b = Tensor(b_val, requires_grad=True)
    out = a - b
    out.backward(upstream)

    ta = torch.tensor(a_val, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(b_val, dtype=torch.float64, requires_grad=True)
    tout = ta - tb
    tout.backward(torch.tensor(upstream, dtype=torch.float64))

    print(
        f"\n[Sub {shape_a} - {shape_b}] "
        f"max_diff_a={np.max(np.abs(a.grad - ta.grad.numpy())):.2e}, "
        f"max_diff_b={np.max(np.abs(b.grad - tb.grad.numpy())):.2e}"
    )

    assert a.grad is not None and a.grad.shape == shape_a
    assert b.grad is not None and b.grad.shape == shape_b
    assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(b.grad, tb.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_reflected_subtraction_non_commutative() -> None:
    """Verify scalar/ndarray - Tensor preserves operand order."""
    x_val = np.array([1.5, -2.0, 4.0])
    arr_const = np.array([10.0, 3.0, -1.0])
    upstream = np.array([1.0, 2.0, -0.5])

    x = Tensor(x_val, requires_grad=True)
    out = (5.0 - x) + (arr_const - x)
    out.backward(upstream)

    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    t_arr = torch.tensor(arr_const, dtype=torch.float64)
    tout = (5.0 - tx) + (t_arr - tx)
    tout.backward(torch.tensor(upstream, dtype=torch.float64))

    print(
        f"\n[Reflected Sub] Avalanche out={out.data}, x.grad={x.grad} | "
        f"PyTorch out={tout.detach().numpy()}, x.grad={tx.grad.numpy()}"
    )

    assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize(
    "shape_a,shape_b",
    [
        ((2, 3), (2, 3)),
        ((2, 3), (3,)),
        ((2, 3), (2, 1)),
    ],
)
def test_division_and_broadcasting(
    shape_a: tuple[int, ...], shape_b: tuple[int, ...]
) -> None:
    """Verify division (a / b) and broadcasted quotient-rule gradients match PyTorch."""
    rng = np.random.default_rng(20)
    a_val = rng.normal(size=shape_a)
    # Keep denominators safely away from 0 to avoid inf/nan.
    b_val = np.where(rng.normal(size=shape_b) >= 0, 1.0, -1.0) * (
        np.abs(rng.normal(size=shape_b)) + 0.5
    )
    upstream = rng.normal(size=np.broadcast_shapes(shape_a, shape_b))

    a = Tensor(a_val, requires_grad=True)
    b = Tensor(b_val, requires_grad=True)
    out = a / b
    out.backward(upstream)

    ta = torch.tensor(a_val, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(b_val, dtype=torch.float64, requires_grad=True)
    tout = ta / tb
    tout.backward(torch.tensor(upstream, dtype=torch.float64))

    print(
        f"\n[Div {shape_a} / {shape_b}] "
        f"max_diff_a={np.max(np.abs(a.grad - ta.grad.numpy())):.2e}, "
        f"max_diff_b={np.max(np.abs(b.grad - tb.grad.numpy())):.2e}"
    )

    assert a.grad is not None and a.grad.shape == shape_a
    assert b.grad is not None and b.grad.shape == shape_b
    assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(b.grad, tb.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_reflected_division_non_commutative() -> None:
    """Verify scalar/ndarray / Tensor preserves operand order."""
    x_val = np.array([2.0, -4.0, 5.0])
    arr_const = np.array([12.0, 8.0, -15.0])
    upstream = np.array([1.0, -0.5, 2.0])

    x = Tensor(x_val, requires_grad=True)
    out = (10.0 / x) + (arr_const / x)
    out.backward(upstream)

    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    t_arr = torch.tensor(arr_const, dtype=torch.float64)
    tout = (10.0 / tx) + (t_arr / tx)
    tout.backward(torch.tensor(upstream, dtype=torch.float64))

    print(
        f"\n[Reflected Div] Avalanche x.grad={x.grad} | PyTorch x.grad={tx.grad.numpy()}"
    )

    assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("exponent", [2, 3, -1, 0.5, 0])
def test_power_constant_exponents_including_zero(exponent: float) -> None:
    """Verify x ** exponent (including 0 ** 0 safeguard) matches PyTorch with no NaNs."""
    if exponent == 0.5:
        x_val = np.array([0.25, 1.0, 4.0, 9.0])
    elif exponent == 0:
        x_val = np.array([0.0, 1.5, -2.5, 3.0])
    else:
        x_val = np.array([0.5, -2.0, 3.0, 4.0])
    upstream = np.array([1.0, -2.0, 0.5, 1.5])

    x = Tensor(x_val, requires_grad=True)
    out = x ** exponent
    out.backward(upstream)

    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    tout = tx ** exponent
    tout.backward(torch.tensor(upstream, dtype=torch.float64))

    print(
        f"\n[Pow x ** {exponent}] Avalanche x.grad={x.grad} | PyTorch x.grad={tx.grad.numpy()}"
    )

    assert not np.isnan(x.grad).any()
    assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_tensor_power_and_reflected_power() -> None:
    """Verify Tensor ** Tensor (broadcasted) and scalar/ndarray ** Tensor."""
    a_val = np.array([[1.5, 2.0, 3.0], [2.5, 1.2, 4.0]])
    b_val = np.array([2.0, 0.5, -1.0])
    upstream = np.array([[1.0, -1.0, 0.5], [2.0, 0.25, -1.5]])

    a = Tensor(a_val, requires_grad=True)
    b = Tensor(b_val, requires_grad=True)
    out = a ** b
    out.backward(upstream)

    ta = torch.tensor(a_val, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(b_val, dtype=torch.float64, requires_grad=True)
    tout = ta ** tb
    tout.backward(torch.tensor(upstream, dtype=torch.float64))

    print(
        f"\n[Pow (2,3) ** (3,)] "
        f"max_diff_a={np.max(np.abs(a.grad - ta.grad.numpy())):.2e}, "
        f"max_diff_b={np.max(np.abs(b.grad - tb.grad.numpy())):.2e}"
    )

    assert a.grad is not None and a.grad.shape == a_val.shape
    assert b.grad is not None and b.grad.shape == b_val.shape
    assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(b.grad, tb.grad.numpy(), atol=1e-7, rtol=1e-6)

    # Reflected power: 2.0 ** x and np.array([2.0, 3.0]) ** x
    x_val = np.array([1.5, -0.5])
    base_arr = np.array([2.0, 3.0])
    up = np.array([1.0, 2.0])

    x = Tensor(x_val, requires_grad=True)
    r_out = (2.0 ** x) + (base_arr ** x)
    r_out.backward(up)

    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    t_base = torch.tensor(base_arr, dtype=torch.float64)
    tr_out = (2.0 ** tx) + (t_base ** tx)
    tr_out.backward(torch.tensor(up, dtype=torch.float64))

    print(
        f"[Reflected Pow] Avalanche x.grad={x.grad} | PyTorch x.grad={tx.grad.numpy()}"
    )

    assert np.allclose(r_out.data, tr_out.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_combined_multi_op_broadcasted_graph() -> None:
    """Verify gradients through a shared-node broadcasted multi-op expression."""
    rng = np.random.default_rng(7)
    a_val = rng.normal(size=(2, 3))
    b_val = rng.normal(size=(3,))
    c_val = np.abs(rng.normal(size=(2, 1))) + 0.5
    upstream = rng.normal(size=(2, 3))

    a = Tensor(a_val, requires_grad=True)
    b = Tensor(b_val, requires_grad=True)
    c = Tensor(c_val, requires_grad=True)
    out = ((a - b) ** 2) / (c + 1.0) - (-a * b)
    out.backward(upstream)

    ta = torch.tensor(a_val, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(b_val, dtype=torch.float64, requires_grad=True)
    tc = torch.tensor(c_val, dtype=torch.float64, requires_grad=True)
    tout = ((ta - tb) ** 2) / (tc + 1.0) - (-ta * tb)
    tout.backward(torch.tensor(upstream, dtype=torch.float64))

    print(
        f"\n[Combined multi-op] "
        f"max_diff_a={np.max(np.abs(a.grad - ta.grad.numpy())):.2e}, "
        f"max_diff_b={np.max(np.abs(b.grad - tb.grad.numpy())):.2e}, "
        f"max_diff_c={np.max(np.abs(c.grad - tc.grad.numpy())):.2e}"
    )

    assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(b.grad, tb.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(c.grad, tc.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_requires_grad_false_propagation() -> None:
    """Verify requires_grad=False does not attach graph nodes for new arithmetic ops."""
    a = Tensor([2.0, 4.0], requires_grad=False)
    b = Tensor([1.0, 2.0], requires_grad=False)

    for res in (-a, a - b, a / b, a ** b):
        assert not res.requires_grad
        assert res._prev == ()
        assert res._op == ""
