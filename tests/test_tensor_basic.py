"""Unit tests for core Tensor class, autograd graph, +, *, and broadcasting."""

import numpy as np
import pytest
import torch

from avalanche import Tensor


def test_scalar_example_manual_and_pytorch() -> None:
    """Verify L = (a * b) + c matches hand-calculated gradients and PyTorch."""
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0, requires_grad=True)
    c = Tensor(4.0, requires_grad=True)

    d = a * b
    loss = d + c
    loss.backward()

    assert loss.item() == pytest.approx(10.0)
    assert float(a.grad) == pytest.approx(3.0)
    assert float(b.grad) == pytest.approx(2.0)
    assert float(c.grad) == pytest.approx(1.0)

    ta = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    tc = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
    t_loss = (ta * tb) + tc
    t_loss.backward()

    print(
        f"\n[Scalar L = a*b + c] "
        f"Avalanche out={loss.item()}, grads=({a.grad}, {b.grad}, {c.grad}) | "
        f"PyTorch out={t_loss.item()}, grads=({ta.grad.item()}, {tb.grad.item()}, {tc.grad.item()})"
    )

    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(b.grad, tb.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(c.grad, tc.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_multipath_shared_node_accumulation() -> None:
    """Verify gradients accumulate correctly when a tensor is used multiple times."""
    # y = x * x + x  => dy/dx = 2x + 1 = 7 at x = 3
    x = Tensor(3.0, requires_grad=True)
    y = x * x + x
    y.backward()

    assert y.item() == pytest.approx(12.0)
    assert float(x.grad) == pytest.approx(7.0)

    # Diamond graph: out = (a + b) * (a + c)
    a_val = np.array([1.5, -2.0, 0.5])
    b_val = np.array([3.0, 4.0, -1.0])
    c_val = np.array([-0.5, 2.0, 5.0])
    upstream = np.array([2.0, -1.0, 0.5])

    a = Tensor(a_val, requires_grad=True)
    b = Tensor(b_val, requires_grad=True)
    c = Tensor(c_val, requires_grad=True)
    out = (a + b) * (a + c)
    out.backward(upstream)

    ta = torch.tensor(a_val, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(b_val, dtype=torch.float64, requires_grad=True)
    tc = torch.tensor(c_val, dtype=torch.float64, requires_grad=True)
    tout = (ta + tb) * (ta + tc)
    tout.backward(torch.tensor(upstream, dtype=torch.float64))

    print(
        f"\n[Multipath x*x+x] x.grad={x.grad} | "
        f"[Diamond] Avalanche a.grad={a.grad} vs PyTorch a.grad={ta.grad.numpy()}"
    )

    assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(b.grad, tb.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(c.grad, tc.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_vector_and_matrix_add_mul_against_pytorch() -> None:
    """Verify element-wise + and * on 2D matrices with explicit upstream grad."""
    x_val = np.array([[1.0, -2.0, 3.5], [0.5, 4.0, -1.5]])
    y_val = np.array([[2.0, 0.5, -1.0], [3.0, -2.0, 4.0]])
    z_val = np.array([[-1.0, 1.0, 2.0], [0.0, 0.5, -3.0]])
    upstream = np.array([[0.5, -1.5, 2.0], [1.0, 0.25, -0.75]])

    x = Tensor(x_val, requires_grad=True)
    y = Tensor(y_val, requires_grad=True)
    z = Tensor(z_val, requires_grad=True)
    out = (x * y) + z
    out.backward(upstream)

    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    ty = torch.tensor(y_val, dtype=torch.float64, requires_grad=True)
    tz = torch.tensor(z_val, dtype=torch.float64, requires_grad=True)
    tout = (tx * ty) + tz
    tout.backward(torch.tensor(upstream, dtype=torch.float64))

    print(
        f"\n[Matrix (x*y)+z] Avalanche x.grad=\n{x.grad}\nPyTorch x.grad=\n{tx.grad.numpy()}"
    )

    assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(y.grad, ty.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(z.grad, tz.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_reverse_scalar_and_numpy_array_ops() -> None:
    """Verify reflected operators work for Python scalars and NumPy arrays."""
    x_val = np.array([2.0, -3.0, 4.5])
    np_const = np.array([1.0, 2.0, -0.5])
    upstream = np.array([1.0, 1.0, 1.0])

    x = Tensor(x_val, requires_grad=True)
    out = (3.0 + x) * 2.5 + np_const + (np_const * x)
    out.backward(upstream)

    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    t_const = torch.tensor(np_const, dtype=torch.float64)
    tout = (3.0 + tx) * 2.5 + t_const + (t_const * tx)
    tout.backward(torch.tensor(upstream, dtype=torch.float64))

    print(
        f"\n[Reverse scalar/ndarray] Avalanche x.grad={x.grad} | PyTorch x.grad={tx.grad.numpy()}"
    )

    assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize(
    "shape_a,shape_b,op",
    [
        ((2, 3), (3,), "add"),        # Bias addition: prepended axis
        ((2, 3), (2, 1), "mul"),       # Row scaling: stretched size-1 axis
        ((2, 3, 4), (1, 3, 1), "add"), # Multi-axis size-1 broadcasting
        ((2, 3), (), "mul"),           # Matrix * scalar tensor
    ],
)
def test_broadcasting_gradients_against_pytorch(
    shape_a: tuple[int, ...], shape_b: tuple[int, ...], op: str
) -> None:
    """Verify broadcasted + and * gradients reduce back to original shapes."""
    rng = np.random.default_rng(42)
    a_val = rng.normal(size=shape_a)
    b_val = rng.normal(size=shape_b)
    upstream = rng.normal(size=np.broadcast_shapes(shape_a, shape_b))

    a = Tensor(a_val, requires_grad=True)
    b = Tensor(b_val, requires_grad=True)
    out = (a + b) if op == "add" else (a * b)
    out.backward(upstream)

    ta = torch.tensor(a_val, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(b_val, dtype=torch.float64, requires_grad=True)
    tout = (ta + tb) if op == "add" else (ta * tb)
    tout.backward(torch.tensor(upstream, dtype=torch.float64))

    print(
        f"\n[Broadcast {shape_a} {op} {shape_b}] "
        f"Avalanche b.grad.shape={b.grad.shape} max_diff_a={np.max(np.abs(a.grad - ta.grad.numpy())):.2e}, "
        f"max_diff_b={np.max(np.abs(b.grad - tb.grad.numpy())):.2e}"
    )

    assert a.grad is not None and a.grad.shape == shape_a
    assert b.grad is not None and b.grad.shape == shape_b
    assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(b.grad, tb.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_requires_grad_false_and_mixed_graph() -> None:
    """Verify requires_grad=False skips tracking and mixed graphs leave grad None."""
    a = Tensor([1.0, 2.0], requires_grad=False)
    b = Tensor([3.0, 4.0], requires_grad=False)
    c = a + b
    assert not c.requires_grad
    assert c._prev == ()

    with pytest.raises(RuntimeError, match="requires_grad=False"):
        c.backward(np.ones(2))

    # Mixed requires_grad: x wants grad, const does not
    x = Tensor([2.0, 3.0], requires_grad=True)
    const = Tensor([5.0, 6.0], requires_grad=False)
    out = x * const
    assert out.requires_grad
    out.backward(np.array([1.0, 1.0]))

    assert np.allclose(x.grad, np.array([5.0, 6.0]))
    assert const.grad is None


def test_backward_validation_and_zero_grad() -> None:
    """Verify backward() input checks and zero_grad() reset behavior."""
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    y = x * 2.0

    # Non-scalar output without explicit grad must raise RuntimeError
    with pytest.raises(RuntimeError, match="scalar"):
        y.backward()

    # Mismatched grad shape must raise ValueError
    with pytest.raises(ValueError, match="does not match"):
        y.backward(np.ones((4,)))

    # Valid explicit grad followed by zero_grad()
    y.backward(np.ones((2, 2)))
    assert np.allclose(x.grad, np.full((2, 2), 2.0))

    x.zero_grad()
    assert x.grad is None

    # Single-element non-0D tensor (shape (1, 1)) should work with default grad=None
    s = Tensor([[5.0]], requires_grad=True)
    s_out = s * 3.0
    s_out.backward()
    assert np.allclose(s.grad, np.array([[3.0]]))
