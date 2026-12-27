"""Unit tests for softmax, log_softmax, cross_entropy, and CrossEntropyLoss."""

import numpy as np
import pytest
import torch
import torch.nn as tnn
import torch.nn.functional as F

from avalanche import Tensor, losses, nn
from tests.gradcheck import assert_gradcheck


@pytest.mark.parametrize(
    "shape,axis",
    [
        ((4, 5), -1),
        ((4, 5), 0),
        ((2, 3, 4), -1),
    ],
)
def test_softmax_and_module_axes_against_pytorch(
    shape: tuple[int, ...], axis: int
) -> None:
    """Verify softmax() and nn.Softmax match PyTorch forward and backward."""
    rng = np.random.default_rng(31)
    x_val = rng.normal(size=shape)
    upstream = rng.normal(size=shape)

    x = Tensor(x_val, requires_grad=True)
    probs = nn.Softmax(axis=axis)(x)
    probs.backward(upstream)

    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    t_probs = F.softmax(tx, dim=axis)
    t_probs.backward(torch.tensor(upstream, dtype=torch.float64))

    diff_val = float(np.max(np.abs(probs.data - t_probs.detach().numpy())))
    diff_grad = float(np.max(np.abs(x.grad - tx.grad.numpy())))
    print(
        f"\n[Softmax {shape} axis={axis}] "
        f"val_diff={diff_val:.2e}, grad_diff={diff_grad:.2e}"
    )

    assert np.all(probs.data >= 0.0) and np.all(probs.data <= 1.0)
    assert np.allclose(probs.data.sum(axis=axis), 1.0, atol=1e-7)
    assert np.allclose(probs.data, t_probs.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)

    # Independent finite-difference check
    def fn(fx: Tensor) -> Tensor:
        return (losses.softmax(fx, axis=axis) * upstream).sum()

    assert_gradcheck(fn, [x_val])


def test_softmax_and_log_softmax_extreme_logits_stability() -> None:
    """Verify shifted Softmax & Log-Sum-Exp produce finite values/grads on ±1000 logits."""
    for x_val in [
        np.array([[1000.0, 1001.0, 999.0], [-1000.0, -1001.0, -999.0]]),
        np.array([[1000.0, -1000.0]]),
    ]:
        upstream = np.ones_like(x_val) * np.linspace(0.5, 1.5, x_val.size).reshape(x_val.shape)

        # softmax stability
        x1 = Tensor(x_val, requires_grad=True)
        p = losses.softmax(x1, axis=-1)
        p.backward(upstream)

        tx1 = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
        tp = F.softmax(tx1, dim=-1)
        tp.backward(torch.tensor(upstream, dtype=torch.float64))

        assert np.isfinite(p.data).all() and np.isfinite(x1.grad).all()
        assert np.allclose(p.data, tp.detach().numpy(), atol=1e-7, rtol=1e-6)
        assert np.allclose(x1.grad, tx1.grad.numpy(), atol=1e-7, rtol=1e-6)

        # log_softmax stability
        x2 = Tensor(x_val, requires_grad=True)
        lp = losses.log_softmax(x2, axis=-1)
        lp.backward(upstream)

        tx2 = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
        tlp = F.log_softmax(tx2, dim=-1)
        tlp.backward(torch.tensor(upstream, dtype=torch.float64))

        print(
            f"\n[Extreme logits {x_val.shape}] "
            f"log_softmax max_diff={np.max(np.abs(lp.data - tlp.detach().numpy())):.2e}, "
            f"grad_diff={np.max(np.abs(x2.grad - tx2.grad.numpy())):.2e}"
        )

        assert np.isfinite(lp.data).all() and np.isfinite(x2.grad).all()
        assert np.allclose(lp.data, tlp.detach().numpy(), atol=1e-7, rtol=1e-6)
        assert np.allclose(x2.grad, tx2.grad.numpy(), atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_cross_entropy_reductions_and_gradcheck(reduction: str) -> None:
    """Verify cross_entropy and CrossEntropyLoss across reductions vs PyTorch."""
    rng = np.random.default_rng(32)
    logits_val = rng.normal(size=(6, 4))
    targets = np.array([0, 3, 2, 1, 0, 2], dtype=np.int64)

    logits = Tensor(logits_val, requires_grad=True)
    loss_fn = losses.CrossEntropyLoss(reduction=reduction)
    loss = loss_fn(logits, targets)

    t_logits = torch.tensor(logits_val, dtype=torch.float64, requires_grad=True)
    t_targets = torch.tensor(targets, dtype=torch.long)
    t_loss = F.cross_entropy(t_logits, t_targets, reduction=reduction)

    if reduction == "none":
        up = rng.normal(size=loss.shape)
        loss.backward(up)
        t_loss.backward(torch.tensor(up, dtype=torch.float64))
    else:
        loss.backward()
        t_loss.backward()

    print(
        f"\n[CrossEntropy reduction={reduction}] "
        f"val_diff={np.max(np.abs(loss.data - t_loss.detach().numpy())):.2e}, "
        f"grad_diff={np.max(np.abs(logits.grad - t_logits.grad.numpy())):.2e}"
    )

    assert np.allclose(loss.data, t_loss.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(logits.grad, t_logits.grad.numpy(), atol=1e-7, rtol=1e-6)

    if reduction != "none":
        assert_gradcheck(
            lambda z: losses.cross_entropy(z, targets, reduction=reduction),
            [logits_val],
        )


def test_cross_entropy_1d_and_extreme_logits_analytic_grad() -> None:
    """Verify 1D logits and exact (probs - one_hot) / N gradient on ±1000 logits."""
    # 1D single-sample check
    z1_val = np.array([1.2, -0.5, 2.3, 0.4])
    z1 = Tensor(z1_val, requires_grad=True)
    l1 = losses.cross_entropy(z1, 2)
    l1.backward()

    tz1 = torch.tensor(z1_val, dtype=torch.float64, requires_grad=True)
    tl1 = F.cross_entropy(tz1.unsqueeze(0), torch.tensor([2], dtype=torch.long))
    tl1.backward()
    assert np.allclose(l1.data, tl1.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(z1.grad, tz1.grad.numpy(), atol=1e-7, rtol=1e-6)

    # Extreme logits: check finiteness and exact analytic formula (p - one_hot) / N
    extreme_val = np.array([[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -1001.0]])
    targets = np.array([1, 2], dtype=np.int64)

    z = Tensor(extreme_val, requires_grad=True)
    loss = losses.cross_entropy(z, targets)
    loss.backward()

    probs = losses.softmax(Tensor(extreme_val, requires_grad=False), axis=-1).data
    one_hot = np.zeros_like(extreme_val)
    one_hot[np.arange(2), targets] = 1.0
    expected_grad = (probs - one_hot) / 2.0

    print(
        f"\n[Extreme CE] loss={loss.item():.6f} | "
        f"analytic_grad_diff={np.max(np.abs(z.grad - expected_grad)):.2e}"
    )

    assert np.isfinite(loss.data).all() and np.isfinite(z.grad).all()
    assert np.allclose(z.grad, expected_grad, atol=1e-7, rtol=1e-6)


def test_mlp_with_cross_entropy_end_to_end_against_pytorch() -> None:
    """Verify Sequential(Linear -> ReLU -> Linear) -> CrossEntropyLoss matches PyTorch."""
    rng = np.random.default_rng(33)
    model = nn.Sequential(
        nn.Linear(5, 8, rng=rng),
        nn.ReLU(),
        nn.Linear(8, 4, rng=rng),
    )
    criterion = losses.CrossEntropyLoss()

    x_val = rng.normal(size=(10, 5))
    targets = rng.integers(0, 4, size=(10,))

    x = Tensor(x_val, requires_grad=True)
    loss = criterion(model(x), targets)
    loss.backward()

    l1, _, l2 = model.layers
    t_l1 = tnn.Linear(5, 8, dtype=torch.float64)
    t_l2 = tnn.Linear(8, 4, dtype=torch.float64)
    with torch.no_grad():
        t_l1.weight.copy_(torch.tensor(l1.weight.data.T, dtype=torch.float64))
        t_l1.bias.copy_(torch.tensor(l1.bias.data, dtype=torch.float64))
        t_l2.weight.copy_(torch.tensor(l2.weight.data.T, dtype=torch.float64))
        t_l2.bias.copy_(torch.tensor(l2.bias.data, dtype=torch.float64))

    t_model = tnn.Sequential(t_l1, tnn.ReLU(), t_l2)
    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    t_loss = F.cross_entropy(t_model(tx), torch.tensor(targets, dtype=torch.long))
    t_loss.backward()

    print(
        f"\n[MLP + CrossEntropy] loss={loss.item():.6f} vs {t_loss.item():.6f} | "
        f"W1_diff={np.max(np.abs(l1.weight.grad - t_l1.weight.grad.numpy().T)):.2e}, "
        f"W2_diff={np.max(np.abs(l2.weight.grad - t_l2.weight.grad.numpy().T)):.2e}"
    )

    assert np.allclose(loss.data, t_loss.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(l1.weight.grad, t_l1.weight.grad.numpy().T, atol=1e-7, rtol=1e-6)
    assert np.allclose(l1.bias.grad, t_l1.bias.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(l2.weight.grad, t_l2.weight.grad.numpy().T, atol=1e-7, rtol=1e-6)
    assert np.allclose(l2.bias.grad, t_l2.bias.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_losses_float32_and_validation_errors() -> None:
    """Verify float32 dtype preservation and clear ValueError checks."""
    z32 = Tensor(np.array([[1.0, 2.0, 3.0], [0.5, -0.5, 1.5]], dtype=np.float32), requires_grad=True)
    assert losses.softmax(z32).dtype == np.float32
    assert losses.log_softmax(z32).dtype == np.float32

    loss32 = losses.cross_entropy(z32, np.array([2, 0]))
    loss32.backward()
    assert loss32.dtype == np.float32
    assert z32.grad is not None and z32.grad.dtype == np.float32

    with pytest.raises(ValueError, match="Invalid reduction"):
        losses.cross_entropy(z32, np.array([0, 1]), reduction="invalid")

    with pytest.raises(ValueError, match="Invalid reduction"):
        losses.CrossEntropyLoss(reduction="median")

    with pytest.raises(ValueError, match="out of range|lie in"):
        losses.cross_entropy(z32, np.array([0, 5]))

    with pytest.raises(ValueError, match="targets shape"):
        losses.cross_entropy(z32, np.array([0, 1, 2]))
