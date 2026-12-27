"""Unit tests for SGD, Adam, and end-to-end toy neural network training."""

import numpy as np
import pytest
import torch
import torch.nn as tnn
import torch.nn.functional as F

from avalanche import Tensor, losses, nn, optim


def _build_matching_mlp_pair(
    seed: int, in_dim: int = 4, hidden_dim: int = 6, out_dim: int = 3
) -> tuple[nn.Sequential, tnn.Sequential]:
    """Create an Avalanche MLP and an identical PyTorch MLP with shared weights."""
    rng = np.random.default_rng(seed)
    a_model = nn.Sequential(
        nn.Linear(in_dim, hidden_dim, rng=rng),
        nn.ReLU(),
        nn.Linear(hidden_dim, out_dim, rng=rng),
    )
    a_l1, _, a_l2 = a_model.layers

    t_l1 = tnn.Linear(in_dim, hidden_dim, dtype=torch.float64)
    t_l2 = tnn.Linear(hidden_dim, out_dim, dtype=torch.float64)
    with torch.no_grad():
        t_l1.weight.copy_(torch.tensor(a_l1.weight.data.T, dtype=torch.float64))
        t_l1.bias.copy_(torch.tensor(a_l1.bias.data, dtype=torch.float64))
        t_l2.weight.copy_(torch.tensor(a_l2.weight.data.T, dtype=torch.float64))
        t_l2.bias.copy_(torch.tensor(a_l2.bias.data, dtype=torch.float64))
    t_model = tnn.Sequential(t_l1, tnn.ReLU(), t_l2)

    return a_model, t_model


def _assert_mlp_params_close(
    a_model: nn.Sequential, t_model: tnn.Sequential
) -> tuple[float, float]:
    """Assert Avalanche and PyTorch MLP weights & biases match and return max diffs."""
    a_l1, _, a_l2 = a_model.layers
    t_l1, _, t_l2 = t_model

    dw1 = float(np.max(np.abs(a_l1.weight.data - t_l1.weight.detach().numpy().T)))
    db1 = float(np.max(np.abs(a_l1.bias.data - t_l1.bias.detach().numpy())))
    dw2 = float(np.max(np.abs(a_l2.weight.data - t_l2.weight.detach().numpy().T)))
    db2 = float(np.max(np.abs(a_l2.bias.data - t_l2.bias.detach().numpy())))

    assert np.allclose(a_l1.weight.data, t_l1.weight.detach().numpy().T, atol=1e-7, rtol=1e-6)
    assert np.allclose(a_l1.bias.data, t_l1.bias.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(a_l2.weight.data, t_l2.weight.detach().numpy().T, atol=1e-7, rtol=1e-6)
    assert np.allclose(a_l2.bias.data, t_l2.bias.detach().numpy(), atol=1e-7, rtol=1e-6)

    return max(dw1, dw2), max(db1, db2)


@pytest.mark.parametrize(
    "momentum,weight_decay",
    [
        (0.0, 0.0),
        (0.9, 0.0),
        (0.9, 1e-2),
    ],
)
def test_sgd_trajectory_against_pytorch(momentum: float, weight_decay: float) -> None:
    """Verify 8 consecutive SGD steps match torch.optim.SGD."""
    rng = np.random.default_rng(40)
    a_model, t_model = _build_matching_mlp_pair(seed=41)
    criterion = losses.CrossEntropyLoss()

    a_opt = optim.SGD(
        a_model.parameters(), lr=0.05, momentum=momentum, weight_decay=weight_decay
    )
    t_opt = torch.optim.SGD(
        t_model.parameters(), lr=0.05, momentum=momentum, weight_decay=weight_decay
    )

    for _ in range(8):
        x_val = rng.normal(size=(6, 4))
        targets = rng.integers(0, 3, size=(6,))

        a_opt.zero_grad()
        a_loss = criterion(a_model(Tensor(x_val)), targets)
        a_loss.backward()
        a_opt.step()

        t_opt.zero_grad()
        t_loss = F.cross_entropy(
            t_model(torch.tensor(x_val, dtype=torch.float64)),
            torch.tensor(targets, dtype=torch.long),
        )
        t_loss.backward()
        t_opt.step()

    max_w_diff, max_b_diff = _assert_mlp_params_close(a_model, t_model)
    print(
        f"\n[SGD momentum={momentum} wd={weight_decay}] "
        f"max_w_diff={max_w_diff:.2e}, max_b_diff={max_b_diff:.2e}"
    )


@pytest.mark.parametrize("weight_decay", [0.0, 1e-2])
def test_adam_trajectory_against_pytorch(weight_decay: float) -> None:
    """Verify 10 consecutive Adam steps match torch.optim.Adam and update state."""
    rng = np.random.default_rng(50)
    a_model, t_model = _build_matching_mlp_pair(seed=51)
    criterion = losses.CrossEntropyLoss()

    a_opt = optim.Adam(
        a_model.parameters(), lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay
    )
    t_opt = torch.optim.Adam(
        t_model.parameters(), lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay
    )

    for _ in range(10):
        x_val = rng.normal(size=(6, 4))
        targets = rng.integers(0, 3, size=(6,))

        a_opt.zero_grad()
        a_loss = criterion(a_model(Tensor(x_val)), targets)
        a_loss.backward()
        a_opt.step()

        t_opt.zero_grad()
        t_loss = F.cross_entropy(
            t_model(torch.tensor(x_val, dtype=torch.float64)),
            torch.tensor(targets, dtype=torch.long),
        )
        t_loss.backward()
        t_opt.step()

    assert all(step == 10 for step in a_opt._steps)
    assert all(np.any(m != 0.0) for m in a_opt._m)
    assert all(np.any(v > 0.0) for v in a_opt._v)

    max_w_diff, max_b_diff = _assert_mlp_params_close(a_model, t_model)
    print(
        f"\n[Adam wd={weight_decay}] "
        f"max_w_diff={max_w_diff:.2e}, max_b_diff={max_b_diff:.2e}"
    )


def test_optimizer_zero_grad_none_grads_and_float32() -> None:
    """Verify zero_grad(), skipping grad=None params, and float32 preservation."""
    p_active = Tensor(np.array([1.0, -2.0], dtype=np.float32), requires_grad=True)
    p_unused = Tensor(np.array([3.0, 4.0], dtype=np.float32), requires_grad=True)
    orig_unused = p_unused.data.copy()

    for opt in [
        optim.SGD([p_active, p_unused], lr=0.1, momentum=0.9),
        optim.Adam([p_active, p_unused], lr=0.05),
    ]:
        opt.zero_grad()
        assert p_active.grad is None and p_unused.grad is None

        loss = (p_active ** 2).sum()
        loss.backward()
        opt.step()

        assert p_active.dtype == np.float32
        assert p_unused.dtype == np.float32
        assert np.array_equal(p_unused.data, orig_unused)

        opt.zero_grad()
        assert p_active.grad is None and p_unused.grad is None


def test_optimizer_validation_errors() -> None:
    """Verify optimizers reject invalid hyperparameters with clear ValueErrors."""
    p = [Tensor([1.0, 2.0], requires_grad=True)]

    with pytest.raises(ValueError, match="Learning rate"):
        optim.SGD(p, lr=0.0)
    with pytest.raises(ValueError, match="momentum"):
        optim.SGD(p, lr=0.01, momentum=-0.1)
    with pytest.raises(ValueError, match="weight_decay"):
        optim.SGD(p, lr=0.01, weight_decay=-1e-3)
    with pytest.raises(ValueError, match="beta1"):
        optim.Adam(p, lr=0.01, betas=(1.0, 0.999))
    with pytest.raises(ValueError, match="beta2"):
        optim.Adam(p, lr=0.01, betas=(0.9, -0.1))
    with pytest.raises(ValueError, match="eps"):
        optim.Adam(p, lr=0.01, eps=0.0)
    with pytest.raises(ValueError, match="weight_decay"):
        optim.Adam(p, lr=0.01, weight_decay=-1e-4)


def test_end_to_end_toy_classification_sgd_and_adam() -> None:
    """Train a 2-layer MLP on non-linear 2D XOR quadrants with SGD and Adam."""
    rng = np.random.default_rng(77)
    # Generate 120 points clustered around the 4 quadrants: XOR label = (x>0) != (y>0)
    per_quad = 30
    centers = [(-1.5, -1.5, 0), (-1.5, 1.5, 1), (1.5, -1.5, 1), (1.5, 1.5, 0)]
    xs, ys = [], []
    for cx, cy, label in centers:
        xs.append(rng.normal(loc=(cx, cy), scale=0.4, size=(per_quad, 2)))
        ys.append(np.full(per_quad, label, dtype=np.int64))
    x_data = np.vstack(xs)
    y_data = np.concatenate(ys)

    for name, make_opt in [
        ("SGD(lr=0.2, momentum=0.9)", lambda params: optim.SGD(params, lr=0.2, momentum=0.9)),
        ("Adam(lr=0.05)", lambda params: optim.Adam(params, lr=0.05)),
    ]:
        model_rng = np.random.default_rng(123)
        model = nn.Sequential(
            nn.Linear(2, 16, rng=model_rng),
            nn.ReLU(),
            nn.Linear(16, 2, rng=model_rng),
        )
        criterion = losses.CrossEntropyLoss()
        optimizer = make_opt(model.parameters())

        initial_loss = None
        final_loss = None
        for step in range(150):
            optimizer.zero_grad()
            logits = model(Tensor(x_data))
            loss = criterion(logits, y_data)
            if step == 0:
                initial_loss = loss.item()
            loss.backward()
            optimizer.step()
            final_loss = loss.item()

        preds = np.argmax(model(Tensor(x_data)).data, axis=1)
        accuracy = float(np.mean(preds == y_data))

        print(
            f"\n[XOR training {name}] "
            f"loss: {initial_loss:.4f} -> {final_loss:.4f} | acc={accuracy * 100:.1f}%"
        )

        assert initial_loss is not None and initial_loss > 0.5
        assert final_loss is not None and final_loss < 0.15
        assert accuracy >= 0.95
