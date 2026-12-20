"""Finite-difference gradient checks (no PyTorch) and autograd stress tests."""

import numpy as np
import pytest
import torch

from avalanche import Tensor
from tests.gradcheck import assert_gradcheck


def test_gradcheck_arithmetic_and_broadcasting() -> None:
    """Finite-difference check for +, -, *, / with broadcasted shapes."""
    rng = np.random.default_rng(1)
    a = rng.normal(size=(2, 3))
    b = rng.normal(size=(3,))
    c = rng.normal(size=(2, 1))
    d = rng.normal(size=(2, 3))
    # Keep denominator safely away from zero during x ± eps perturbations.
    e = np.abs(rng.normal(size=(2, 1))) + 0.6

    def fn(ta: Tensor, tb: Tensor, tc: Tensor, td: Tensor, te: Tensor) -> Tensor:
        return (((ta + tb - tc) * td) / te).sum()

    diffs = assert_gradcheck(fn, [a, b, c, d, e])
    print(f"\n[Gradcheck arithmetic+broadcast] max_diffs={[f'{x:.2e}' for x in diffs]}")


def test_gradcheck_negation_and_power() -> None:
    """Finite-difference check for unary negation and broadcasted Tensor ** Tensor."""
    rng = np.random.default_rng(2)
    a = rng.normal(size=(2, 3))
    # Positive base so b ** c is smooth for non-integer exponents c.
    b = np.abs(rng.normal(size=(2, 3))) + 0.5
    c = rng.uniform(-1.5, 2.0, size=(3,))

    def fn(ta: Tensor, tb: Tensor, tc: Tensor) -> Tensor:
        return ((-ta) ** 2 + (tb ** tc)).mean()

    diffs = assert_gradcheck(fn, [a, b, c])
    print(f"\n[Gradcheck neg+pow] max_diffs={[f'{x:.2e}' for x in diffs]}")


@pytest.mark.parametrize(
    "shape_a,shape_b,label",
    [
        ((2, 3), (3, 4), "2D@2D"),
        ((2, 2, 3), (2, 3, 2), "3D@3D"),
        ((2, 2, 3), (3, 2), "3D@2D"),
        ((4,), (4,), "1D@1D"),
        ((3, 4), (4,), "2D@1D"),
        ((3,), (3, 4), "1D@2D"),
    ],
)
def test_gradcheck_matmul_ranks(
    shape_a: tuple[int, ...], shape_b: tuple[int, ...], label: str
) -> None:
    """Finite-difference check for matrix multiplication across rank combinations."""
    rng = np.random.default_rng(3)
    a = rng.normal(size=shape_a)
    b = rng.normal(size=shape_b)
    weights = rng.normal(size=np.matmul(a, b).shape)

    def fn(ta: Tensor, tb: Tensor) -> Tensor:
        return ((ta @ tb) * weights).sum()

    diffs = assert_gradcheck(fn, [a, b])
    print(f"\n[Gradcheck matmul {label}] max_diffs={[f'{x:.2e}' for x in diffs]}")


def test_gradcheck_reductions_math_and_shapes() -> None:
    """Finite-difference check for sum, mean, exp, log, reshape, .T, and 3D transpose."""
    rng = np.random.default_rng(4)
    x = rng.normal(size=(2, 3, 4))
    y = np.abs(rng.normal(size=(2, 3))) + 0.5
    z = rng.uniform(-1.5, 1.5, size=(2, 3))

    def fn(tx: Tensor, ty: Tensor, tz: Tensor) -> Tensor:
        # 3D non-self-inverse transpose + reductions with axis & keepdims variants
        r1 = tx.transpose(2, 0, 1).sum(axis=0, keepdims=True).mean(axis=-1)
        r2 = tx.mean(axis=(0, 2), keepdims=False).reshape(1, 3)
        # Math ops: log, exp, smooth softplus, reshape, and 2D .T
        m = (ty.log().T @ (tz.exp() + 1.0).log()).sum()
        return r1.sum() + r2.sum() + m

    diffs = assert_gradcheck(fn, [x, y, z])
    print(f"\n[Gradcheck reductions+math+shape] max_diffs={[f'{d:.2e}' for d in diffs]}")


def test_multipath_shared_weight_residual_graph() -> None:
    """Verify shared weights + skip connection + L2 penalty vs gradcheck & PyTorch."""
    rng = np.random.default_rng(5)
    x_val = rng.normal(size=(3, 4))
    w_val = rng.normal(size=(4, 4)) * 0.3
    b_val = rng.normal(size=(4,))

    def avalanche_fn(tx: Tensor, tw: Tensor, tb: Tensor) -> Tensor:
        branch1 = (tx @ tw + tb)
        branch1 = (branch1.exp() + 1.0).log()
        # Reuse tw and tb on a second branch + add residual skip connection
        branch2 = ((branch1 + tx) @ tw + tb) * 0.5
        l2_penalty = 0.5 * (tw ** 2).sum()
        return (branch2 + tx).mean() + l2_penalty

    diffs = assert_gradcheck(avalanche_fn, [x_val, w_val, b_val])

    # Cross-check against PyTorch
    tx = Tensor(x_val, requires_grad=True)
    tw = Tensor(w_val, requires_grad=True)
    tb = Tensor(b_val, requires_grad=True)
    loss = avalanche_fn(tx, tw, tb)
    loss.backward()

    px = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    pw = torch.tensor(w_val, dtype=torch.float64, requires_grad=True)
    pb = torch.tensor(b_val, dtype=torch.float64, requires_grad=True)
    p1 = (torch.exp(px @ pw + pb) + 1.0).log()
    p2 = ((p1 + px) @ pw + pb) * 0.5
    p_loss = (p2 + px).mean() + 0.5 * (pw ** 2).sum()
    p_loss.backward()

    print(
        f"\n[Shared-weight residual] gradcheck_diffs={[f'{d:.2e}' for d in diffs]} | "
        f"torch_diff_W={np.max(np.abs(tw.grad - pw.grad.numpy())):.2e}"
    )

    assert np.allclose(loss.data, p_loss.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(tx.grad, px.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(tw.grad, pw.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(tb.grad, pb.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_deep_50_step_residual_chain_stress() -> None:
    """Stress test topological sort and backprop depth across 50 residual blocks."""
    rng = np.random.default_rng(6)
    x_val = rng.normal(size=(4, 5))
    w_val = rng.normal(size=(5, 5)) * 0.25
    b_val = rng.normal(size=(5,)) * 0.2
    scale_val = np.full((1, 5), 0.9)

    # Avalanche 50-step residual chain
    h = Tensor(x_val, requires_grad=True)
    w = Tensor(w_val, requires_grad=True)
    b = Tensor(b_val, requires_grad=True)
    scale = Tensor(scale_val, requires_grad=True)

    x_leaf = h
    for _ in range(50):
        h = h + 0.05 * ((h @ w + b) * scale)
    loss = h.mean()
    loss.backward()

    # PyTorch reference
    px = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    pw = torch.tensor(w_val, dtype=torch.float64, requires_grad=True)
    pb = torch.tensor(b_val, dtype=torch.float64, requires_grad=True)
    ps = torch.tensor(scale_val, dtype=torch.float64, requires_grad=True)

    ph = px
    for _ in range(50):
        ph = ph + 0.05 * ((ph @ pw + pb) * ps)
    p_loss = ph.mean()
    p_loss.backward()

    dx = float(np.max(np.abs(x_leaf.grad - px.grad.numpy())))
    dw = float(np.max(np.abs(w.grad - pw.grad.numpy())))
    db = float(np.max(np.abs(b.grad - pb.grad.numpy())))
    ds = float(np.max(np.abs(scale.grad - ps.grad.numpy())))
    print(
        f"\n[Deep 50-step residual] loss={loss.item():.6f} vs {p_loss.item():.6f} | "
        f"diffs=(x:{dx:.2e}, w:{dw:.2e}, b:{db:.2e}, scale:{ds:.2e})"
    )

    assert np.allclose(loss.data, p_loss.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x_leaf.grad, px.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(w.grad, pw.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(b.grad, pb.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(scale.grad, ps.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_zero_grad_isolation_and_microbatch_accumulation() -> None:
    """Verify zero_grad() isolates steps while omitting it accumulates gradients."""
    rng = np.random.default_rng(7)
    w_val = rng.normal(size=(3, 2))
    x1_val = rng.normal(size=(2, 3))
    x2_val = rng.normal(size=(2, 3))

    # Case A: Accumulation across two micro-batches WITHOUT zero_grad()
    w = Tensor(w_val, requires_grad=True)
    loss1 = (Tensor(x1_val) @ w).mean()
    loss1.backward()
    grad1 = w.grad.copy()

    loss2 = (Tensor(x2_val) @ w).mean()
    loss2.backward()
    accum_grad = w.grad.copy()

    # Case B: Isolated step WITH zero_grad()
    w.zero_grad()
    assert w.grad is None
    loss2_fresh = (Tensor(x2_val) @ w).mean()
    loss2_fresh.backward()
    grad2 = w.grad.copy()

    # Cross-check against PyTorch accumulation
    pw = torch.tensor(w_val, dtype=torch.float64, requires_grad=True)
    (torch.tensor(x1_val, dtype=torch.float64) @ pw).mean().backward()
    (torch.tensor(x2_val, dtype=torch.float64) @ pw).mean().backward()

    print(
        f"\n[zero_grad & accumulation] "
        f"accum_diff_torch={np.max(np.abs(accum_grad - pw.grad.numpy())):.2e}, "
        f"sum_check_diff={np.max(np.abs(accum_grad - (grad1 + grad2))):.2e}"
    )

    assert np.allclose(accum_grad, grad1 + grad2, atol=1e-7, rtol=1e-6)
    assert np.allclose(accum_grad, pw.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_float32_dtype_preservation_against_pytorch() -> None:
    """Verify float32 inputs keep outputs and gradients in float32 and match PyTorch."""
    rng = np.random.default_rng(8)
    x_val = rng.normal(size=(3, 4)).astype(np.float32)
    w_val = rng.normal(size=(4, 2)).astype(np.float32)
    b_val = rng.normal(size=(2,)).astype(np.float32)

    x = Tensor(x_val, requires_grad=True)
    w = Tensor(w_val, requires_grad=True)
    b = Tensor(b_val, requires_grad=True)
    h = x @ w + b
    loss = ((h.exp() + 1.0).log() ** 2).mean()
    loss.backward()

    px = torch.tensor(x_val, dtype=torch.float32, requires_grad=True)
    pw = torch.tensor(w_val, dtype=torch.float32, requires_grad=True)
    pb = torch.tensor(b_val, dtype=torch.float32, requires_grad=True)
    ph = px @ pw + pb
    p_loss = ((torch.exp(ph) + 1.0).log() ** 2).mean()
    p_loss.backward()

    print(
        f"\n[float32 preservation] dtypes=({loss.dtype}, {x.grad.dtype}, {w.grad.dtype}, {b.grad.dtype}) | "
        f"max_diff_w={np.max(np.abs(w.grad - pw.grad.numpy())):.2e}"
    )

    assert loss.dtype == np.float32
    assert x.grad is not None and x.grad.dtype == np.float32
    assert w.grad is not None and w.grad.dtype == np.float32
    assert b.grad is not None and b.grad.dtype == np.float32
    assert np.allclose(loss.data, p_loss.detach().numpy(), atol=1e-5, rtol=1e-4)
    assert np.allclose(x.grad, px.grad.numpy(), atol=1e-5, rtol=1e-4)
    assert np.allclose(w.grad, pw.grad.numpy(), atol=1e-5, rtol=1e-4)
    assert np.allclose(b.grad, pb.grad.numpy(), atol=1e-5, rtol=1e-4)
