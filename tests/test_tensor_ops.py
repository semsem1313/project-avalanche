"""Unit tests for Tensor ops: matmul, sum, mean, exp, log, reshape, and transpose."""

import numpy as np
import pytest
import torch

from avalanche import Tensor


@pytest.mark.parametrize(
    "shape_a,shape_b,label",
    [
        ((2, 3), (3, 4), "2D@2D"),
        ((4, 2, 3), (4, 3, 5), "batched 3D@3D"),
        ((4, 2, 3), (3, 5), "broadcast 3D@2D"),
        ((2, 3), (4, 3, 5), "broadcast 2D@3D"),
        ((4,), (4,), "1D@1D"),
        ((3, 4), (4,), "2D@1D"),
        ((3,), (3, 4), "1D@2D"),
    ],
)
def test_matmul_all_rank_combinations(
    shape_a: tuple[int, ...], shape_b: tuple[int, ...], label: str
) -> None:
    """Verify @ forward and backward gradients match PyTorch across ranks."""
    rng = np.random.default_rng(100)
    a_val = rng.normal(size=shape_a)
    b_val = rng.normal(size=shape_b)

    a = Tensor(a_val, requires_grad=True)
    b = Tensor(b_val, requires_grad=True)
    out = a @ b

    ta = torch.tensor(a_val, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(b_val, dtype=torch.float64, requires_grad=True)
    tout = ta @ tb

    if out.size == 1:
        out.backward()
        tout.backward()
    else:
        upstream = rng.normal(size=out.shape)
        out.backward(upstream)
        tout.backward(torch.tensor(upstream, dtype=torch.float64))

    max_diff_a = float(np.max(np.abs(a.grad - ta.grad.numpy())))
    max_diff_b = float(np.max(np.abs(b.grad - tb.grad.numpy())))
    print(
        f"\n[Matmul {label}] {shape_a}@{shape_b} -> {out.shape} "
        f"max_diff_a={max_diff_a:.2e}, max_diff_b={max_diff_b:.2e}"
    )

    assert a.grad is not None and a.grad.shape == shape_a
    assert b.grad is not None and b.grad.shape == shape_b
    assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(b.grad, tb.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_reflected_matmul_ndarray() -> None:
    """Verify np.ndarray @ Tensor preserves operand order and gradients."""
    rng = np.random.default_rng(101)
    left_arr = rng.normal(size=(2, 3))
    right_val = rng.normal(size=(3, 4))
    upstream = rng.normal(size=(2, 4))

    right = Tensor(right_val, requires_grad=True)
    out = left_arr @ right
    out.backward(upstream)

    t_left = torch.tensor(left_arr, dtype=torch.float64)
    t_right = torch.tensor(right_val, dtype=torch.float64, requires_grad=True)
    tout = t_left @ t_right
    tout.backward(torch.tensor(upstream, dtype=torch.float64))

    print(
        f"\n[Reflected Matmul] max_diff={np.max(np.abs(right.grad - t_right.grad.numpy())):.2e}"
    )

    assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(right.grad, t_right.grad.numpy(), atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("axis", [None, 0, -1, (0, 2)])
@pytest.mark.parametrize("keepdims", [False, True])
def test_sum_and_mean_against_pytorch(
    axis: int | tuple[int, ...] | None, keepdims: bool
) -> None:
    """Verify sum() and mean() across axis and keepdims combinations."""
    rng = np.random.default_rng(202)
    x_val = rng.normal(size=(2, 3, 4))

    # sum
    x_sum = Tensor(x_val, requires_grad=True)
    out_sum = x_sum.sum(axis=axis, keepdims=keepdims)
    tx_sum = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    tout_sum = tx_sum.sum(dim=axis, keepdim=keepdims)

    if out_sum.size == 1:
        out_sum.backward()
        tout_sum.backward()
    else:
        up = rng.normal(size=out_sum.shape)
        out_sum.backward(up)
        tout_sum.backward(torch.tensor(up, dtype=torch.float64))

    assert out_sum.shape == tuple(tout_sum.shape)
    assert np.allclose(out_sum.data, tout_sum.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x_sum.grad, tx_sum.grad.numpy(), atol=1e-7, rtol=1e-6)

    # mean
    x_mean = Tensor(x_val, requires_grad=True)
    out_mean = x_mean.mean(axis=axis, keepdims=keepdims)
    tx_mean = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    tout_mean = tx_mean.mean(dim=axis, keepdim=keepdims)

    if out_mean.size == 1:
        out_mean.backward()
        tout_mean.backward()
    else:
        up = rng.normal(size=out_mean.shape)
        out_mean.backward(up)
        tout_mean.backward(torch.tensor(up, dtype=torch.float64))

    print(
        f"\n[sum/mean axis={axis} keepdims={keepdims}] "
        f"sum_diff={np.max(np.abs(x_sum.grad - tx_sum.grad.numpy())):.2e}, "
        f"mean_diff={np.max(np.abs(x_mean.grad - tx_mean.grad.numpy())):.2e}"
    )

    assert out_mean.shape == tuple(tout_mean.shape)
    assert np.allclose(out_mean.data, tout_mean.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x_mean.grad, tx_mean.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_exp_and_log_against_pytorch() -> None:
    """Verify exp(), log(), and identity gradient of log(exp(x))."""
    x_val = np.array([[0.1, 0.5, 1.2], [2.0, 0.3, 1.7]])
    upstream = np.array([[1.0, -0.5, 2.0], [0.25, -1.5, 0.75]])

    x1 = Tensor(x_val, requires_grad=True)
    e = x1.exp()
    e.backward(upstream)
    tx1 = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    te = torch.exp(tx1)
    te.backward(torch.tensor(upstream, dtype=torch.float64))

    assert np.allclose(e.data, te.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x1.grad, tx1.grad.numpy(), atol=1e-7, rtol=1e-6)

    x2 = Tensor(x_val, requires_grad=True)
    lg = x2.log()
    lg.backward(upstream)
    tx2 = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    tlg = torch.log(tx2)
    tlg.backward(torch.tensor(upstream, dtype=torch.float64))

    assert np.allclose(lg.data, tlg.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x2.grad, tx2.grad.numpy(), atol=1e-7, rtol=1e-6)

    # Identity: log(exp(x)) == x => gradient should be all 1s
    x3 = Tensor(np.array([-2.0, 0.0, 1.5, 3.0]), requires_grad=True)
    id_out = x3.exp().log()
    id_out.backward(np.ones(4))

    print(
        f"\n[exp/log] exp_diff={np.max(np.abs(x1.grad - tx1.grad.numpy())):.2e}, "
        f"log_diff={np.max(np.abs(x2.grad - tx2.grad.numpy())):.2e}, "
        f"log(exp(x)).grad={x3.grad}"
    )

    assert np.allclose(x3.grad, np.ones(4), atol=1e-7, rtol=1e-6)


def test_reshape_variants_against_pytorch() -> None:
    """Verify reshape with tuple arg, varargs, and -1 inferred dimensions."""
    rng = np.random.default_rng(303)
    x_val = rng.normal(size=(2, 3))

    for call in [
        lambda t: t.reshape((3, 2)),
        lambda t: t.reshape(3, 2),
        lambda t: t.reshape(-1),
        lambda t: t.reshape(2, -1),
    ]:
        x = Tensor(x_val, requires_grad=True)
        out = call(x)
        up = rng.normal(size=out.shape)
        out.backward(up)

        tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
        tout = call(tx)
        tout.backward(torch.tensor(up, dtype=torch.float64))

        assert out.shape == tuple(tout.shape)
        assert x.grad is not None and x.grad.shape == x_val.shape
        assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
        assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)

    print("\n[reshape] tuple, varargs, (-1,), (2, -1) all matched PyTorch.")


def test_transpose_and_property_T_against_pytorch() -> None:
    """Verify 2D .T/.transpose() and 3D non-self-inverse permutations."""
    rng = np.random.default_rng(404)

    # 2D .T and .transpose()
    m_val = rng.normal(size=(2, 3))
    up_2d = rng.normal(size=(3, 2))
    m = Tensor(m_val, requires_grad=True)
    mt = m.T
    mt.backward(up_2d)

    tm = torch.tensor(m_val, dtype=torch.float64, requires_grad=True)
    tmt = tm.T
    tmt.backward(torch.tensor(up_2d, dtype=torch.float64))

    assert np.allclose(mt.data, tmt.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(m.grad, tm.grad.numpy(), atol=1e-7, rtol=1e-6)

    # 3D non-self-inverse permutations: (2, 0, 1) and (1, 2, 0)
    t_val = rng.normal(size=(2, 3, 4))
    for perm in [(2, 0, 1), (1, 2, 0)]:
        x = Tensor(t_val, requires_grad=True)
        out = x.transpose(perm) if perm == (1, 2, 0) else x.transpose(*perm)
        up = rng.normal(size=out.shape)
        out.backward(up)

        tx = torch.tensor(t_val, dtype=torch.float64, requires_grad=True)
        tout = tx.permute(perm)
        tout.backward(torch.tensor(up, dtype=torch.float64))

        print(
            f"\n[transpose {perm}] {t_val.shape} -> {out.shape} "
            f"max_diff={np.max(np.abs(x.grad - tx.grad.numpy())):.2e}"
        )

        assert x.grad is not None and x.grad.shape == t_val.shape
        assert np.allclose(out.data, tout.detach().numpy(), atol=1e-7, rtol=1e-6)
        assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_chained_end_to_end_graph() -> None:
    """Verify a scalar loss combining @, +, exp, log, reshape, .T, mean, and sum."""
    rng = np.random.default_rng(505)
    x_val = rng.normal(size=(4, 3))
    w_val = rng.normal(size=(3, 2))
    b_val = rng.normal(size=(2,))

    x = Tensor(x_val, requires_grad=True)
    w = Tensor(w_val, requires_grad=True)
    b = Tensor(b_val, requires_grad=True)
    h = (x @ w + b).reshape(2, 4).T
    loss = (h.exp() + 1.0).log().mean(axis=1).sum()
    loss.backward()

    tx = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
    tw = torch.tensor(w_val, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(b_val, dtype=torch.float64, requires_grad=True)
    th = (tx @ tw + tb).reshape(2, 4).T
    t_loss = (torch.exp(th) + 1.0).log().mean(dim=1).sum()
    t_loss.backward()

    print(
        f"\n[Chained graph] Avalanche loss={loss.item():.6f} vs PyTorch={t_loss.item():.6f} | "
        f"diffs=(x:{np.max(np.abs(x.grad - tx.grad.numpy())):.2e}, "
        f"w:{np.max(np.abs(w.grad - tw.grad.numpy())):.2e}, "
        f"b:{np.max(np.abs(b.grad - tb.grad.numpy())):.2e})"
    )

    assert np.allclose(loss.data, t_loss.detach().numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(w.grad, tw.grad.numpy(), atol=1e-7, rtol=1e-6)
    assert np.allclose(b.grad, tb.grad.numpy(), atol=1e-7, rtol=1e-6)


def test_requires_grad_false_propagation_new_ops() -> None:
    """Verify requires_grad=False does not attach graph nodes for Task 1.3 ops."""
    a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=False)
    b = Tensor([[2.0, 0.5], [1.0, 3.0]], requires_grad=False)

    for res in (a @ b, a.sum(), a.mean(), a.exp(), a.log(), a.reshape(4), a.T):
        assert not res.requires_grad
        assert res._prev == ()
        assert res._op == ""
