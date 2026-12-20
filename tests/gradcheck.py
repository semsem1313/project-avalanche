"""Independent central finite-difference gradient checker for Project Avalanche.

This helper uses pure calculus (no PyTorch, TensorFlow, or JAX) to verify
analytical gradients produced by ``Tensor.backward()``:

    df/dx_i  ≈  (f(x + eps * e_i) - f(x - eps * e_i)) / (2 * eps)
"""

from __future__ import annotations

from typing import Callable, List, Sequence

import numpy as np

from avalanche import Tensor


def numerical_gradients(
    fn: Callable[..., Tensor],
    inputs: Sequence[np.ndarray],
    eps: float = 1e-6,
) -> List[np.ndarray]:
    """Estimate gradients of a scalar-output function via central finite differences.

    Args:
        fn: Callable accepting ``Tensor`` arguments and returning a 1-element ``Tensor``.
        inputs: Sequence of NumPy arrays specifying the point at which to differentiate.
        eps: Small perturbation step size applied in both ``+eps`` and ``-eps`` directions.

    Returns:
        List of ``float64`` NumPy arrays matching the shapes of ``inputs``.
    """
    working = [np.array(arr, dtype=np.float64, copy=True) for arr in inputs]
    num_grads: List[np.ndarray] = []

    for i, arr in enumerate(working):
        grad_arr = np.zeros_like(arr, dtype=np.float64)

        for idx in np.ndindex(arr.shape):
            orig = arr[idx]

            arr[idx] = orig + eps
            pos_out = fn(*[Tensor(x, requires_grad=False) for x in working])
            if pos_out.size != 1:
                raise ValueError(
                    f"gradcheck requires a scalar (1-element) output, got shape {pos_out.shape}."
                )
            pos_val = pos_out.item()

            arr[idx] = orig - eps
            neg_out = fn(*[Tensor(x, requires_grad=False) for x in working])
            neg_val = neg_out.item()

            # Restore exact original value so perturbations never leak across indices.
            arr[idx] = orig
            grad_arr[idx] = (pos_val - neg_val) / (2.0 * eps)

        num_grads.append(grad_arr)

    return num_grads


def assert_gradcheck(
    fn: Callable[..., Tensor],
    inputs: Sequence[np.ndarray],
    eps: float = 1e-6,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> List[float]:
    """Assert that ``Tensor.backward()`` matches central finite differences.

    Args:
        fn: Callable accepting ``Tensor`` arguments and returning a 1-element ``Tensor``.
        inputs: Sequence of NumPy arrays to test at.
        eps: Perturbation step size for finite differences.
        atol: Absolute tolerance for ``np.allclose``.
        rtol: Relative tolerance for ``np.allclose``.

    Returns:
        List of maximum absolute errors ``max(|analytic - numeric|)`` for each input.
    """
    tensors = [Tensor(np.array(arr, dtype=np.float64, copy=True), requires_grad=True) for arr in inputs]
    out = fn(*tensors)
    if out.size != 1:
        raise ValueError(
            f"gradcheck requires a scalar (1-element) output, got shape {out.shape}."
        )
    out.backward()

    num_grads = numerical_gradients(fn, inputs, eps=eps)
    max_diffs: List[float] = []

    for i, (t, expected) in enumerate(zip(tensors, num_grads)):
        assert t.grad is not None, f"Input {i} received grad=None."
        assert t.grad.shape == expected.shape, (
            f"Input {i} grad shape {t.grad.shape} != expected {expected.shape}."
        )
        diff = float(np.max(np.abs(t.grad - expected)))
        max_diffs.append(diff)
        assert np.allclose(t.grad, expected, atol=atol, rtol=rtol), (
            f"Gradcheck failed for input {i}: max_diff={diff:.3e}\n"
            f"analytic:\n{t.grad}\nnumeric:\n{expected}"
        )

    return max_diffs
