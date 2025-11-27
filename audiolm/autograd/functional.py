"""Composite differentiable functions built from :class:`Tensor` primitives.

These are the pieces a transformer needs that are awkward to express inline:
numerically stable softmax, cross-entropy over integer targets, GELU, and layer
normalization. Each is written in terms of the autograd ops so gradients flow
automatically.
"""

from __future__ import annotations

import numpy as np

from audiolm.autograd.tensor import Tensor


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Numerically stable softmax along ``axis``."""
    shifted = x - Tensor(x.data.max(axis=axis, keepdims=True))
    exp = shifted.exp()
    return exp / exp.sum(axis=axis, keepdims=True)


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    shifted = x - Tensor(x.data.max(axis=axis, keepdims=True))
    return shifted - shifted.exp().sum(axis=axis, keepdims=True).log()


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean cross-entropy of ``logits`` (``(N, vocab)``) against integer targets.

    The max-subtraction inside :func:`log_softmax` keeps the exponentials in
    range, which matters once vocabularies grow past a few thousand tokens.
    """
    targets = np.asarray(targets, dtype=np.int64)
    logp = log_softmax(logits, axis=-1)
    rows = np.arange(targets.shape[0])
    picked = logp[rows, targets]
    return -picked.mean()


def gelu(x: Tensor) -> Tensor:
    """Tanh approximation of the Gaussian error linear unit.

    Uses the same closed form as the original GELU paper's approximation, which
    only needs ``tanh`` and polynomial ops the engine already supports.
    """
    c = np.sqrt(2.0 / np.pi)
    inner = (x + x**3 * 0.044715) * c
    return x * (inner.tanh() + 1.0) * 0.5


def layer_norm(x: Tensor, gamma: Tensor, beta: Tensor, *, eps: float = 1e-5) -> Tensor:
    """Layer normalization over the last axis with learned scale and shift."""
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    var = (centered * centered).mean(axis=-1, keepdims=True)
    normed = centered / (var + eps) ** 0.5
    return normed * gamma + beta
