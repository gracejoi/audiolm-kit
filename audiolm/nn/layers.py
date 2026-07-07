"""Dense layers: ``Linear``, ``Embedding`` and ``LayerNorm``.

Weight initialization follows the usual conventions — a scaled uniform for
linear maps and a small normal for embeddings — so that activations keep a
sensible scale through a deep stack without any warmup tricks.
"""

from __future__ import annotations

import numpy as np

from audiolm.autograd import functional as F
from audiolm.autograd.tensor import Tensor
from audiolm.nn.module import Module


class Linear(Module):
    """Affine map ``y = x @ W + b``."""

    def __init__(self, in_features: int, out_features: int, *, bias: bool = True):
        super().__init__()
        limit = 1.0 / np.sqrt(in_features)
        rng = np.random.default_rng()
        w = rng.uniform(-limit, limit, size=(in_features, out_features))
        self.weight = self.register_parameter("weight", Tensor(w))
        self.bias: Tensor | None = None
        if bias:
            self.bias = self.register_parameter("bias", Tensor(np.zeros(out_features)))

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out


class Embedding(Module):
    """A lookup table mapping integer ids to dense vectors."""

    def __init__(self, num_embeddings: int, dim: int):
        super().__init__()
        table = np.random.default_rng().normal(0.0, 0.02, size=(num_embeddings, dim))
        self.weight = self.register_parameter("weight", Tensor(table))

    def forward(self, ids: np.ndarray) -> Tensor:
        return self.weight[ids]


class LayerNorm(Module):
    """Layer normalization over the last dimension with learned affine params."""

    def __init__(self, dim: int, *, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = self.register_parameter("gamma", Tensor(np.ones(dim)))
        self.beta = self.register_parameter("beta", Tensor(np.zeros(dim)))

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x, self.gamma, self.beta, eps=self.eps)
