"""Causal multi-head self-attention.

The module works on a single unbatched sequence of shape ``(seq_len, d_model)``,
which keeps the tensor bookkeeping readable — the training loop feeds one
sequence at a time. Heads are split by reshaping the model dimension, scores are
masked so a position can only attend to itself and earlier positions, and a
softmax turns them into mixing weights.
"""

from __future__ import annotations

import numpy as np

from audiolm.autograd import functional as F
from audiolm.autograd.tensor import Tensor
from audiolm.nn.layers import Linear
from audiolm.nn.module import Module


def causal_mask(seq_len: int) -> np.ndarray:
    """Additive mask that is 0 on/below the diagonal and -inf above it."""
    mask = np.zeros((seq_len, seq_len), dtype=np.float64)
    mask[np.triu_indices(seq_len, k=1)] = -1e9
    return mask


class MultiHeadSelfAttention(Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / np.sqrt(self.d_head)

        self.q_proj = self.register_module("q_proj", Linear(d_model, d_model))
        self.k_proj = self.register_module("k_proj", Linear(d_model, d_model))
        self.v_proj = self.register_module("v_proj", Linear(d_model, d_model))
        self.out_proj = self.register_module("out_proj", Linear(d_model, d_model))

    def _split_heads(self, x: Tensor, seq_len: int) -> Tensor:
        # (T, d_model) -> (n_heads, T, d_head)
        return x.reshape(seq_len, self.n_heads, self.d_head).transpose(1, 0, 2)

    def forward(self, x: Tensor) -> Tensor:
        seq_len = x.shape[0]
        q = self._split_heads(self.q_proj(x), seq_len)
        k = self._split_heads(self.k_proj(x), seq_len)
        v = self._split_heads(self.v_proj(x), seq_len)

        scores = (q @ k.transpose(0, 2, 1)) * self.scale
        scores = scores + Tensor(causal_mask(seq_len))
        weights = F.softmax(scores, axis=-1)
        context = weights @ v  # (n_heads, T, d_head)

        merged = context.transpose(1, 0, 2).reshape(seq_len, self.d_model)
        return self.out_proj(merged)
