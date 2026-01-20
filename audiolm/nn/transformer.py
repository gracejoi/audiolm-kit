"""Transformer decoder block and the stack that composes them.

Each block is pre-norm: layer norm precedes attention and the MLP, and both are
wrapped in residual connections. Pre-norm is what lets a from-scratch stack
train stably without learning-rate warmup gymnastics.
"""

from __future__ import annotations

from audiolm.autograd import functional as F
from audiolm.autograd.tensor import Tensor
from audiolm.nn.attention import MultiHeadSelfAttention
from audiolm.nn.layers import LayerNorm, Linear
from audiolm.nn.module import Module


class FeedForward(Module):
    """Position-wise MLP with a GELU nonlinearity."""

    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.fc1 = self.register_module("fc1", Linear(d_model, hidden))
        self.fc2 = self.register_module("fc2", Linear(hidden, d_model))

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4):
        super().__init__()
        self.norm1 = self.register_module("norm1", LayerNorm(d_model))
        self.attn = self.register_module("attn", MultiHeadSelfAttention(d_model, n_heads))
        self.norm2 = self.register_module("norm2", LayerNorm(d_model))
        self.ff = self.register_module("ff", FeedForward(d_model, d_model * ff_mult))

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


class TransformerStack(Module):
    """A stack of ``n_layers`` decoder blocks with a final layer norm."""

    def __init__(self, n_layers: int, d_model: int, n_heads: int, ff_mult: int = 4):
        super().__init__()
        self.blocks = []
        for i in range(n_layers):
            block = self.register_module(f"block{i}", TransformerBlock(d_model, n_heads, ff_mult))
            self.blocks.append(block)
        self.norm_out = self.register_module("norm_out", LayerNorm(d_model))

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x)
        return self.norm_out(x)
