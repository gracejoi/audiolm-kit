"""The decoder-only audio language model.

Token ids in, next-token logits out. The model embeds discrete audio tokens,
adds a learned positional embedding, runs a stack of causal transformer blocks,
and projects back to vocabulary logits. It is the piece that actually *models*
audio: given a prefix of acoustic tokens it predicts the next one, and sampling
from it autoregressively generates new audio token streams.
"""

from __future__ import annotations

import numpy as np

from audiolm.autograd import functional as F
from audiolm.autograd.tensor import Tensor
from audiolm.model.config import LMConfig
from audiolm.nn.layers import Embedding, Linear
from audiolm.nn.module import Module
from audiolm.nn.transformer import TransformerStack


class AudioLM(Module):
    def __init__(self, config: LMConfig):
        super().__init__()
        self.config = config
        self.token_emb = self.register_module(
            "token_emb", Embedding(config.vocab_size, config.d_model)
        )
        self.pos_emb = self.register_module(
            "pos_emb", Embedding(config.max_seq_len, config.d_model)
        )
        self.backbone = self.register_module(
            "backbone",
            TransformerStack(config.n_layers, config.d_model, config.n_heads, config.ff_mult),
        )
        # With tied weights the output projection reuses the token embedding
        # matrix (transposed), which halves the vocabulary-sized parameters and
        # ties the notions of "token as input" and "token as prediction".
        self.head: Linear | None = None
        if not config.tie_weights:
            self.head = self.register_module(
                "head", Linear(config.d_model, config.vocab_size, bias=False)
            )

    def _project(self, h: Tensor) -> Tensor:
        if self.head is not None:
            return self.head(h)
        return h @ self.token_emb.weight.transpose(1, 0)

    def logits(self, tokens: np.ndarray) -> Tensor:
        """Return next-token logits of shape ``(seq_len, vocab_size)``."""
        tokens = np.asarray(tokens, dtype=np.int64)
        seq_len = tokens.shape[0]
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"sequence length {seq_len} exceeds max {self.config.max_seq_len}")
        positions = np.arange(seq_len)
        h = self.token_emb(tokens) + self.pos_emb(positions)
        h = self.backbone(h)
        return self._project(h)

    def loss(self, tokens: np.ndarray) -> Tensor:
        """Cross-entropy of predicting ``tokens[1:]`` from ``tokens[:-1]``."""
        tokens = np.asarray(tokens, dtype=np.int64)
        logits = self.logits(tokens[:-1])
        return F.cross_entropy(logits, tokens[1:])
