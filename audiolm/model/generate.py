"""Autoregressive generation from a trained :class:`AudioLM`.

Generation is the inference-time counterpart of training: start from a prompt of
token ids, repeatedly ask the model for next-token logits, sample one token, and
append it. The context is truncated to the model's ``max_seq_len`` so long
generations stay within the learned positional range.
"""

from __future__ import annotations

import numpy as np

from audiolm.model.lm import AudioLM
from audiolm.model.sample import sample_next


def generate(
    model: AudioLM,
    prompt: np.ndarray,
    max_new_tokens: int,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Autoregressively extend ``prompt`` by ``max_new_tokens`` tokens."""
    rng = rng or np.random.default_rng()
    tokens = list(np.asarray(prompt, dtype=np.int64).tolist())
    if not tokens:
        raise ValueError("prompt must contain at least one token")

    max_ctx = model.config.max_seq_len
    for _ in range(max_new_tokens):
        context = np.array(tokens[-max_ctx:], dtype=np.int64)
        logits = model.logits(context)
        next_logits = logits.data[-1]
        nxt = sample_next(
            next_logits, temperature=temperature, top_k=top_k, top_p=top_p, rng=rng
        )
        tokens.append(nxt)
    return np.array(tokens, dtype=np.int64)
