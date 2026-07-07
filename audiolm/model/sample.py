"""Sampling strategies for autoregressive generation.

These operate on a raw 1-D logit vector for the next token and return a sampled
integer id. Temperature rescales confidence; top-k and top-p (nucleus) truncate
the tail so the model does not wander into rare, low-probability tokens.
"""

from __future__ import annotations

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max()
    e = np.exp(z)
    return e / e.sum()


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return logits / temperature


def top_k_filter(logits: np.ndarray, k: int) -> np.ndarray:
    """Mask all but the ``k`` highest logits with ``-inf``."""
    if k <= 0 or k >= logits.shape[0]:
        return logits
    kept = np.argpartition(logits, -k)[-k:]
    masked = np.full_like(logits, -np.inf)
    masked[kept] = logits[kept]
    return masked


def top_p_filter(logits: np.ndarray, p: float) -> np.ndarray:
    """Keep the smallest set of tokens whose cumulative probability exceeds ``p``."""
    if not 0.0 < p < 1.0:
        return logits
    order = np.argsort(logits)[::-1]
    probs = _softmax(logits[order])
    cumulative = np.cumsum(probs)
    # Always keep at least the top token.
    cutoff = int(np.searchsorted(cumulative, p)) + 1
    masked = np.full_like(logits, -np.inf)
    keep = order[:cutoff]
    masked[keep] = logits[keep]
    return masked


def sample_next(
    logits: np.ndarray,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
    rng: np.random.Generator | None = None,
) -> int:
    """Sample a single next-token id from ``logits`` under the given controls."""
    rng = rng or np.random.default_rng()
    filtered = apply_temperature(np.asarray(logits, dtype=np.float64), temperature)
    if top_k:
        filtered = top_k_filter(filtered, top_k)
    if top_p:
        filtered = top_p_filter(filtered, top_p)
    probs = _softmax(filtered)
    return int(rng.choice(probs.shape[0], p=probs))
