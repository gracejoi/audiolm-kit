"""Codebook usage diagnostics.

A quantizer is only as good as the fraction of its codebook it actually uses.
Perplexity — the exponential of the code-distribution entropy — is the standard
one-number summary: it ranges from 1 (a single code used) up to the codebook
size (uniform usage).
"""

from __future__ import annotations

import numpy as np


def code_histogram(codes: np.ndarray, codebook_size: int) -> np.ndarray:
    """Count how often each code index appears in ``codes``."""
    flat = np.asarray(codes).reshape(-1)
    return np.bincount(flat, minlength=codebook_size)[:codebook_size]


def perplexity(codes: np.ndarray, codebook_size: int) -> float:
    """Return the perplexity of the code distribution.

    Higher is better: it means the model spreads mass over more of the
    codebook. Equals ``codebook_size`` for perfectly uniform usage.
    """
    counts = code_histogram(codes, codebook_size).astype(np.float64)
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts / total
    nonzero = probs > 0
    entropy = -np.sum(probs[nonzero] * np.log(probs[nonzero]))
    return float(np.exp(entropy))
