"""Reproducible random state.

Everything stochastic in the toolkit routes through a NumPy ``Generator`` so a
single seed makes an entire run deterministic. ``set_seed`` returns that
generator; pass it explicitly to keep call sites honest about their randomness.
"""

from __future__ import annotations

import numpy as np


def set_seed(seed: int) -> np.random.Generator:
    """Return a seeded NumPy generator.

    Parameters
    ----------
    seed:
        Non-negative integer seed.

    Returns
    -------
    numpy.random.Generator
        A generator seeded with ``seed``.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return np.random.default_rng(seed)
