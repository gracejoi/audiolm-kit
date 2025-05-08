"""WAV I/O built on the standard library ``wave`` module.

Only PCM audio is supported, which keeps the dependency surface at zero beyond
NumPy. Samples are exchanged as float64 in ``[-1, 1]``.
"""

from __future__ import annotations

import numpy as np


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file into float64 samples in ``[-1, 1]``.

    Returns a ``(samples, sample_rate)`` tuple. Multi-channel audio is returned
    with shape ``(channels, frames)``.
    """
    raise NotImplementedError


def write_wav(path: str, samples: np.ndarray, sample_rate: int) -> None:
    """Write float64 samples in ``[-1, 1]`` to a 16-bit PCM WAV file."""
    raise NotImplementedError
