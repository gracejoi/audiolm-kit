"""Analysis windows.

We use the periodic (DFT-even) convention for windows because it is what makes
the overlap-add reconstruction in :mod:`audiolm.dsp.stft` exact. A periodic
window of length ``n`` is the first ``n`` samples of the symmetric window of
length ``n + 1``.
"""

from __future__ import annotations

import numpy as np


def hann_window(n: int, *, periodic: bool = True) -> np.ndarray:
    """Return a Hann window of length ``n``.

    Parameters
    ----------
    n:
        Window length in samples.
    periodic:
        If ``True`` (default) return the DFT-even window suited to spectral
        analysis; otherwise return the symmetric window suited to filter design.
    """
    if n < 0:
        raise ValueError(f"window length must be non-negative, got {n}")
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.ones(1, dtype=np.float64)
    denom = n if periodic else n - 1
    k = np.arange(n, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / denom)
