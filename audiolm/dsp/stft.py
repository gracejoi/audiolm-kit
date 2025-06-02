"""Short-time Fourier transform.

The transform here is deliberately plain: a windowed real FFT per frame.
Everything is float64 in, complex128 out.
"""

from __future__ import annotations

import numpy as np

from audiolm.dsp.windows import hann_window


def _resolve_window(window: np.ndarray | None, n_fft: int) -> np.ndarray:
    if window is None:
        return hann_window(n_fft)
    window = np.asarray(window, dtype=np.float64)
    if window.shape != (n_fft,):
        raise ValueError(f"window must have shape ({n_fft},), got {window.shape}")
    return window


def stft(
    x: np.ndarray,
    n_fft: int,
    hop_length: int | None = None,
    window: np.ndarray | None = None,
    *,
    center: bool = True,
) -> np.ndarray:
    """Compute the STFT of a 1-D signal.

    Returns a complex array of shape ``(num_frames, n_fft // 2 + 1)``.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"expected a 1-D signal, got shape {x.shape}")
    hop = hop_length or n_fft // 4
    win = _resolve_window(window, n_fft)

    if center:
        x = np.pad(x, n_fft // 2, mode="reflect")

    if x.shape[0] < n_fft:
        x = np.pad(x, (0, n_fft - x.shape[0]))

    num_frames = 1 + (x.shape[0] - n_fft) // hop
    starts = np.arange(num_frames) * hop
    frames = np.stack([x[s : s + n_fft] for s in starts]) * win
    return np.fft.rfft(frames, axis=1)
