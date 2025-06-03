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


def istft(
    spectrogram: np.ndarray,
    n_fft: int,
    hop_length: int | None = None,
    window: np.ndarray | None = None,
    *,
    center: bool = True,
    length: int | None = None,
) -> np.ndarray:
    """Invert an STFT produced by :func:`stft`.

    The synthesis applies the analysis window again and divides by the
    overlap-add of the squared window, which makes the round-trip exact wherever
    the shifted windows tile the time axis.
    """
    hop = hop_length or n_fft // 4
    win = _resolve_window(window, n_fft)

    frames = np.fft.irfft(spectrogram, n=n_fft, axis=1)
    num_frames = frames.shape[0]
    expected = n_fft + hop * (num_frames - 1)

    signal = np.zeros(expected, dtype=np.float64)
    win_sq = np.zeros(expected, dtype=np.float64)
    for i in range(num_frames):
        s = i * hop
        signal[s : s + n_fft] += frames[i] * win
        win_sq[s : s + n_fft] += win**2

    nonzero = win_sq > 1e-10
    signal[nonzero] /= win_sq[nonzero]

    if center and expected > n_fft:
        signal = signal[n_fft // 2 : -(n_fft // 2)]
    if length is not None:
        signal = signal[:length]
    return signal
