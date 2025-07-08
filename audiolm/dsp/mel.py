"""Mel filterbank and mel spectrogram.

We use the HTK mel scale (``2595 * log10(1 + hz / 700)``) and triangular
filters that are row-normalized to sum to one, so a mel spectrogram is a
weighted average of the power spectrum rather than a sum. That keeps the
magnitudes in a comfortable range for downstream quantization.
"""

from __future__ import annotations

import numpy as np

from audiolm.dsp.stft import stft


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Build a ``(n_mels, n_fft // 2 + 1)`` triangular mel filterbank."""
    if fmax is None:
        fmax = sample_rate / 2.0
    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)

    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mel_points)

    filters = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = hz_points[m - 1], hz_points[m], hz_points[m + 1]
        rising = (fft_freqs - left) / max(center - left, 1e-9)
        falling = (right - fft_freqs) / max(right - center, 1e-9)
        filters[m - 1] = np.clip(np.minimum(rising, falling), 0.0, None)

    row_sums = filters.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    return filters / row_sums


def log_mel_spectrogram(
    x: np.ndarray,
    sample_rate: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: float | None = None,
    *,
    eps: float = 1e-10,
) -> np.ndarray:
    """Compute a log-mel spectrogram of shape ``(num_frames, n_mels)``."""
    spec = stft(x, n_fft=n_fft, hop_length=hop_length)
    power = np.abs(spec) ** 2
    fb = mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax)
    mel = power @ fb.T
    return np.log(mel + eps)
