"""Framing helpers.

Splitting a 1-D signal into overlapping frames and stitching them back with
overlap-add is the backbone of the STFT. Keeping it in its own module lets the
STFT code stay focused on the Fourier transform itself.
"""

from __future__ import annotations

import numpy as np


def frame_signal(
    x: np.ndarray,
    frame_length: int,
    hop_length: int,
    *,
    pad: bool = True,
) -> np.ndarray:
    """Split ``x`` into overlapping frames of shape ``(num_frames, frame_length)``.

    With ``pad=True`` the signal is zero-padded on the right so that the last
    partial frame is kept; otherwise trailing samples that do not fill a frame
    are dropped.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"expected a 1-D signal, got shape {x.shape}")
    if frame_length <= 0 or hop_length <= 0:
        raise ValueError("frame_length and hop_length must be positive")

    if x.shape[0] < frame_length:
        if not pad:
            return np.empty((0, frame_length), dtype=np.float64)
        x = np.pad(x, (0, frame_length - x.shape[0]))

    if pad:
        remainder = (x.shape[0] - frame_length) % hop_length
        if remainder:
            x = np.pad(x, (0, hop_length - remainder))

    num_frames = 1 + (x.shape[0] - frame_length) // hop_length
    starts = np.arange(num_frames) * hop_length
    return np.stack([x[s : s + frame_length] for s in starts])


def overlap_add(frames: np.ndarray, hop_length: int) -> np.ndarray:
    """Reconstruct a signal by overlap-adding ``frames`` spaced ``hop_length`` apart."""
    frames = np.asarray(frames, dtype=np.float64)
    if frames.ndim != 2:
        raise ValueError(f"expected frames of shape (num_frames, frame_length), got {frames.shape}")
    num_frames, frame_length = frames.shape
    length = frame_length + hop_length * (num_frames - 1)
    out = np.zeros(length, dtype=np.float64)
    for i in range(num_frames):
        s = i * hop_length
        out[s : s + frame_length] += frames[i]
    return out
