"""Framing helpers.

Splitting a 1-D signal into overlapping frames and stitching them back with
overlap-add is the backbone of the STFT. Keeping it in its own module lets the
STFT code stay focused on the Fourier transform itself.
"""

from __future__ import annotations

import numpy as np

# TODO: revisit perf — a strided view would avoid the copy for large signals.


def frame_signal(x: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    """Split ``x`` into overlapping frames of shape ``(num_frames, frame_length)``."""
    raise NotImplementedError
