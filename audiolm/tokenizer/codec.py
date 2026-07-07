"""The discrete audio tokenizer.

This is a deliberately simple, fully invertible reference codec: the waveform is
cut into overlapping windowed frames, and a residual vector quantizer turns each
frame into a short column of integer codes. Decoding looks the codes back up and
overlap-adds the frames. There is no learned neural encoder — the point is a
transparent NumPy pipeline from ``audio -> codes -> audio`` that an audio
language model can sit on top of.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from audiolm.dsp.framing import frame_signal, overlap_add
from audiolm.dsp.windows import hann_window
from audiolm.quant.rvq import ResidualVQ


@dataclass
class TokenizerConfig:
    sample_rate: int = 16000
    frame_length: int = 256
    hop_length: int = 128
    num_quantizers: int = 8
    codebook_size: int = 256


class AudioTokenizer:
    """Encode audio to RVQ codes and decode codes back to audio."""

    def __init__(self, config: TokenizerConfig | None = None):
        self.config = config or TokenizerConfig()
        self.window = hann_window(self.config.frame_length)
        self.rvq = ResidualVQ(
            self.config.num_quantizers,
            self.config.codebook_size,
            self.config.frame_length,
        )
        self._fitted = False

    @property
    def num_quantizers(self) -> int:
        return self.config.num_quantizers

    def _analyze(self, audio: np.ndarray) -> np.ndarray:
        frames = frame_signal(
            audio, self.config.frame_length, self.config.hop_length, pad=True
        )
        return frames * self.window

    def fit(self, audio: np.ndarray, *, rng: np.random.Generator | None = None) -> AudioTokenizer:
        """Fit the residual quantizer on the frames of ``audio``."""
        frames = self._analyze(np.asarray(audio, dtype=np.float64))
        self.rvq.fit(frames, rng=rng)
        self._fitted = True
        return self

    def encode(self, audio: np.ndarray) -> np.ndarray:
        """Encode a waveform to integer codes of shape ``(num_quantizers, num_frames)``."""
        if not self._fitted:
            raise RuntimeError("tokenizer must be fitted before encoding")
        frames = self._analyze(np.asarray(audio, dtype=np.float64))
        return self.rvq.encode(frames)
