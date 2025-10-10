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
