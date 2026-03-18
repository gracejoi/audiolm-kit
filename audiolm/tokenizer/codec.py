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
        frames = frame_signal(audio, self.config.frame_length, self.config.hop_length, pad=True)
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

    def decode(self, codes: np.ndarray, *, num_quantizers: int | None = None) -> np.ndarray:
        """Reconstruct a waveform from codes with windowed overlap-add.

        The synthesis window is applied a second time and the overlap-add is
        normalized by the summed squared window, mirroring the STFT inverse, so
        constant-overlap regions reconstruct cleanly.
        """
        frames = self.rvq.decode(codes, num_quantizers=num_quantizers)
        windowed = frames * self.window
        signal = overlap_add(windowed, self.config.hop_length)

        win_sq = overlap_add(
            np.tile(self.window**2, (frames.shape[0], 1)),
            self.config.hop_length,
        )
        nonzero = win_sq > 1e-8
        signal[nonzero] /= win_sq[nonzero]
        return signal

    def bitrate(self, num_quantizers: int | None = None) -> float:
        """Bits per second at the given depth, assuming raw (un-BPE'd) codes."""
        depth = self.num_quantizers if num_quantizers is None else num_quantizers
        bits_per_frame = depth * np.log2(self.config.codebook_size)
        frames_per_second = self.config.sample_rate / self.config.hop_length
        return float(bits_per_frame * frames_per_second)

    def save(self, path: str) -> None:
        """Persist the fitted codebooks and config to an ``.npz`` archive."""
        if not self._fitted:
            raise RuntimeError("cannot save an unfitted tokenizer")
        codebooks = np.stack([stage.codebook for stage in self.rvq.stages])
        np.savez(
            path,
            codebooks=codebooks,
            sample_rate=self.config.sample_rate,
            frame_length=self.config.frame_length,
            hop_length=self.config.hop_length,
            num_quantizers=self.config.num_quantizers,
            codebook_size=self.config.codebook_size,
        )

    @classmethod
    def load(cls, path: str) -> AudioTokenizer:
        """Reconstruct a fitted tokenizer saved with :meth:`save`."""
        with np.load(path, allow_pickle=False) as data:
            config = TokenizerConfig(
                sample_rate=int(data["sample_rate"]),
                frame_length=int(data["frame_length"]),
                hop_length=int(data["hop_length"]),
                num_quantizers=int(data["num_quantizers"]),
                codebook_size=int(data["codebook_size"]),
            )
            tok = cls(config)
            for stage, codebook in zip(tok.rvq.stages, data["codebooks"], strict=True):
                stage.codebook = codebook
        tok._fitted = True
        return tok
