"""WAV I/O built on the standard library ``wave`` module.

Only 16-bit PCM audio is supported, which keeps the dependency surface at zero
beyond NumPy. Samples are exchanged as float64 in ``[-1, 1]``.
"""

from __future__ import annotations

import wave

import numpy as np

_INT16_MAX = 32767.0


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file into float64 samples in ``[-1, 1]``.

    Returns a ``(samples, sample_rate)`` tuple. Mono files return a 1-D array;
    multi-channel files return shape ``(channels, frames)``.
    """
    with wave.open(path, "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV files are supported")
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())

    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / _INT16_MAX
    if channels > 1:
        data = data.reshape(-1, channels).T
    return data, sample_rate


def write_wav(path: str, samples: np.ndarray, sample_rate: int) -> None:
    """Write float64 samples in ``[-1, 1]`` to a 16-bit PCM WAV file.

    Accepts a 1-D array (mono) or ``(channels, frames)`` for multi-channel.
    Samples are clipped to ``[-1, 1]`` before conversion.
    """
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim == 1:
        channels = 1
        interleaved = samples
    elif samples.ndim == 2:
        channels = samples.shape[0]
        interleaved = samples.T.reshape(-1)
    else:
        raise ValueError(f"expected 1-D or 2-D samples, got shape {samples.shape}")

    clipped = np.clip(interleaved, -1.0, 1.0)
    pcm = np.round(clipped * _INT16_MAX).astype("<i2")

    with wave.open(path, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
