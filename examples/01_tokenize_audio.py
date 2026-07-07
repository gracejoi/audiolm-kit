"""Tokenize a synthetic waveform and measure round-trip error by bitrate.

Run with: python examples/01_tokenize_audio.py
"""

import numpy as np

from audiolm import AudioTokenizer, TokenizerConfig


def make_audio(sample_rate: int = 16000, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(sample_rate * seconds)) / sample_rate
    # A couple of harmonics plus a little noise, so the codec has something to do.
    tone = 0.5 * np.sin(2 * np.pi * 220 * t) + 0.25 * np.sin(2 * np.pi * 440 * t)
    return tone + 0.02 * np.random.default_rng(0).standard_normal(t.shape)


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    n = min(reference.shape[0], estimate.shape[0])
    ref, est = reference[:n], estimate[:n]
    noise = np.sum((ref - est) ** 2) + 1e-12
    return 10.0 * np.log10(np.sum(ref**2) / noise)


def main() -> None:
    sr = 16000
    audio = make_audio(sr)

    config = TokenizerConfig(sample_rate=sr, num_quantizers=8, codebook_size=256)
    tokenizer = AudioTokenizer(config).fit(audio)
    codes = tokenizer.encode(audio)
    print(f"encoded {audio.shape[0]} samples into codes of shape {codes.shape}")

    for depth in (2, 4, 8):
        recon = tokenizer.decode(codes, num_quantizers=depth)
        print(
            f"depth {depth}: {tokenizer.bitrate(depth) / 1000:6.1f} kbit/s, "
            f"SNR {snr_db(audio, recon):5.1f} dB"
        )


if __name__ == "__main__":
    main()
