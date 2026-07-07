import numpy as np

from audiolm.tokenizer.codec import AudioTokenizer, TokenizerConfig


def _fitted_tokenizer(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(4000) / 4000
    audio = 0.4 * np.sin(2 * np.pi * 5 * t) + 0.1 * rng.standard_normal(4000)
    cfg = TokenizerConfig(
        sample_rate=4000, frame_length=64, hop_length=32, num_quantizers=6, codebook_size=64
    )
    tok = AudioTokenizer(cfg).fit(audio, rng=rng)
    return tok, audio


def test_encode_shape_matches_config():
    tok, audio = _fitted_tokenizer()
    codes = tok.encode(audio)
    assert codes.shape[0] == tok.num_quantizers
    assert codes.dtype == np.int64


def test_decode_returns_audio_like_signal():
    tok, audio = _fitted_tokenizer()
    codes = tok.encode(audio)
    recon = tok.decode(codes)
    # Reconstruction should be at least as long as the input frames cover.
    assert recon.ndim == 1
    assert recon.shape[0] >= audio.shape[0] - tok.config.frame_length


def test_encode_requires_fit():
    import pytest

    tok = AudioTokenizer(TokenizerConfig())
    with pytest.raises(RuntimeError):
        tok.encode(np.zeros(1000))


def test_lower_depth_lowers_bitrate():
    tok, _ = _fitted_tokenizer()
    assert tok.bitrate(num_quantizers=2) < tok.bitrate(num_quantizers=6)
