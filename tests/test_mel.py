import numpy as np

from audiolm.dsp.mel import (
    hz_to_mel,
    log_mel_spectrogram,
    mel_filterbank,
    mel_to_hz,
)


def test_hz_mel_roundtrip():
    hz = np.array([0.0, 100.0, 440.0, 8000.0])
    assert np.allclose(mel_to_hz(hz_to_mel(hz)), hz)


def test_filterbank_shape_and_rows_sum_to_one():
    fb = mel_filterbank(sample_rate=16000, n_fft=512, n_mels=40)
    assert fb.shape == (40, 512 // 2 + 1)
    sums = fb.sum(axis=1)
    # Rows are normalized; interior filters should sum to one.
    assert np.allclose(sums[1:-1], 1.0, atol=1e-6)


def test_log_mel_shape():
    x = np.random.default_rng(0).standard_normal(16000)
    m = log_mel_spectrogram(x, sample_rate=16000, n_fft=512, hop_length=128, n_mels=64)
    assert m.shape[1] == 64
    assert np.all(np.isfinite(m))
