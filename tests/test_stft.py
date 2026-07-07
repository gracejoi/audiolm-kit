import numpy as np

from audiolm.dsp.stft import istft, stft


def test_stft_shape():
    x = np.random.default_rng(0).standard_normal(2048)
    n_fft, hop = 256, 64
    spec = stft(x, n_fft=n_fft, hop_length=hop)
    assert spec.shape[1] == n_fft // 2 + 1
    assert spec.dtype == np.complex128


def test_stft_rejects_2d():
    import pytest

    with pytest.raises(ValueError):
        stft(np.zeros((2, 16)), n_fft=8)


def test_stft_of_dc_has_energy_in_bin_zero():
    x = np.ones(1024)
    spec = stft(x, n_fft=128, hop_length=32, center=False)
    # A constant signal concentrates its energy in the zeroth frequency bin.
    mag = np.abs(spec).mean(axis=0)
    assert mag[0] > mag[1:].max()


def test_stft_istft_reconstructs_a_sine():
    sr = 16000
    t = np.arange(sr) / sr
    x = 0.5 * np.sin(2 * np.pi * 220.0 * t)
    n_fft, hop = 512, 128
    spec = stft(x, n_fft=n_fft, hop_length=hop)
    y = istft(spec, n_fft=n_fft, hop_length=hop, length=x.shape[0])
    # Ignore a window's worth of edge on each side where the taper isn't unity.
    assert np.allclose(x[n_fft:-n_fft], y[n_fft:-n_fft], atol=1e-6)


def test_stft_istft_reconstructs_noise():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(8000)
    n_fft, hop = 256, 64
    y = istft(stft(x, n_fft, hop), n_fft, hop, length=x.shape[0])
    assert np.allclose(x[n_fft:-n_fft], y[n_fft:-n_fft], atol=1e-6)
