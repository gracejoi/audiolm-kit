import numpy as np

from audiolm.dsp.stft import stft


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
