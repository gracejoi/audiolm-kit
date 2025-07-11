import numpy as np

from audiolm.io.wav import read_wav, write_wav


def test_wav_roundtrip_mono(tmp_path):
    sr = 16000
    t = np.arange(sr) / sr
    x = 0.5 * np.sin(2 * np.pi * 440 * t)
    path = str(tmp_path / "tone.wav")
    write_wav(path, x, sr)
    y, sr_read = read_wav(path)
    assert sr_read == sr
    assert y.shape == x.shape
    # 16-bit quantization limits precision to roughly 1/32767.
    assert np.max(np.abs(x - y)) < 1e-4


def test_wav_roundtrip_stereo(tmp_path):
    sr = 8000
    left = np.linspace(-0.5, 0.5, sr)
    right = np.linspace(0.5, -0.5, sr)
    stereo = np.stack([left, right])
    path = str(tmp_path / "stereo.wav")
    write_wav(path, stereo, sr)
    y, _ = read_wav(path)
    assert y.shape == (2, sr)


def test_write_clips_out_of_range(tmp_path):
    path = str(tmp_path / "loud.wav")
    write_wav(path, np.array([2.0, -2.0, 0.0]), 8000)
    y, _ = read_wav(path)
    assert y.max() <= 1.0
    assert y.min() >= -1.0
