import numpy as np

from audiolm.dsp.windows import hann_window


def test_hann_endpoints_are_small():
    w = hann_window(64, periodic=False)
    assert w[0] == 0.0
    assert w[-1] == 0.0


def test_hann_is_symmetric():
    w = hann_window(65, periodic=False)
    assert np.allclose(w, w[::-1])


def test_periodic_hann_supports_cola():
    # For 50% overlap, a periodic Hann window satisfies the constant-overlap-add
    # property: shifted copies sum to a constant.
    n = 256
    hop = n // 2
    w = hann_window(n)
    acc = np.zeros(n * 4)
    for start in range(0, n * 3, hop):
        acc[start : start + n] += w
    mid = acc[n : n * 3]
    assert np.allclose(mid, mid[0])


def test_negative_length_rejected():
    import pytest

    with pytest.raises(ValueError):
        hann_window(-4)
