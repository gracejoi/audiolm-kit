import numpy as np

from audiolm.quant.vq import VectorQuantizer


def test_encode_picks_nearest_centroid():
    vq = VectorQuantizer(codebook_size=3, dim=2)
    vq.codebook = np.array([[0.0, 0.0], [10.0, 10.0], [-5.0, 5.0]])
    x = np.array([[0.1, -0.1], [9.0, 11.0], [-4.0, 6.0]])
    idx = vq.encode(x)
    assert idx.tolist() == [0, 1, 2]


def test_quantize_round_trips_through_codebook():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((200, 4))
    vq = VectorQuantizer(codebook_size=16, dim=4).fit(data, rng=rng)
    q, idx = vq.quantize(data)
    assert q.shape == data.shape
    assert np.array_equal(q, vq.codebook[idx])


def test_encode_checks_dim():
    import pytest

    vq = VectorQuantizer(codebook_size=4, dim=3)
    with pytest.raises(ValueError):
        vq.encode(np.zeros((2, 5)))
