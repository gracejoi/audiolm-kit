import numpy as np

from audiolm.quant.rvq import ResidualVQ


def _mse(a, b):
    return float(np.mean((a - b) ** 2))


def test_encode_shape():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((300, 6))
    rvq = ResidualVQ(num_quantizers=4, codebook_size=16, dim=6).fit(data, rng=rng)
    codes = rvq.encode(data)
    assert codes.shape == (4, 300)
    assert codes.dtype == np.int64


def test_error_decreases_with_depth():
    rng = np.random.default_rng(1)
    data = rng.standard_normal((400, 8))
    rvq = ResidualVQ(num_quantizers=5, codebook_size=32, dim=8).fit(data, rng=rng)
    codes = rvq.encode(data)
    errors = [_mse(data, rvq.decode(codes, num_quantizers=d)) for d in range(1, 6)]
    # Adding stages should never increase the reconstruction error.
    for shallow, deep in zip(errors[:-1], errors[1:], strict=True):
        assert deep <= shallow + 1e-9


def test_decode_depth_out_of_range():
    import pytest

    rng = np.random.default_rng(2)
    data = rng.standard_normal((50, 4))
    rvq = ResidualVQ(num_quantizers=3, codebook_size=8, dim=4).fit(data, rng=rng)
    codes = rvq.encode(data)
    with pytest.raises(ValueError):
        rvq.decode(codes, num_quantizers=9)
