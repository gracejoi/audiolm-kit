import numpy as np

from audiolm.quant.usage import code_histogram, perplexity


def test_histogram_counts():
    codes = np.array([0, 0, 1, 2, 2, 2])
    hist = code_histogram(codes, codebook_size=4)
    assert hist.tolist() == [2, 1, 3, 0]


def test_uniform_usage_maxes_perplexity():
    codes = np.arange(8)
    assert abs(perplexity(codes, codebook_size=8) - 8.0) < 1e-9


def test_single_code_has_unit_perplexity():
    codes = np.zeros(20, dtype=np.int64)
    assert abs(perplexity(codes, codebook_size=16) - 1.0) < 1e-9


def test_perplexity_within_bounds():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 16, size=500)
    p = perplexity(codes, codebook_size=16)
    assert 1.0 <= p <= 16.0
