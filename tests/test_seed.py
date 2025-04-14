import numpy as np

from audiolm.utils import set_seed


def test_seed_is_deterministic():
    a = set_seed(0).standard_normal(16)
    b = set_seed(0).standard_normal(16)
    assert np.array_equal(a, b)


def test_different_seeds_differ():
    a = set_seed(1).standard_normal(16)
    b = set_seed(2).standard_normal(16)
    assert not np.array_equal(a, b)


def test_negative_seed_rejected():
    import pytest

    with pytest.raises(ValueError):
        set_seed(-1)
