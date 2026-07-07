import numpy as np

from audiolm.model.sample import (
    apply_temperature,
    sample_next,
    top_k_filter,
    top_p_filter,
)


def test_top_k_masks_low_logits():
    logits = np.array([1.0, 5.0, 2.0, 4.0])
    filtered = top_k_filter(logits, k=2)
    # Only the two largest survive.
    assert np.isfinite(filtered[1]) and np.isfinite(filtered[3])
    assert filtered[0] == -np.inf and filtered[2] == -np.inf


def test_top_p_keeps_at_least_one():
    logits = np.array([0.1, 0.2, 10.0])
    filtered = top_p_filter(logits, p=0.5)
    assert np.isfinite(filtered[2])
    assert np.sum(np.isfinite(filtered)) >= 1


def test_temperature_rejects_nonpositive():
    import pytest

    with pytest.raises(ValueError):
        apply_temperature(np.zeros(3), 0.0)


def test_sample_is_deterministic_with_seed():
    logits = np.array([0.5, 2.0, 1.0, 0.1])
    a = sample_next(logits, top_k=2, rng=np.random.default_rng(0))
    b = sample_next(logits, top_k=2, rng=np.random.default_rng(0))
    assert a == b


def test_greedy_like_low_temperature_picks_argmax():
    logits = np.array([0.0, 0.0, 9.0, 0.0])
    picks = [sample_next(logits, temperature=0.05, rng=np.random.default_rng(i)) for i in range(10)]
    assert set(picks) == {2}
