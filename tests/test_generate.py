import numpy as np

from audiolm.model.config import LMConfig
from audiolm.model.generate import generate
from audiolm.model.lm import AudioLM


def _model():
    return AudioLM(LMConfig(vocab_size=12, d_model=16, n_layers=2, n_heads=2, max_seq_len=16))


def test_generation_respects_max_new_tokens():
    model = _model()
    prompt = np.array([1, 2, 3])
    out = generate(model, prompt, max_new_tokens=5, rng=np.random.default_rng(0))
    assert out.shape[0] == prompt.shape[0] + 5
    assert out[:3].tolist() == [1, 2, 3]


def test_generation_stays_in_vocab():
    model = _model()
    out = generate(model, np.array([0]), max_new_tokens=20, rng=np.random.default_rng(1))
    assert out.min() >= 0
    assert out.max() < model.config.vocab_size


def test_generation_truncates_context():
    # Generating past max_seq_len should not raise thanks to context truncation.
    model = _model()
    out = generate(model, np.array([1, 2]), max_new_tokens=40, rng=np.random.default_rng(2))
    assert out.shape[0] == 42


def test_empty_prompt_rejected():
    import pytest

    with pytest.raises(ValueError):
        generate(_model(), np.array([], dtype=np.int64), max_new_tokens=3)
