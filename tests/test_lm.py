import numpy as np

from audiolm.model.config import LMConfig
from audiolm.model.lm import AudioLM


def _tiny_model(tie_weights=True):
    cfg = LMConfig(
        vocab_size=20,
        d_model=16,
        n_layers=2,
        n_heads=2,
        max_seq_len=32,
        tie_weights=tie_weights,
    )
    return AudioLM(cfg)


def test_logits_shape():
    model = _tiny_model()
    tokens = np.array([1, 5, 2, 7, 3])
    logits = model.logits(tokens)
    assert logits.shape == (5, 20)


def test_loss_is_scalar_and_positive():
    model = _tiny_model()
    tokens = np.array([1, 2, 3, 4, 5, 6])
    loss = model.loss(tokens)
    assert loss.data.shape == ()
    assert loss.data > 0.0


def test_loss_backprops_to_parameters():
    model = _tiny_model()
    tokens = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    model.zero_grad()
    model.loss(tokens).backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None for g in grads)
    # At least some gradient should be non-trivial.
    assert any(np.any(np.abs(g) > 0) for g in grads)


def test_tied_model_has_fewer_params():
    tied = _tiny_model(tie_weights=True)
    untied = _tiny_model(tie_weights=False)
    assert tied.num_parameters() < untied.num_parameters()


def test_sequence_length_bound_enforced():
    import pytest

    model = _tiny_model()
    with pytest.raises(ValueError):
        model.logits(np.zeros(64, dtype=np.int64))
