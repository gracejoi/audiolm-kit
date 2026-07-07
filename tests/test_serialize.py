import numpy as np

from audiolm.model.config import LMConfig
from audiolm.model.lm import AudioLM
from audiolm.utils.serialize import load_metadata, load_module, save_module


def test_save_load_restores_params(tmp_path):
    cfg = LMConfig(vocab_size=10, d_model=16, n_layers=2, n_heads=2, max_seq_len=16)
    model = AudioLM(cfg)
    path = str(tmp_path / "model.npz")
    save_module(path, model, metadata=cfg.to_dict())

    fresh = AudioLM(cfg)
    # Params start different (random init).
    tokens = np.array([1, 2, 3, 4, 5])
    assert not np.allclose(model.logits(tokens).data, fresh.logits(tokens).data)

    load_module(path, fresh)
    assert np.allclose(model.logits(tokens).data, fresh.logits(tokens).data)


def test_metadata_roundtrips(tmp_path):
    cfg = LMConfig(vocab_size=8, d_model=8, n_layers=1, n_heads=2, max_seq_len=8)
    model = AudioLM(cfg)
    path = str(tmp_path / "m.npz")
    save_module(path, model, metadata=cfg.to_dict())
    meta = load_metadata(path)
    assert meta["vocab_size"] == 8
    assert meta["d_model"] == 8


def test_shape_mismatch_raises(tmp_path):
    import pytest

    cfg = LMConfig(vocab_size=10, d_model=16, n_layers=1, n_heads=2, max_seq_len=16)
    save_module(str(tmp_path / "m.npz"), AudioLM(cfg))
    other = AudioLM(LMConfig(vocab_size=99, d_model=16, n_layers=1, n_heads=2, max_seq_len=16))
    with pytest.raises((ValueError, KeyError)):
        load_module(str(tmp_path / "m.npz"), other)
