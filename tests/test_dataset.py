import numpy as np

from audiolm.data.dataset import TokenDataset


def test_window_is_input_plus_target():
    tokens = np.arange(20)
    ds = TokenDataset(tokens, block_size=4)
    window = ds[0]
    assert window.tolist() == [0, 1, 2, 3, 4]
    # Input is window[:-1], target is window[1:] — a one-step shift.
    assert window[:-1].tolist() == [0, 1, 2, 3]
    assert window[1:].tolist() == [1, 2, 3, 4]


def test_length_accounts_for_block():
    ds = TokenDataset(np.arange(100), block_size=8)
    assert len(ds) == 100 - 8


def test_batches_shape():
    ds = TokenDataset(np.arange(200), block_size=6)
    batches = ds.batches(batch_size=4, rng=np.random.default_rng(0))
    assert batches[0].shape == (4, 7)


def test_rejects_short_stream():
    import pytest

    with pytest.raises(ValueError):
        TokenDataset(np.arange(4), block_size=8)
