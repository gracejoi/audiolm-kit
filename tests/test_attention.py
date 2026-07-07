import numpy as np

from audiolm.autograd.tensor import Tensor
from audiolm.nn.attention import MultiHeadSelfAttention, causal_mask


def test_causal_mask_is_lower_triangular():
    mask = causal_mask(4)
    # Above the diagonal is masked out.
    assert mask[0, 1] < -1e8
    assert mask[1, 0] == 0.0
    assert mask[2, 2] == 0.0


def test_attention_output_shape():
    attn = MultiHeadSelfAttention(d_model=16, n_heads=4)
    x = Tensor(np.random.default_rng(0).standard_normal((7, 16)))
    y = attn(x)
    assert y.shape == (7, 16)


def test_attention_is_causal():
    # Changing a later timestep must not affect an earlier output position.
    attn = MultiHeadSelfAttention(d_model=8, n_heads=2)
    rng = np.random.default_rng(1)
    base = rng.standard_normal((5, 8))

    y0 = attn(Tensor(base.copy())).data
    perturbed = base.copy()
    perturbed[4] += 10.0  # change only the last position
    y1 = attn(Tensor(perturbed)).data

    # Positions 0..3 attend only to <= their index, so they are unchanged.
    assert np.allclose(y0[:4], y1[:4], atol=1e-9)
    assert not np.allclose(y0[4], y1[4])


def test_head_divisibility_checked():
    import pytest

    with pytest.raises(ValueError):
        MultiHeadSelfAttention(d_model=10, n_heads=3)
