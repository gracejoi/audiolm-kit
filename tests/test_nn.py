import numpy as np

from audiolm.nn.layers import Embedding, LayerNorm, Linear
from audiolm.nn.module import Module


def test_linear_shapes_and_param_count():
    layer = Linear(4, 3)
    x = np.random.default_rng(0).standard_normal((5, 4))
    from audiolm.autograd.tensor import Tensor

    y = layer(Tensor(x))
    assert y.shape == (5, 3)
    # weight (4*3) + bias (3)
    assert layer.num_parameters() == 15


def test_linear_without_bias():
    layer = Linear(6, 2, bias=False)
    assert layer.bias is None
    assert layer.num_parameters() == 12


def test_embedding_lookup():
    emb = Embedding(10, 8)
    ids = np.array([1, 3, 3])
    out = emb(ids)
    assert out.shape == (3, 8)
    assert np.array_equal(out.data[1], out.data[2])


def test_layernorm_normalizes():
    from audiolm.autograd.tensor import Tensor

    ln = LayerNorm(16)
    x = Tensor(np.random.default_rng(1).standard_normal((4, 16)) * 5 + 2)
    y = ln(x).data
    assert np.allclose(y.mean(axis=-1), 0.0, atol=1e-6)
    assert np.allclose(y.std(axis=-1), 1.0, atol=1e-2)


def test_named_parameters_are_unique():
    class Net(Module):
        def __init__(self):
            super().__init__()
            self.a = self.register_module("a", Linear(3, 3))
            self.b = self.register_module("b", Linear(3, 3))

    net = Net()
    names = [n for n, _ in net.named_parameters()]
    assert len(names) == len(set(names))
    assert "a.weight" in names and "b.bias" in names
