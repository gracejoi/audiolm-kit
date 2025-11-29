import numpy as np

from audiolm.autograd.functional import (
    cross_entropy,
    gelu,
    layer_norm,
    log_softmax,
    softmax,
)
from audiolm.autograd.tensor import Tensor


def _numeric_grad(f, x, eps=1e-6):
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        plus = f(x)
        x[idx] = orig - eps
        minus = f(x)
        x[idx] = orig
        grad[idx] = (plus - minus) / (2 * eps)
        it.iternext()
    return grad


def test_softmax_sums_to_one():
    x = Tensor(np.random.default_rng(0).standard_normal((4, 6)))
    probs = softmax(x, axis=-1).data
    assert np.allclose(probs.sum(axis=-1), 1.0)


def test_log_softmax_matches_log_of_softmax():
    x = Tensor(np.random.default_rng(1).standard_normal((3, 5)))
    assert np.allclose(log_softmax(x).data, np.log(softmax(x).data), atol=1e-8)


def test_gradcheck_cross_entropy():
    rng = np.random.default_rng(2)
    logits0 = rng.standard_normal((5, 7))
    targets = rng.integers(0, 7, size=5)

    def scalar(z):
        return float(cross_entropy(Tensor(z), targets).data)

    logits = Tensor(logits0.copy(), requires_grad=True)
    cross_entropy(logits, targets).backward()
    assert np.allclose(logits.grad, _numeric_grad(scalar, logits0.copy()), atol=1e-5)


def test_gradcheck_gelu():
    x0 = np.random.default_rng(3).standard_normal((6,))

    def scalar(z):
        return float(gelu(Tensor(z)).sum().data)

    x = Tensor(x0.copy(), requires_grad=True)
    gelu(x).sum().backward()
    assert np.allclose(x.grad, _numeric_grad(scalar, x0.copy()), atol=1e-5)


def test_gradcheck_layer_norm():
    rng = np.random.default_rng(4)
    x0 = rng.standard_normal((3, 8))
    gamma = Tensor(np.ones(8), requires_grad=True)
    beta = Tensor(np.zeros(8), requires_grad=True)

    def scalar(z):
        return float(layer_norm(Tensor(z), Tensor(gamma.data), Tensor(beta.data)).sum().data)

    x = Tensor(x0.copy(), requires_grad=True)
    layer_norm(x, gamma, beta).sum().backward()
    assert np.allclose(x.grad, _numeric_grad(scalar, x0.copy()), atol=1e-4)
