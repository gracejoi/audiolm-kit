import numpy as np

from audiolm.autograd.tensor import Tensor


def _numeric_grad(f, x, eps=1e-6):
    """Central-difference gradient of scalar ``f`` at array ``x``."""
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


def _check(build, x0):
    """Compare autograd grad against finite differences for ``build``."""

    def scalar(xnp):
        return float(build(Tensor(xnp)).sum().data)

    t = Tensor(x0.copy(), requires_grad=True)
    build(t).sum().backward()
    assert np.allclose(t.grad, _numeric_grad(scalar, x0.copy()), atol=1e-5)


def test_gradcheck_add_mul():
    x0 = np.random.default_rng(0).standard_normal((3, 4))
    _check(lambda t: t * t + t * 3.0, x0)


def test_gradcheck_pow_and_div():
    x0 = np.abs(np.random.default_rng(1).standard_normal((4,))) + 0.5
    _check(lambda t: (t**2) / (t + 1.0), x0)


def test_gradcheck_exp_log_tanh():
    x0 = np.abs(np.random.default_rng(2).standard_normal((5,))) + 0.2
    _check(lambda t: t.exp() + t.log() + t.tanh(), x0)


def test_gradcheck_matmul():
    rng = np.random.default_rng(3)
    a0 = rng.standard_normal((3, 5))
    b = Tensor(rng.standard_normal((5, 2)), requires_grad=True)

    def scalar(anp):
        return float((Tensor(anp) @ Tensor(b.data)).sum().data)

    a = Tensor(a0.copy(), requires_grad=True)
    (a @ b).sum().backward()
    assert np.allclose(a.grad, _numeric_grad(scalar, a0.copy()), atol=1e-5)


def test_gradcheck_reduction_and_reshape():
    x0 = np.random.default_rng(4).standard_normal((2, 6))
    _check(lambda t: t.reshape(3, 4).mean(axis=1), x0)


def test_backward_requires_scalar():
    import pytest

    t = Tensor(np.ones((2, 2)), requires_grad=True)
    with pytest.raises(RuntimeError):
        (t * 2.0).backward()
