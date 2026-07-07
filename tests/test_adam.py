import numpy as np

from audiolm.autograd.tensor import Tensor
from audiolm.optim.adam import Adam


def test_adam_minimizes_a_quadratic():
    # Minimize f(x) = sum((x - target)^2); the minimum is at x == target.
    target = np.array([3.0, -2.0, 0.5])
    x = Tensor(np.zeros(3), requires_grad=True)
    opt = Adam([x], lr=0.1)
    for _ in range(500):
        opt.zero_grad()
        diff = x - Tensor(target)
        loss = (diff * diff).sum()
        loss.backward()
        opt.step()
    assert np.allclose(x.data, target, atol=1e-2)


def test_weight_decay_pulls_toward_zero():
    x = Tensor(np.array([5.0]), requires_grad=True)
    opt = Adam([x], lr=0.1, weight_decay=0.5)
    for _ in range(200):
        opt.zero_grad()
        # A constant loss contributes no gradient, so only decay acts.
        loss = (x * 0.0).sum()
        loss.backward()
        opt.step()
    assert abs(x.data[0]) < 5.0


def test_adam_skips_params_without_grad():
    used = Tensor(np.ones(2), requires_grad=True)
    unused = Tensor(np.ones(2), requires_grad=True)
    opt = Adam([used, unused], lr=0.1)
    opt.zero_grad()
    (used * used).sum().backward()
    before = unused.data.copy()
    opt.step()
    assert np.array_equal(unused.data, before)
