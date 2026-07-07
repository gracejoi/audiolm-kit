"""The Adam optimizer.

Adam keeps per-parameter running estimates of the gradient's first and second
moments and uses them to scale each step, which makes it forgiving of the wildly
different gradient magnitudes across an embedding table, attention projections,
and layer-norm gains.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from audiolm.autograd.tensor import Tensor


class Adam:
    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self._m = [np.zeros_like(p.data) for p in self.params]
        self._v = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        """Apply one Adam update to every parameter that has a gradient."""
        self.t += 1
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t
        for i, param in enumerate(self.params):
            if param.grad is None:
                continue
            grad = param.grad
            self._m[i] = self.beta1 * self._m[i] + (1.0 - self.beta1) * grad
            self._v[i] = self.beta2 * self._v[i] + (1.0 - self.beta2) * grad * grad
            m_hat = self._m[i] / bc1
            v_hat = self._v[i] / bc2
            param.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            # Decoupled weight decay (AdamW): shrink weights directly rather than
            # folding an L2 term into the gradient, so the adaptive scaling does
            # not distort the regularization.
            if self.weight_decay:
                param.data -= self.lr * self.weight_decay * param.data

    def zero_grad(self) -> None:
        for param in self.params:
            param.grad = None
