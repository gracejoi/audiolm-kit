"""Learning-rate schedules.

A short linear warmup followed by cosine decay is the workhorse schedule for
training transformers from scratch: the warmup avoids destabilizing the freshly
initialized attention layers, and the cosine tail anneals the step size toward
zero for a clean finish.
"""

from __future__ import annotations

import math


class WarmupCosine:
    """Warmup-then-cosine learning-rate schedule.

    Call :meth:`value` with the current step to get the learning rate; the
    optimizer's ``lr`` can then be set from it.
    """

    def __init__(self, base_lr: float, warmup_steps: int, total_steps: int, min_lr: float = 0.0):
        if total_steps < warmup_steps:
            raise ValueError("total_steps must be >= warmup_steps")
        self.base_lr = base_lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr

    def value(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.base_lr * (step + 1) / max(self.warmup_steps, 1)
        progress = (step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
        progress = min(progress, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine
