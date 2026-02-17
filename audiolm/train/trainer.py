"""A small training loop.

The model consumes one sequence at a time, so a "batch" here is just a set of
sequences whose per-sequence losses are averaged before a single optimizer step.
The loop is deliberately explicit — no callbacks, no hooks — because its main job
is to be readable end to end.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from audiolm.data.dataset import TokenDataset
from audiolm.model.lm import AudioLM
from audiolm.optim.adam import Adam
from audiolm.optim.schedule import WarmupCosine


@dataclass
class TrainConfig:
    lr: float = 3e-3
    weight_decay: float = 0.01
    batch_size: int = 8
    epochs: int = 5
    warmup_steps: int = 20
    seed: int = 0


class Trainer:
    def __init__(self, model: AudioLM, dataset: TokenDataset, config: TrainConfig | None = None):
        self.model = model
        self.dataset = dataset
        self.config = config or TrainConfig()
        self.optimizer = Adam(
            model.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay
        )
        self.history: list[float] = []

    def _step(self, batch: np.ndarray) -> float:
        self.model.zero_grad()
        total = 0.0
        for seq in batch:
            loss = self.model.loss(seq)
            loss.backward()
            total += float(loss.data)
        # Gradients from each sequence have accumulated; scale to the mean.
        inv = 1.0 / batch.shape[0]
        for param in self.model.parameters():
            if param.grad is not None:
                param.grad *= inv
        self.optimizer.step()
        return total * inv

    def fit(self) -> list[float]:
        rng = np.random.default_rng(self.config.seed)
        batches_per_epoch = max(len(self.dataset) // self.config.batch_size, 1)
        total_steps = batches_per_epoch * self.config.epochs
        schedule = WarmupCosine(self.config.lr, self.config.warmup_steps, total_steps)

        step = 0
        for _ in range(self.config.epochs):
            for batch in self.dataset.batches(self.config.batch_size, rng=rng):
                self.optimizer.lr = schedule.value(step)
                self.history.append(self._step(batch))
                step += 1
        return self.history
