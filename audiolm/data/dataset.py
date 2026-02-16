"""A dataset of contiguous windows over a flat token stream.

Language-model training wants many overlapping ``block_size + 1`` slices of the
corpus: the first ``block_size`` tokens are the input and the same slice shifted
by one is the target. This mirrors the classic next-token setup while keeping the
whole corpus in a single 1-D array.
"""

from __future__ import annotations

import numpy as np


class TokenDataset:
    def __init__(self, tokens: np.ndarray, block_size: int):
        self.tokens = np.asarray(tokens, dtype=np.int64)
        self.block_size = block_size
        if self.tokens.shape[0] <= block_size:
            raise ValueError("token stream must be longer than block_size")

    def __len__(self) -> int:
        return self.tokens.shape[0] - self.block_size

    def __getitem__(self, index: int) -> np.ndarray:
        """Return a ``block_size + 1`` window; caller splits input/target."""
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.tokens[index : index + self.block_size + 1]

    def batches(
        self, batch_size: int, *, rng: np.random.Generator | None = None, drop_last: bool = True
    ) -> list[np.ndarray]:
        """Yield shuffled batches, each of shape ``(batch_size, block_size + 1)``."""
        rng = rng or np.random.default_rng()
        order = rng.permutation(len(self))
        batches: list[np.ndarray] = []
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            if drop_last and idx.shape[0] < batch_size:
                break
            batches.append(np.stack([self[int(i)] for i in idx]))
        return batches
