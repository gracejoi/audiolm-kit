"""A single vector-quantization codebook.

The codebook maps a continuous feature vector to the index of its nearest
entry. Fitting is done with k-means; there is no gradient-based training in the
NumPy core (the optional differentiable path lives elsewhere).
"""

from __future__ import annotations

import numpy as np

from audiolm.quant.kmeans import kmeans


class VectorQuantizer:
    """A codebook of ``codebook_size`` vectors of dimension ``dim``."""

    def __init__(self, codebook_size: int, dim: int):
        self.codebook_size = codebook_size
        self.dim = dim
        self.codebook = np.zeros((codebook_size, dim), dtype=np.float64)
        self._fitted = False

    def fit(self, data: np.ndarray, *, rng: np.random.Generator | None = None) -> VectorQuantizer:
        """Initialize the codebook from ``data`` with k-means."""
        if data.shape[1] != self.dim:
            raise ValueError(f"expected features of dim {self.dim}, got {data.shape[1]}")
        centroids, _ = kmeans(data, self.codebook_size, rng=rng)
        self.codebook = centroids
        self._fitted = True
        return self
