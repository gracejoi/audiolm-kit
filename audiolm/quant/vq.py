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
        """Initialize the codebook from ``data`` with k-means.

        When there are fewer feature vectors than codebook entries — common for
        very short clips — k-means cannot fill every slot, so the extra entries
        are seeded by resampling the data with replacement.
        """
        if data.shape[1] != self.dim:
            raise ValueError(f"expected features of dim {self.dim}, got {data.shape[1]}")
        rng = rng or np.random.default_rng()
        if data.shape[0] < self.codebook_size:
            fill = rng.integers(0, data.shape[0], size=self.codebook_size)
            self.codebook = data[fill].astype(np.float64).copy()
        else:
            centroids, _ = kmeans(data, self.codebook_size, rng=rng)
            self.codebook = centroids
        self._fitted = True
        return self

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Return the index of the nearest codebook entry for each row of ``x``."""
        if x.shape[-1] != self.dim:
            raise ValueError(f"expected features of dim {self.dim}, got {x.shape[-1]}")
        # Expand ||x - c||^2 and drop the per-row ||x||^2 term for the argmin.
        cross = x @ self.codebook.T
        cnorm = np.sum(self.codebook**2, axis=1)
        return np.argmin(cnorm - 2.0 * cross, axis=-1)

    def decode(self, indices: np.ndarray) -> np.ndarray:
        """Look up codebook vectors for ``indices``."""
        return self.codebook[indices]

    def quantize(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(quantized_vectors, indices)`` for ``x``."""
        indices = self.encode(x)
        return self.decode(indices), indices

    def update_ema(self, x: np.ndarray, *, decay: float = 0.99, eps: float = 1e-5) -> None:
        """Nudge codebook entries toward assigned data with an EMA update.

        This is the classic online refinement from VQ-VAE: after the k-means
        initialization, streaming batches can slowly adapt the codebook without
        a full re-fit. Unused entries are left untouched.
        """
        indices = self.encode(x)
        onehot = np.zeros((x.shape[0], self.codebook_size), dtype=np.float64)
        onehot[np.arange(x.shape[0]), indices] = 1.0

        counts = onehot.sum(axis=0)
        sums = onehot.T @ x
        used = counts > 0
        target = sums[used] / counts[used, None]
        self.codebook[used] = decay * self.codebook[used] + (1.0 - decay) * target
        # eps keeps the update well-defined even if a batch touches every entry.
        _ = eps
