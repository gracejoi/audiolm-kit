"""Residual vector quantization.

An RVQ is a stack of codebooks where each stage quantizes what the previous
stage could not represent. Summing the per-stage code vectors reconstructs the
input; using only the first few stages yields a coarser, lower-bitrate
approximation. That variable-depth property is what lets one encode support
several bitrates without re-encoding.
"""

from __future__ import annotations

import numpy as np

from audiolm.quant.vq import VectorQuantizer


class ResidualVQ:
    """A stack of ``num_quantizers`` codebooks over the residual signal."""

    def __init__(self, num_quantizers: int, codebook_size: int, dim: int):
        if num_quantizers < 1:
            raise ValueError("num_quantizers must be >= 1")
        self.num_quantizers = num_quantizers
        self.codebook_size = codebook_size
        self.dim = dim
        self.stages = [VectorQuantizer(codebook_size, dim) for _ in range(num_quantizers)]

    def fit(self, data: np.ndarray, *, rng: np.random.Generator | None = None) -> ResidualVQ:
        """Fit each stage on the running residual of the previous stages."""
        rng = rng or np.random.default_rng()
        residual = np.asarray(data, dtype=np.float64)
        for stage in self.stages:
            stage.fit(residual, rng=rng)
            quantized, _ = stage.quantize(residual)
            residual = residual - quantized
        return self

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Encode ``x`` to integer codes of shape ``(num_quantizers, len(x))``."""
        residual = np.asarray(x, dtype=np.float64)
        codes = np.empty((self.num_quantizers, x.shape[0]), dtype=np.int64)
        for i, stage in enumerate(self.stages):
            quantized, indices = stage.quantize(residual)
            codes[i] = indices
            residual = residual - quantized
        return codes

    def decode(self, codes: np.ndarray, *, num_quantizers: int | None = None) -> np.ndarray:
        """Reconstruct feature vectors by summing per-stage code vectors.

        Passing ``num_quantizers`` smaller than the full depth drops the trailing
        (fine) stages, trading reconstruction quality for a lower bitrate without
        re-encoding.
        """
        depth = self.num_quantizers if num_quantizers is None else num_quantizers
        if not 1 <= depth <= self.num_quantizers:
            raise ValueError(f"num_quantizers must be in [1, {self.num_quantizers}]")
        recon = np.zeros((codes.shape[1], self.dim), dtype=np.float64)
        for i in range(depth):
            recon += self.stages[i].decode(codes[i])
        return recon

    def quantize(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(reconstruction, codes)`` for ``x``."""
        codes = self.encode(x)
        return self.decode(codes), codes
