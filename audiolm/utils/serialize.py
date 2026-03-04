"""Save and load model parameters as ``.npz`` archives.

The serializer walks a module's named parameters and stores each array under its
dotted name, alongside a small JSON blob of metadata (for example the model
config). Loading restores arrays in place, so the model must be constructed with
the same architecture first.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from audiolm.nn.module import Module


def save_module(path: str, module: Module, *, metadata: dict[str, Any] | None = None) -> None:
    """Write ``module``'s parameters (and optional metadata) to ``path``."""
    arrays = {name: tensor.data for name, tensor in module.named_parameters()}
    arrays["__metadata__"] = np.frombuffer(
        json.dumps(metadata or {}).encode("utf-8"), dtype=np.uint8
    )
    np.savez(path, **arrays)


def load_metadata(path: str) -> dict[str, Any]:
    """Read just the metadata blob back from a saved archive."""
    with np.load(path, allow_pickle=False) as data:
        raw = bytes(data["__metadata__"].tobytes())
    return json.loads(raw.decode("utf-8"))


def load_module(path: str, module: Module) -> Module:
    """Load parameters from ``path`` into an already-constructed ``module``."""
    params = dict(module.named_parameters())
    with np.load(path, allow_pickle=False) as data:
        for name, tensor in params.items():
            if name not in data:
                raise KeyError(f"missing parameter in archive: {name}")
            stored = data[name]
            if stored.shape != tensor.data.shape:
                raise ValueError(
                    f"shape mismatch for {name}: {stored.shape} != {tensor.data.shape}"
                )
            tensor.data = stored.astype(np.float64)
    return module
