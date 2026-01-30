"""A tiny ``Module`` base in the style of the mainstream frameworks.

A module owns named parameters and child modules and can enumerate every
parameter beneath it, which is what the optimizer and the serializer walk over.
Parameters are :class:`Tensor` objects with ``requires_grad=True``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, TypeVar

import numpy as np

from audiolm.autograd.tensor import Tensor

M = TypeVar("M", bound="Module")


class Module:
    """Base class holding parameters and sub-modules."""

    def __init__(self) -> None:
        self._params: dict[str, Tensor] = {}
        self._modules: dict[str, Module] = {}

    def register_parameter(self, name: str, tensor: Tensor) -> Tensor:
        tensor.requires_grad = True
        self._params[name] = tensor
        return tensor

    def register_module(self, name: str, module: M) -> M:
        self._modules[name] = module
        return module

    def parameters(self) -> Iterator[Tensor]:
        """Yield every parameter in this module and its descendants."""
        yield from self._params.values()
        for module in self._modules.values():
            yield from module.parameters()

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Tensor]]:
        for name, tensor in self._params.items():
            yield f"{prefix}{name}", tensor
        for mod_name, module in self._modules.items():
            yield from module.named_parameters(f"{prefix}{mod_name}.")

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.grad = None

    def num_parameters(self) -> int:
        return sum(int(np.prod(p.shape)) for p in self.parameters())

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Tensor:  # pragma: no cover
        raise NotImplementedError
