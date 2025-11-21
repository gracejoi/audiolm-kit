"""A minimal reverse-mode autograd engine over NumPy arrays.

The whole audio language model is built on this so the toolkit needs no
deep-learning framework. A :class:`Tensor` wraps a NumPy array and records the
operations that produced it; calling :meth:`Tensor.backward` walks that graph in
reverse topological order and accumulates gradients.

The design is intentionally small — enough ops to build a decoder-only
transformer and no more. Broadcasting is handled by :func:`_unbroadcast`, which
sums a gradient back down to the shape of the operand that produced it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

ArrayLike = "np.ndarray | float | int | Tensor"


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Reduce ``grad`` to ``shape`` by undoing NumPy broadcasting."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    """A NumPy array that tracks gradients."""

    __slots__ = ("data", "grad", "requires_grad", "_backward", "_parents")

    def __init__(
        self,
        data: np.ndarray | float | int,
        *,
        requires_grad: bool = False,
    ):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self._backward: Callable[[], None] = lambda: None
        self._parents: tuple[Tensor, ...] = ()

    # -- construction helpers -------------------------------------------------
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def __repr__(self) -> str:
        return f"Tensor(shape={self.data.shape}, requires_grad={self.requires_grad})"

    def _child(self, data: np.ndarray, parents: tuple[Tensor, ...]) -> Tensor:
        out = Tensor(data, requires_grad=any(p.requires_grad for p in parents))
        out._parents = parents
        return out

    # -- core ops -------------------------------------------------------------
    def __add__(self, other: ArrayLike) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = self._child(self.data + other.data, (self, other))

        def _backward() -> None:
            if self.requires_grad:
                self.grad = _accumulate(self.grad, _unbroadcast(out.grad, self.data.shape))
            if other.requires_grad:
                other.grad = _accumulate(other.grad, _unbroadcast(out.grad, other.data.shape))

        out._backward = _backward
        return out

    def __mul__(self, other: ArrayLike) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = self._child(self.data * other.data, (self, other))

        def _backward() -> None:
            if self.requires_grad:
                self.grad = _accumulate(
                    self.grad, _unbroadcast(out.grad * other.data, self.data.shape)
                )
            if other.requires_grad:
                other.grad = _accumulate(
                    other.grad, _unbroadcast(out.grad * self.data, other.data.shape)
                )

        out._backward = _backward
        return out

    def matmul(self, other: Tensor) -> Tensor:
        out = self._child(self.data @ other.data, (self, other))

        def _backward() -> None:
            if self.requires_grad:
                self.grad = _accumulate(
                    self.grad, _unbroadcast(out.grad @ _swap_last(other.data), self.data.shape)
                )
            if other.requires_grad:
                other.grad = _accumulate(
                    other.grad, _unbroadcast(_swap_last(self.data) @ out.grad, other.data.shape)
                )

        out._backward = _backward
        return out

    def __matmul__(self, other: Tensor) -> Tensor:
        return self.matmul(other)

    # -- elementwise unary / scalar ops --------------------------------------
    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other: ArrayLike) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self + (-other)

    def __rsub__(self, other: ArrayLike) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(other)
        return other + (-self)

    def __radd__(self, other: ArrayLike) -> Tensor:
        return self + other

    def __rmul__(self, other: ArrayLike) -> Tensor:
        return self * other

    def __truediv__(self, other: ArrayLike) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self * other**-1.0

    def __pow__(self, power: float) -> Tensor:
        out = self._child(self.data**power, (self,))

        def _backward() -> None:
            if self.requires_grad:
                self.grad = _accumulate(
                    self.grad, out.grad * power * self.data ** (power - 1.0)
                )

        out._backward = _backward
        return out

    def exp(self) -> Tensor:
        out = self._child(np.exp(self.data), (self,))

        def _backward() -> None:
            if self.requires_grad:
                self.grad = _accumulate(self.grad, out.grad * out.data)

        out._backward = _backward
        return out

    def log(self) -> Tensor:
        out = self._child(np.log(self.data), (self,))

        def _backward() -> None:
            if self.requires_grad:
                self.grad = _accumulate(self.grad, out.grad / self.data)

        out._backward = _backward
        return out

    def tanh(self) -> Tensor:
        t = np.tanh(self.data)
        out = self._child(t, (self,))

        def _backward() -> None:
            if self.requires_grad:
                self.grad = _accumulate(self.grad, out.grad * (1.0 - t * t))

        out._backward = _backward
        return out

    # -- backward -------------------------------------------------------------
    def backward(self) -> None:
        """Backpropagate from a scalar tensor through the recorded graph."""
        if self.data.size != 1:
            raise RuntimeError("backward() only supported on scalar outputs")

        topo: list[Tensor] = []
        seen: set[int] = set()

        def build(node: Tensor) -> None:
            if id(node) in seen:
                return
            seen.add(id(node))
            for parent in node._parents:
                build(parent)
            topo.append(node)

        build(self)
        self.grad = np.ones_like(self.data)
        for node in reversed(topo):
            node._backward()


def _accumulate(existing: np.ndarray | None, update: np.ndarray) -> np.ndarray:
    return update if existing is None else existing + update


def _swap_last(a: np.ndarray) -> np.ndarray:
    return np.swapaxes(a, -1, -2)
