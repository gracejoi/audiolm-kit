"""A tiny reverse-mode autograd engine over NumPy arrays.

The audio language model is built on this instead of a deep-learning framework
so the whole toolkit stays pure Python and offline. See
:mod:`audiolm.autograd.tensor` for the core :class:`Tensor` type.
"""
