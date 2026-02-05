"""Configuration for the audio language model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class LMConfig:
    """Hyper-parameters for :class:`audiolm.model.lm.AudioLM`.

    ``vocab_size`` is the tokenizer vocabulary (base acoustic symbols plus any
    learned BPE merges). ``max_seq_len`` bounds the learned positional table.
    """

    vocab_size: int
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ff_mult: int = 4
    max_seq_len: int = 512
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LMConfig:
        return cls(**data)
