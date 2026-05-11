"""audiolm-kit: discrete audio tokenizer + decoder-only audio language model.

The top-level namespace re-exports the handful of types most users need: the
audio tokenizer and its config, the acoustic BPE, the language model and its
config, and the generation entry point.
"""

from audiolm._version import __version__
from audiolm.model.config import LMConfig
from audiolm.model.generate import generate
from audiolm.model.lm import AudioLM
from audiolm.tokenizer.audio import AudioTokenizer, TokenizerConfig
from audiolm.tokenizer.bpe import AcousticBPE

__all__ = [
    "__version__",
    "AudioTokenizer",
    "TokenizerConfig",
    "AcousticBPE",
    "AudioLM",
    "LMConfig",
    "generate",
]
