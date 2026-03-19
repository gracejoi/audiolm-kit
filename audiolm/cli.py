"""Command-line interface for audiolm-kit.

The CLI is intentionally thin: it parses arguments and dispatches to library
functions so everything it does is also reachable from Python. Four commands
cover the pipeline end to end:

    audiolm tokenize    fit a tokenizer on a WAV and dump its codes
    audiolm detokenize  turn a saved code stream back into a WAV
    audiolm train       train the language model on a token stream
    audiolm generate    sample new tokens from a trained model
"""

from __future__ import annotations

import argparse

import numpy as np

from audiolm import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audiolm",
        description="Discrete audio tokenizer and decoder-only audio language model.",
    )
    parser.add_argument("--version", action="version", version=f"audiolm-kit {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("info", help="Print toolkit information")

    p_tok = sub.add_parser("tokenize", help="Fit a tokenizer on a WAV and save its codes")
    p_tok.add_argument("input", help="Input WAV file")
    p_tok.add_argument("--codes", required=True, help="Output .npz of integer codes")
    p_tok.add_argument("--tokenizer", help="Where to save the fitted tokenizer")
    p_tok.add_argument("--quantizers", type=int, default=8)
    p_tok.add_argument("--codebook-size", type=int, default=256)
    p_tok.add_argument("--seed", type=int, default=0)

    p_det = sub.add_parser("detokenize", help="Reconstruct a WAV from saved codes")
    p_det.add_argument("codes", help="Input .npz of integer codes")
    p_det.add_argument("--tokenizer", required=True, help="Saved tokenizer to decode with")
    p_det.add_argument("--output", required=True, help="Output WAV file")
    p_det.add_argument("--quantizers", type=int, default=None, help="Decode depth (bitrate)")

    p_train = sub.add_parser("train", help="Train the language model on a token stream")
    p_train.add_argument("codes", help="Input .npz of integer codes")
    p_train.add_argument("--out", required=True, help="Output .npz model")
    p_train.add_argument("--epochs", type=int, default=5)
    p_train.add_argument("--d-model", type=int, default=128)
    p_train.add_argument("--layers", type=int, default=4)
    p_train.add_argument("--block-size", type=int, default=64)
    p_train.add_argument("--seed", type=int, default=0)

    p_gen = sub.add_parser("generate", help="Sample tokens from a trained model")
    p_gen.add_argument("model", help="Trained .npz model")
    p_gen.add_argument("--tokens", type=int, default=64, help="Number of new tokens")
    p_gen.add_argument("--temperature", type=float, default=1.0)
    p_gen.add_argument("--top-k", type=int, default=0)
    p_gen.add_argument("--seed", type=int, default=0)
    return parser
