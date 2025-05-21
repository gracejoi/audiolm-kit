"""Command-line interface for audiolm-kit.

The CLI is intentionally thin: it parses arguments and dispatches to library
functions so everything it does is also reachable from Python.
"""

from __future__ import annotations

import argparse

from audiolm import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audiolm",
        description="Discrete audio tokenizer and decoder-only audio language model.",
    )
    parser.add_argument("--version", action="version", version=f"audiolm-kit {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("info", help="Print toolkit information")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info" or args.command is None:
        print(f"audiolm-kit {__version__}")
        print("pipeline: audio -> RVQ codes -> acoustic BPE -> decoder-only LM")
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
