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


def _cmd_tokenize(args: argparse.Namespace) -> int:
    from audiolm.io.wav import read_wav
    from audiolm.tokenizer.audio import AudioTokenizer, TokenizerConfig
    from audiolm.utils.seed import set_seed

    audio, sample_rate = read_wav(args.input)
    if audio.ndim > 1:
        audio = audio.mean(axis=0)  # downmix to mono
    cfg = TokenizerConfig(
        sample_rate=sample_rate,
        num_quantizers=args.quantizers,
        codebook_size=args.codebook_size,
    )
    tok = AudioTokenizer(cfg).fit(audio, rng=set_seed(args.seed))
    codes = tok.encode(audio)
    np.savez(args.codes, codes=codes)
    if args.tokenizer:
        tok.save(args.tokenizer)
    print(f"tokenized {audio.shape[0]} samples -> codes {codes.shape}")
    return 0


def _cmd_detokenize(args: argparse.Namespace) -> int:
    from audiolm.io.wav import write_wav
    from audiolm.tokenizer.audio import AudioTokenizer

    tok = AudioTokenizer.load(args.tokenizer)
    with np.load(args.codes, allow_pickle=False) as data:
        codes = data["codes"]
    audio = tok.decode(codes, num_quantizers=args.quantizers)
    write_wav(args.output, audio, tok.config.sample_rate)
    print(f"wrote {audio.shape[0]} samples to {args.output}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from audiolm.data.dataset import TokenDataset
    from audiolm.model.config import LMConfig
    from audiolm.model.lm import AudioLM
    from audiolm.tokenizer.bpe import flatten_codes
    from audiolm.train.trainer import TrainConfig, Trainer
    from audiolm.utils.serialize import save_module

    with np.load(args.codes, allow_pickle=False) as data:
        codes = data["codes"]
    num_q, _ = codes.shape
    codebook_size = int(codes.max()) + 1
    stream = np.array(flatten_codes(codes, codebook_size), dtype=np.int64)

    cfg = LMConfig(
        vocab_size=num_q * codebook_size,
        d_model=args.d_model,
        n_layers=args.layers,
        max_seq_len=args.block_size,
    )
    model = AudioLM(cfg)
    dataset = TokenDataset(stream, block_size=args.block_size - 1)
    trainer = Trainer(model, dataset, TrainConfig(epochs=args.epochs, seed=args.seed))
    history = trainer.fit()
    save_module(args.out, model, metadata=cfg.to_dict())
    print(f"trained {cfg.n_layers} layers, final loss {history[-1]:.4f}")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from audiolm.model.config import LMConfig
    from audiolm.model.generate import generate
    from audiolm.model.lm import AudioLM
    from audiolm.utils.seed import set_seed
    from audiolm.utils.serialize import load_metadata, load_module

    cfg = LMConfig.from_dict(load_metadata(args.model))
    model = AudioLM(cfg)
    load_module(args.model, model)
    out = generate(
        model,
        np.array([0], dtype=np.int64),
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        rng=set_seed(args.seed),
    )
    print(" ".join(str(int(t)) for t in out))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None or args.command == "info":
        print(f"audiolm-kit {__version__}")
        print("pipeline: audio -> RVQ codes -> acoustic BPE -> decoder-only LM")
        print("commands: tokenize, detokenize, train, generate")
        return 0

    handlers = {
        "tokenize": _cmd_tokenize,
        "detokenize": _cmd_detokenize,
        "train": _cmd_train,
        "generate": _cmd_generate,
    }
    return handlers[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
