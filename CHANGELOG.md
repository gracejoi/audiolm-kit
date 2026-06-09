# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to
adhere to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-07-07

First public release.

### Added

- Residual vector quantization tokenizer with k-means++ codebook init and
  variable-bitrate decoding.
- Acoustic BPE that compresses the flattened code stream and round-trips
  exactly.
- A from-scratch reverse-mode autograd engine, gradient-checked against finite
  differences.
- Decoder-only transformer language model with causal attention, tied
  embeddings, and a GELU MLP.
- Adam / AdamW optimizer and a warmup-cosine learning-rate schedule.
- Temperature, top-k, and top-p sampling with autoregressive generation.
- Dependency-free WAV I/O and an STFT / mel front-end on the standard library.
- `audiolm` command-line interface: `tokenize`, `detokenize`, `train`,
  `generate`.
- Documentation (architecture, usage, design notes, API reference) and four
  runnable examples.

[Unreleased]: https://github.com/gracejoi/audiolm-kit/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/gracejoi/audiolm-kit/releases/tag/v0.1.0
