# audiolm-kit

A pure-Python toolkit for **turning audio into discrete tokens and modeling
those tokens with a decoder-only autoregressive language model**. It runs on
NumPy alone — no deep-learning framework, no GPU, no network access — which
makes the whole pipeline, from a waveform to a trained language model, small
enough to read end to end.

```text
             ┌─────────────┐      ┌──────────────┐      ┌──────────────────┐
  waveform ─▶│  RVQ codec  │─────▶│ acoustic BPE │─────▶│ decoder-only LM  │
             │ (tokenizer) │ codes│  (compress)  │tokens│  (autoregressive)│
             └─────────────┘      └──────────────┘      └──────────────────┘
                    ▲                                            │
                    └────────────── decode ◀─── detokenize ◀─────┘
```

Two halves fit together:

1. **Tokenizer** — a residual vector quantizer over short windowed frames turns a
   waveform into a grid of integer codes, and an *acoustic BPE* merges frequent
   code n-grams to shorten the stream.
2. **Language model** — a small decoder-only transformer, built on a from-scratch
   reverse-mode autograd engine, learns to predict the next token and can
   generate new streams that decode back to audio.

## Why

Discrete audio tokens are the interface behind most modern audio LMs, but the
machinery is usually buried inside large training frameworks. `audiolm-kit` is a
transparent reference: every step — the STFT, the codebook, the BPE merges, the
attention math, the gradients — is plain NumPy you can step through with a
debugger.

## Install

```bash
pip install -e .          # runtime is NumPy only
pip install -e ".[dev]"   # + pytest / ruff / mypy
```

Requires Python 3.10+.

## Quickstart

```python
import numpy as np
from audiolm import AudioTokenizer, TokenizerConfig, AudioLM, LMConfig, generate
from audiolm.tokenizer.bpe import flatten_codes
from audiolm.data.dataset import TokenDataset
from audiolm.train.trainer import Trainer, TrainConfig

# 1. Tokenize a waveform into residual-VQ codes.
sr = 16000
audio = 0.4 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
tok = AudioTokenizer(TokenizerConfig(sample_rate=sr, num_quantizers=4)).fit(audio)
codes = tok.encode(audio)              # shape (num_quantizers, num_frames)

# 2. Flatten to a 1-D token stream and train a language model on it.
stream = np.array(flatten_codes(codes, tok.config.codebook_size))
model = AudioLM(LMConfig(vocab_size=int(stream.max()) + 1, d_model=64, n_layers=2))
dataset = TokenDataset(stream, block_size=32)
Trainer(model, dataset, TrainConfig(epochs=5)).fit()

# 3. Generate a new token stream.
tokens = generate(model, stream[:8], max_new_tokens=64, top_k=20)

# 4. Decode audio back — even at a lower bitrate.
recon = tok.decode(codes, num_quantizers=2)
```

## Command line

```bash
audiolm tokenize input.wav --codes codes.npz --tokenizer tok.npz
audiolm detokenize codes.npz --tokenizer tok.npz --output recon.wav --quantizers 2
audiolm train codes.npz --out model.npz --epochs 10
audiolm generate model.npz --tokens 128 --top-k 40
```

## Features

- **Residual vector quantization** with k-means++ codebook init and variable
  bitrate on decode (drop trailing quantizers, no re-encode)
- **Acoustic BPE** that compresses the flattened code stream and round-trips
  exactly
- **From-scratch autograd** — a ~250-line reverse-mode engine, gradient-checked
  against finite differences
- **Decoder-only transformer** with causal attention, tied embeddings, GELU MLPs
- **Adam / AdamW** and a warmup-cosine schedule
- **Sampling** with temperature, top-k and top-p (nucleus)
- **Dependency-free WAV I/O** and STFT / mel front-end on the standard library

## Documentation

- [Architecture](docs/architecture.md)
- [Usage guide](docs/usage.md)
- [Design notes](docs/design-notes.md)
- [API reference](docs/api-reference.md)

## License

[MIT](LICENSE).
