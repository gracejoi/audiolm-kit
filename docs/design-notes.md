# Design notes

Running notes on why the toolkit is shaped the way it is. These are working
notes, not a spec — expect them to lag the code occasionally.

## Goal

Take a waveform, turn it into a short sequence of integer tokens, and model
that sequence with a plain decoder-only Transformer. The same tokens should
round-trip back to audio, so a generated token sequence is playable.

## Roadmap

1. **DSP front-end** — STFT, mel, framing, WAV I/O. Pure NumPy.
2. **Quantizer** — k-means codebooks, vector quantization, residual VQ.
3. **Tokenizer** — flatten multi-level codes, then acoustic BPE to shorten the
   stream.
4. **Autograd** — a small reverse-mode engine so the LM needs no framework.
5. **Model** — decoder-only Transformer, Adam, sampling, generation.
6. **Glue** — dataset, training loop, CLI, examples.

## Non-goals

- Beating neural codecs on quality. This is a readable reference, not a SOTA
  model.
- GPU support. Everything runs on CPU with NumPy.
