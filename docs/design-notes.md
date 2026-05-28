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

## Things I decided, and why

### Why a hand-written autograd instead of a framework

The whole appeal of this project is that you can read every gradient. A
framework hides the backward pass; here it is a few dozen closures you can set a
breakpoint in. The cost is speed — but for a reference on CPU that is a fine
trade. The engine is validated with finite-difference gradient checks
(`tests/test_autograd.py`, `tests/test_functional.py`) so "readable" does not
mean "unverified".

### Why one sequence at a time

The model's `forward` takes an unbatched `(seq_len, d_model)` tensor. Real
frameworks batch, but batching in a from-scratch engine means threading a batch
axis through every op and mask. Processing one sequence and averaging the
gradients across a "batch" in the trainer keeps the tensor code honest at a
modest speed cost.

### Bitrate tradeoffs

Residual VQ gives a natural quality/size knob. With `num_quantizers=8` and
`codebook_size=256`, each frame is 8·log2(256) = 64 bits; at a 128-sample hop
and 16 kHz that is 8 kbit/s *before* BPE. Dropping to 3 quantizers on decode
cuts it to 3 kbit/s with graceful degradation, because the early stages carry
the coarse structure. Acoustic BPE then compresses the *sequence length* the LM
sees, which is a separate axis from the per-frame bitrate.

### Acoustic BPE, briefly

Flattening interleaves quantizer levels within each frame and offsets level *k*
by `k · codebook_size`, so a decoder can always tell which quantizer a symbol
belongs to. Merges are greedy by frequency, ordered, and stored so encoding and
decoding are exact inverses. This mirrors the "acoustic BPE" idea from the
codec-LM literature, reduced to its essentials.

## Known rough edges

- The tokenizer codebooks are fit, not trained; quality is bounded by k-means.
- Generation is O(context) per step — there is no KV cache yet.
- BPE training is quadratic-ish in corpus length; fine for reference-scale data.
