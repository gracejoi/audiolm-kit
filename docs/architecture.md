# Architecture

`audiolm-kit` is organized as a pipeline of independent stages. Each stage is a
small package under `audiolm/` that can be understood on its own; the language
model at the end is the only part that carries learned weights.

```text
audiolm/
├── dsp/          STFT, mel, framing, windows      (waveform ↔ frames)
├── io/           WAV read/write                    (files ↔ arrays)
├── quant/        k-means, VQ, residual VQ, usage   (frames ↔ codes)
├── tokenizer/    audio tokenizer + acoustic BPE    (codes ↔ token stream)
├── autograd/     Tensor, functional                (the gradient engine)
├── nn/           Module, layers, attention, blocks (network building blocks)
├── model/        config, lm, sample, generate      (the language model)
├── optim/        Adam, schedule                    (training)
├── data/         TokenDataset                       (batching)
├── train/        Trainer                            (the loop)
└── cli.py        command-line front-end
```

## The two subsystems

### Tokenizer

The tokenizer is deterministic and has no learned gradient path. A waveform is
cut into overlapping Hann-windowed frames (`dsp.framing`), and a
`ResidualVQ` (`quant.rvq`) quantizes each frame into a column of integer codes.
Residual quantization means stage *k* encodes what stages *1..k-1* could not, so
truncating the stack yields a lower-bitrate reconstruction for free.

`tokenizer.bpe` then flattens the `(num_quantizers, num_frames)` grid into a
single sequence — offsetting each quantizer level into its own value range so it
stays invertible — and learns byte-pair merges over that sequence. Frequent
acoustic n-grams collapse into single tokens.

### Language model

The model is a standard pre-norm decoder-only transformer (`nn.transformer`)
sitting on a hand-written autograd engine (`autograd.tensor`). Token and
positional embeddings are summed, run through causal self-attention blocks, and
projected to vocabulary logits (optionally with weights tied to the input
embedding). Training is next-token cross-entropy; generation samples one token at
a time and feeds it back in.

## The autograd engine

`autograd.Tensor` wraps a NumPy array and records the operation that produced it
as a closure. `Tensor.backward()` walks the recorded graph in reverse
topological order, seeding the output gradient with ones and letting each
closure accumulate into its parents. Broadcasting is undone by summing a gradient
back down to each operand's shape. The engine implements only what a transformer
needs — matmul, elementwise ops, reductions, reshape, indexing — which keeps it
auditable and gradient-checkable.

## Data flow at a glance

| Stage | Input | Output |
| --- | --- | --- |
| `AudioTokenizer.encode` | waveform `(T,)` | codes `(Q, F)` |
| `flatten_codes` | codes `(Q, F)` | symbols `(Q·F,)` |
| `AcousticBPE.encode` | symbols | tokens (shorter) |
| `AudioLM.logits` | tokens | logits `(L, V)` |
| `generate` | prompt tokens | extended tokens |
| `AudioTokenizer.decode` | codes `(Q, F)` | waveform |
