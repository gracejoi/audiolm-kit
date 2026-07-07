# API reference

The stable, public surface. Import the common types from the top level:

```python
from audiolm import (
    AudioTokenizer, TokenizerConfig,
    AcousticBPE,
    AudioLM, LMConfig,
    generate,
    __version__,
)
```

## Tokenizer

### `TokenizerConfig`

Dataclass of tokenizer hyper-parameters.

| Field | Default | Meaning |
| --- | --- | --- |
| `sample_rate` | `16000` | Audio sample rate (Hz) |
| `frame_length` | `256` | Analysis frame length (samples) |
| `hop_length` | `128` | Hop between frames (samples) |
| `num_quantizers` | `8` | Residual VQ stages |
| `codebook_size` | `256` | Entries per codebook |

### `AudioTokenizer(config)`

- `fit(audio, *, rng=None) -> AudioTokenizer` — fit codebooks on a waveform.
- `encode(audio) -> np.ndarray` — waveform → codes `(num_quantizers, num_frames)`.
- `decode(codes, *, num_quantizers=None) -> np.ndarray` — codes → waveform;
  pass a smaller depth for a lower bitrate.
- `bitrate(num_quantizers=None) -> float` — bits/second at a given depth.
- `save(path)` / `AudioTokenizer.load(path)` — persist fitted codebooks.

### `AcousticBPE(num_quantizers, codebook_size)`

- `train(sequences, num_merges) -> AcousticBPE` — learn greedy merges.
- `encode(symbols) -> list[int]` / `decode(tokens) -> list[int]` — exact inverses.
- `vocab_size` — base symbols plus learned merges.
- `state_dict()` / `AcousticBPE.from_state_dict(state)` — serialize merges.

Module helpers: `flatten_codes(codes, codebook_size)` and
`unflatten_codes(symbols, num_quantizers, codebook_size)`.

## Model

### `LMConfig`

| Field | Default | Meaning |
| --- | --- | --- |
| `vocab_size` | — (required) | Token vocabulary size |
| `d_model` | `128` | Model width |
| `n_layers` | `4` | Transformer blocks |
| `n_heads` | `4` | Attention heads |
| `ff_mult` | `4` | MLP expansion factor |
| `max_seq_len` | `512` | Positional table size |
| `tie_weights` | `True` | Share input/output embeddings |

### `AudioLM(config)`

- `logits(tokens) -> Tensor` — next-token logits `(seq_len, vocab_size)`.
- `loss(tokens) -> Tensor` — mean next-token cross-entropy.
- `parameters()` / `num_parameters()` — from the `Module` base.

### `generate(model, prompt, max_new_tokens, *, temperature=1.0, top_k=0, top_p=0.0, rng=None)`

Autoregressively extend `prompt`; returns the full token array.

## Training

- `Trainer(model, dataset, config=TrainConfig())` with `.fit() -> list[float]`.
- `TokenDataset(tokens, block_size)` with `.batches(batch_size, *, rng=None)`.
- `Adam(params, lr, betas, eps, weight_decay)` and `WarmupCosine(...)`.

## Autograd

- `autograd.tensor.Tensor(data, *, requires_grad=False)` with `+ - * / ** @`,
  `exp/log/tanh`, `sum/mean/max`, `reshape/transpose`, indexing, and
  `backward()`.
- `autograd.functional`: `softmax`, `log_softmax`, `cross_entropy`, `gelu`,
  `layer_norm`.
