# Usage guide

This walks through the full pipeline with the Python API. Every step is also
available from the `audiolm` command-line tool.

## 1. Load or synthesize audio

WAV I/O lives in `audiolm.io.wav` and works on 16-bit PCM files. Samples are
float64 in `[-1, 1]`.

```python
import numpy as np
from audiolm.io.wav import read_wav, write_wav

audio, sample_rate = read_wav("speech.wav")
if audio.ndim > 1:
    audio = audio.mean(axis=0)  # downmix to mono
```

## 2. Fit a tokenizer

The tokenizer's codebooks are fit from the audio you give it. For a real corpus
you would fit once on a representative sample and reuse it.

```python
from audiolm import AudioTokenizer, TokenizerConfig

config = TokenizerConfig(
    sample_rate=sample_rate,
    frame_length=256,
    hop_length=128,
    num_quantizers=8,
    codebook_size=256,
)
tokenizer = AudioTokenizer(config).fit(audio)
codes = tokenizer.encode(audio)   # (num_quantizers, num_frames)
```

### Variable bitrate

Decoding with fewer quantizers trades quality for size without re-encoding:

```python
full = tokenizer.decode(codes)                     # all 8 stages
coarse = tokenizer.decode(codes, num_quantizers=3) # first 3 stages
print(tokenizer.bitrate(3), "bits/sec at depth 3")
```

## 3. Compress with acoustic BPE (optional)

```python
from audiolm.tokenizer.bpe import AcousticBPE, flatten_codes

symbols = flatten_codes(codes, config.codebook_size)
bpe = AcousticBPE(config.num_quantizers, config.codebook_size)
bpe.train([symbols], num_merges=500)
tokens = bpe.encode(symbols)   # shorter than symbols
```

## 4. Train the language model

```python
from audiolm import AudioLM, LMConfig
from audiolm.data.dataset import TokenDataset
from audiolm.train.trainer import Trainer, TrainConfig

stream = np.array(flatten_codes(codes, config.codebook_size))
model = AudioLM(LMConfig(vocab_size=int(stream.max()) + 1, d_model=128, n_layers=4))
dataset = TokenDataset(stream, block_size=64)

history = Trainer(model, dataset, TrainConfig(epochs=10, lr=3e-3)).fit()
print("final loss", history[-1])
```

## 5. Generate

```python
from audiolm import generate

new_tokens = generate(
    model,
    prompt=stream[:16],
    max_new_tokens=256,
    temperature=0.9,
    top_k=40,
)
```

## 6. Save and load

```python
from audiolm.utils.serialize import save_module, load_module, load_metadata

save_module("model.npz", model, metadata=model.config.to_dict())
# ... later ...
cfg = LMConfig.from_dict(load_metadata("model.npz"))
restored = AudioLM(cfg)
load_module("model.npz", restored)

tokenizer.save("tokenizer.npz")
same = AudioTokenizer.load("tokenizer.npz")
```
