# Examples

Small, runnable scripts that exercise the toolkit end to end. They synthesize
their own audio so nothing external is required — just run them with Python:

```bash
python examples/01_tokenize_audio.py
python examples/02_train_bpe.py
python examples/03_train_lm.py
python examples/04_generate.py
```

| Script | What it shows |
| --- | --- |
| `01_tokenize_audio.py` | Fit a tokenizer, encode audio, and measure round-trip error at different bitrates. |
| `02_train_bpe.py` | Learn acoustic BPE merges and see how much the token stream shrinks. |
| `03_train_lm.py` | Train the decoder-only language model on tokenized audio. |
| `04_generate.py` | Sample a new token stream from a trained model. |
