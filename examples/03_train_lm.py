"""Train the decoder-only language model on tokenized audio.

Run with: python examples/03_train_lm.py
"""

import numpy as np

from audiolm import AudioLM, AudioTokenizer, LMConfig, TokenizerConfig
from audiolm.data.dataset import TokenDataset
from audiolm.tokenizer.bpe import flatten_codes
from audiolm.train.trainer import TrainConfig, Trainer
from audiolm.utils.serialize import save_module


def main() -> None:
    sr = 16000
    t = np.arange(2 * sr) / sr
    audio = 0.5 * np.sin(2 * np.pi * 200 * t) + 0.2 * np.sin(2 * np.pi * 400 * t)

    config = TokenizerConfig(sample_rate=sr, num_quantizers=4, codebook_size=64)
    tokenizer = AudioTokenizer(config).fit(audio)
    codes = tokenizer.encode(audio)
    stream = np.array(flatten_codes(codes, config.codebook_size), dtype=np.int64)

    lm_config = LMConfig(
        vocab_size=config.num_quantizers * config.codebook_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        max_seq_len=64,
    )
    model = AudioLM(lm_config)
    dataset = TokenDataset(stream, block_size=32)

    trainer = Trainer(model, dataset, TrainConfig(epochs=5, lr=3e-3, batch_size=8))
    history = trainer.fit()

    print(f"start loss {history[0]:.3f} -> final loss {history[-1]:.3f}")
    save_module("audiolm_example.npz", model, metadata=lm_config.to_dict())
    print("saved model to audiolm_example.npz")


if __name__ == "__main__":
    main()
