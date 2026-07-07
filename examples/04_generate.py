"""Sample a new token stream from a trained model.

Trains a small model inline (so the example is self-contained) and then
generates from it with a few different sampling settings.

Run with: python examples/04_generate.py
"""

import numpy as np

from audiolm import AudioLM, LMConfig, generate
from audiolm.data.dataset import TokenDataset
from audiolm.train.trainer import TrainConfig, Trainer


def main() -> None:
    # A short periodic stream stands in for tokenized audio.
    stream = np.tile([3, 1, 4, 1, 5, 9, 2, 6], 60)
    vocab = int(stream.max()) + 1

    model = AudioLM(LMConfig(vocab_size=vocab, d_model=48, n_layers=2, n_heads=2, max_seq_len=32))
    dataset = TokenDataset(stream, block_size=16)
    Trainer(model, dataset, TrainConfig(epochs=8, lr=5e-3)).fit()

    prompt = stream[:8]
    rng = np.random.default_rng(0)
    for temperature, top_k in ((0.7, 0), (1.0, 10), (1.2, 5)):
        out = generate(
            model, prompt, max_new_tokens=16, temperature=temperature, top_k=top_k, rng=rng
        )
        tail = " ".join(str(int(x)) for x in out[len(prompt) :])
        print(f"T={temperature} top_k={top_k}: {tail}")


if __name__ == "__main__":
    main()
