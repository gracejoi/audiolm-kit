"""Learn acoustic BPE merges and report how much the token stream shrinks.

Run with: python examples/02_train_bpe.py
"""

import numpy as np

from audiolm import AudioTokenizer, TokenizerConfig
from audiolm.tokenizer.bpe import AcousticBPE, flatten_codes


def main() -> None:
    sr = 16000
    t = np.arange(sr) / sr
    audio = 0.5 * np.sin(2 * np.pi * 180 * t) + 0.3 * np.sin(2 * np.pi * 360 * t)

    config = TokenizerConfig(sample_rate=sr, num_quantizers=4, codebook_size=128)
    tokenizer = AudioTokenizer(config).fit(audio)
    codes = tokenizer.encode(audio)

    symbols = flatten_codes(codes, config.codebook_size)
    print(f"flattened stream length: {len(symbols)}")

    for num_merges in (100, 300, 600):
        bpe = AcousticBPE(config.num_quantizers, config.codebook_size)
        bpe.train([symbols], num_merges=num_merges)
        encoded = bpe.encode(symbols)
        ratio = len(symbols) / len(encoded)
        assert bpe.decode(encoded) == symbols  # exact round-trip
        print(
            f"{num_merges:4d} merges -> {len(encoded):4d} tokens "
            f"({ratio:.2f}x shorter), vocab {bpe.vocab_size}"
        )


if __name__ == "__main__":
    main()
