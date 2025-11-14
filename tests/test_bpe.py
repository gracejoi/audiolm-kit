import numpy as np

from audiolm.tokenizer.bpe import (
    AcousticBPE,
    count_pairs,
    flatten_codes,
    unflatten_codes,
)


def test_flatten_unflatten_roundtrip():
    codes = np.array([[0, 1, 2], [3, 2, 1]])
    symbols = flatten_codes(codes, codebook_size=4)
    # Level 1 codes are offset by codebook_size.
    assert symbols == [0, 3 + 4, 1, 2 + 4, 2, 1 + 4]
    back = unflatten_codes(symbols, num_quantizers=2, codebook_size=4)
    assert np.array_equal(back, codes)


def test_count_pairs_counts_adjacent():
    pairs = count_pairs([[1, 2, 1, 2, 3]])
    assert pairs[(1, 2)] == 2
    assert pairs[(2, 1)] == 1


def test_bpe_shortens_repetitive_stream():
    seq = [1, 2, 3] * 20
    bpe = AcousticBPE(num_quantizers=1, codebook_size=8).train([seq], num_merges=10)
    encoded = bpe.encode(seq)
    assert len(encoded) < len(seq)
    assert bpe.vocab_size > bpe.base_vocab


def test_bpe_encode_decode_roundtrip():
    rng = np.random.default_rng(0)
    seqs = [rng.integers(0, 8, size=60).tolist() for _ in range(5)]
    bpe = AcousticBPE(num_quantizers=1, codebook_size=8).train(seqs, num_merges=20)
    for seq in seqs:
        assert bpe.decode(bpe.encode(seq)) == seq


def test_state_dict_roundtrip():
    seq = [0, 1, 0, 1, 0, 1, 2]
    bpe = AcousticBPE(num_quantizers=1, codebook_size=4).train([seq], num_merges=3)
    restored = AcousticBPE.from_state_dict(bpe.state_dict())
    assert restored.encode(seq) == bpe.encode(seq)
    assert restored.vocab_size == bpe.vocab_size
