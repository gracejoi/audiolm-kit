"""Acoustic BPE over flattened RVQ codes.

A residual quantizer emits ``num_quantizers`` codes per audio frame. Modeling
that 2-D grid directly needs a custom architecture; instead we *flatten* it into
one long sequence of integer symbols (interleaving quantizer levels) and then
learn byte-pair-encoding merges over that stream. Frequent acoustic n-grams
collapse into single tokens, which shortens the sequence a language model has to
predict — often by 2-4x — while staying a plain 1-D token stream.

The flattening assigns each ``(level, code)`` pair a unique base symbol so the
decoder can recover which quantizer a symbol came from:

    symbol = level * codebook_size + code
"""

from __future__ import annotations

from collections import Counter

import numpy as np


def flatten_codes(codes: np.ndarray, codebook_size: int) -> list[int]:
    """Flatten ``(num_quantizers, num_frames)`` codes into a 1-D symbol list.

    Symbols are emitted frame by frame, all quantizer levels of frame ``t``
    before frame ``t + 1``, with each level offset into its own value range.
    """
    codes = np.asarray(codes)
    num_q, num_frames = codes.shape
    offsets = (np.arange(num_q) * codebook_size)[:, None]
    shifted = codes + offsets
    # Column-major flatten: frame-by-frame, level within frame.
    return shifted.T.reshape(-1).tolist()


def unflatten_codes(symbols: list[int], num_quantizers: int, codebook_size: int) -> np.ndarray:
    """Inverse of :func:`flatten_codes`.

    Trailing symbols that do not complete a frame are dropped, mirroring how a
    generated stream may stop mid-frame.
    """
    usable = (len(symbols) // num_quantizers) * num_quantizers
    arr = np.asarray(symbols[:usable], dtype=np.int64).reshape(-1, num_quantizers).T
    offsets = (np.arange(num_quantizers) * codebook_size)[:, None]
    return arr - offsets


def count_pairs(sequences: list[list[int]]) -> Counter[tuple[int, int]]:
    """Count adjacent symbol pairs across every sequence."""
    pairs: Counter[tuple[int, int]] = Counter()
    for seq in sequences:
        for a, b in zip(seq[:-1], seq[1:], strict=False):
            pairs[(a, b)] += 1
    return pairs


def _merge_sequence(seq: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair`` in ``seq``."""
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i < n - 1 and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


class AcousticBPE:
    """Byte-pair encoding over a flattened acoustic code stream.

    The base vocabulary is ``num_quantizers * codebook_size`` symbols; learned
    merges are assigned ids above that range. Serialize with :meth:`state_dict`.
    """

    def __init__(self, num_quantizers: int, codebook_size: int):
        self.num_quantizers = num_quantizers
        self.codebook_size = codebook_size
        self.base_vocab = num_quantizers * codebook_size
        # Ordered list of learned merges; index gives the new token's offset.
        self.merges: list[tuple[int, int]] = []
        # Expansion of each merged token back into base symbols, for decoding.
        self._expansions: dict[int, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return self.base_vocab + len(self.merges)

    def train(self, sequences: list[list[int]], num_merges: int) -> AcousticBPE:
        """Learn up to ``num_merges`` merges greedily by pair frequency."""
        working = [list(seq) for seq in sequences]
        for _ in range(num_merges):
            pairs = count_pairs(working)
            if not pairs:
                break
            (best, freq) = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
            if freq < 2:
                break
            new_id = self.base_vocab + len(self.merges)
            self.merges.append(best)
            self._expansions[new_id] = self._expand(best[0]) + self._expand(best[1])
            working = [_merge_sequence(seq, best, new_id) for seq in working]
        return self

    def _expand(self, token: int) -> list[int]:
        return self._expansions[token] if token >= self.base_vocab else [token]

    def encode(self, symbols: list[int]) -> list[int]:
        """Apply the learned merges to a base-symbol sequence, in order."""
        seq = list(symbols)
        for offset, pair in enumerate(self.merges):
            seq = _merge_sequence(seq, pair, self.base_vocab + offset)
        return seq

    def decode(self, tokens: list[int]) -> list[int]:
        """Expand merged tokens back into the base-symbol sequence."""
        out: list[int] = []
        for token in tokens:
            out.extend(self._expand(token))
        return out

    def state_dict(self) -> dict[str, object]:
        """Return a JSON-serializable description of the learned merges."""
        return {
            "num_quantizers": self.num_quantizers,
            "codebook_size": self.codebook_size,
            "merges": [list(pair) for pair in self.merges],
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> AcousticBPE:
        bpe = cls(int(state["num_quantizers"]), int(state["codebook_size"]))  # type: ignore[arg-type]
        for a, b in state["merges"]:  # type: ignore[union-attr]
            new_id = bpe.base_vocab + len(bpe.merges)
            bpe.merges.append((a, b))
            bpe._expansions[new_id] = bpe._expand(a) + bpe._expand(b)
        return bpe
