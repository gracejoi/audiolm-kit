import numpy as np

from audiolm.dsp.framing import frame_signal, overlap_add


def test_frame_count_and_shape():
    x = np.arange(100, dtype=np.float64)
    frames = frame_signal(x, frame_length=10, hop_length=5, pad=False)
    assert frames.shape == (19, 10)
    assert np.array_equal(frames[0], np.arange(10))
    assert np.array_equal(frames[1], np.arange(5, 15))


def test_short_signal_without_pad_is_empty():
    frames = frame_signal(np.arange(4, dtype=np.float64), 8, 2, pad=False)
    assert frames.shape == (0, 8)


def test_overlap_add_inverts_non_overlapping_frames():
    x = np.arange(40, dtype=np.float64)
    frames = frame_signal(x, frame_length=8, hop_length=8, pad=False)
    y = overlap_add(frames, hop_length=8)
    assert np.array_equal(x, y)


def test_overlap_add_sums_overlaps():
    frames = np.ones((3, 4))
    y = overlap_add(frames, hop_length=2)
    # Positions covered by two frames sum to 2.
    assert y.tolist() == [1, 1, 2, 2, 2, 2, 1, 1]
