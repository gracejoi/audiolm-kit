import numpy as np

from audiolm.quant.kmeans import kmeans, kmeans_plusplus


def _inertia(data, centroids, assignments):
    return sum(
        float(np.sum((data[assignments == j] - centroids[j]) ** 2))
        for j in range(centroids.shape[0])
    )


def test_kmeans_recovers_separated_blobs():
    rng = np.random.default_rng(0)
    a = rng.normal(loc=[-5, -5], scale=0.2, size=(50, 2))
    b = rng.normal(loc=[5, 5], scale=0.2, size=(50, 2))
    data = np.vstack([a, b])
    centroids, assignments = kmeans(data, k=2, rng=np.random.default_rng(1))
    # Every point in a blob should share a label.
    assert len(set(assignments[:50].tolist())) == 1
    assert len(set(assignments[50:].tolist())) == 1


def test_kmeans_beats_random_seeding_inertia():
    rng = np.random.default_rng(2)
    data = rng.standard_normal((200, 8))
    centroids, assignments = kmeans(data, k=8, rng=np.random.default_rng(3))
    fitted = _inertia(data, centroids, assignments)
    # A single random-centroid assignment should not do better than the fit.
    seed = kmeans_plusplus(data, 8, np.random.default_rng(4))
    from audiolm.quant.kmeans import _assign

    random_assign = _assign(data, seed)
    baseline = _inertia(data, seed, random_assign)
    assert fitted <= baseline


def test_kmeans_rejects_too_many_clusters():
    import pytest

    with pytest.raises(ValueError):
        kmeans(np.zeros((3, 2)), k=5)
