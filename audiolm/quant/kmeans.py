"""Lloyd's k-means for codebook initialization.

The residual quantizer needs sensible starting centroids; random data points
work but k-means gives a much lower initial reconstruction error, which matters
because the quantizer here is not trained further by gradient descent.
"""

from __future__ import annotations

import numpy as np


def _assign(data: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    # ||x - c||^2 = ||x||^2 - 2 x·c + ||c||^2; the ||x||^2 term is constant per
    # row so we can drop it when taking the argmin.
    cross = data @ centroids.T
    cnorm = np.sum(centroids**2, axis=1)
    return np.argmin(cnorm - 2.0 * cross, axis=1)


def kmeans_plusplus(data: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Pick ``k`` initial centroids with the k-means++ strategy.

    Seeding proportional to squared distance spreads the initial centroids out
    and reliably beats uniform sampling on skewed audio-feature distributions.
    """
    n = data.shape[0]
    first = rng.integers(n)
    centroids = [data[first]]
    closest_sq = np.sum((data - centroids[0]) ** 2, axis=1)

    for _ in range(1, k):
        total = float(closest_sq.sum())
        if total <= 0.0:
            # All remaining points coincide with a chosen centroid.
            extra = rng.choice(n, size=1)[0]
            centroids.append(data[extra])
            continue
        probs = closest_sq / total
        chosen = rng.choice(n, p=probs)
        centroids.append(data[chosen])
        dist_sq = np.sum((data - data[chosen]) ** 2, axis=1)
        closest_sq = np.minimum(closest_sq, dist_sq)

    return np.stack(centroids)


def kmeans(
    data: np.ndarray,
    k: int,
    *,
    n_iter: int = 50,
    tol: float = 1e-6,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster ``data`` into ``k`` centroids.

    Returns ``(centroids, assignments)`` where ``centroids`` has shape
    ``(k, dim)`` and ``assignments`` maps each row of ``data`` to a centroid.
    """
    rng = rng or np.random.default_rng()
    n = data.shape[0]
    if k > n:
        raise ValueError(f"cannot fit {k} clusters to {n} points")

    centroids = kmeans_plusplus(data, k, rng)

    prev_inertia = np.inf
    assignments = np.zeros(n, dtype=np.int64)
    for _ in range(n_iter):
        assignments = _assign(data, centroids)
        inertia = 0.0
        for j in range(k):
            members = data[assignments == j]
            if members.shape[0] > 0:
                centroids[j] = members.mean(axis=0)
                inertia += float(np.sum((members - centroids[j]) ** 2))
        if abs(prev_inertia - inertia) <= tol * max(prev_inertia, 1.0):
            break
        prev_inertia = inertia

    return centroids, assignments
