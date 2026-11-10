"""Group rides by surfer using the clothing-colour signatures computed at detection time."""

from __future__ import annotations

import numpy as np

from .rides import Ride


def ride_signature(ride: Ride, sigs: np.ndarray) -> np.ndarray:
    rows = sigs[[idx for _, _, idx in ride.samples]].astype(np.float32)
    rows = rows[rows.sum(axis=1) > 0]  # skip boxes without a signature
    if len(rows) == 0:
        return np.zeros(sigs.shape[1], np.float32)
    # Median is robust to the odd frame where spray or another person is in the box.
    return np.sqrt(np.median(rows, axis=0))  # Hellinger-style embedding


def cluster(feats: np.ndarray, count: int) -> np.ndarray:
    """Return a 0-based cluster label per ride; surfer numbering follows first appearance."""
    from sklearn.cluster import AgglomerativeClustering

    n = len(feats)
    if n == 0:
        return np.array([], dtype=int)
    if n == 1:
        return np.zeros(1, dtype=int)
    if count and count > 0:
        # Ward keeps groups compact; average linkage let one odd ride (lying on the
        # board, a hand over the lens) take a whole group and merged real surfers.
        model = AgglomerativeClustering(n_clusters=min(count, n), linkage="ward")
    else:
        model = AgglomerativeClustering(n_clusters=None, distance_threshold=0.6,
                                        linkage="average")
    labels = model.fit_predict(feats)
    order: dict[int, int] = {}
    for lab in labels:
        order.setdefault(int(lab), len(order))
    return np.array([order[int(l)] for l in labels])


def assign_surfers(rides: list[Ride], sigs: np.ndarray, count: int) -> None:
    feats = np.array([ride_signature(r, sigs) for r in rides])
    for ride, lab in zip(rides, cluster(feats, count)):
        ride.surfer = f"surfer_{lab + 1}"
