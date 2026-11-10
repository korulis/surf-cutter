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


def ride_at(rides: list[Ride], t: float) -> Ride | None:
    """The ride whose clip contains time t; if clips overlap, the one closest to t."""
    hits = [r for r in rides if r.clip_start <= t <= r.clip_end]
    return min(hits, key=lambda r: max(r.start - t, 0.0, t - r.end), default=None)


def seed_rides(rides: list[Ride], people: dict) -> dict[int, str]:
    """Map ride id -> person name for the example times in `people`."""
    from .cut import parse_time

    seeds: dict[int, str] = {}
    for name, times in people.items():
        if not isinstance(times, (list, tuple)):
            times = [times]
        for value in times:
            ride = ride_at(rides, parse_time(str(value)))
            if ride is None:
                raise ValueError(f"surfers.people.{name}: no ride at {value}")
            if seeds.get(ride.id, name) != name:
                raise ValueError(f"surfers.people: ride {ride.id} (at {value}) is given to "
                                 f"both {seeds[ride.id]} and {name}")
            seeds[ride.id] = name
    return seeds


def assign_by_examples(feats: np.ndarray, rides: list[Ride], seeds: dict[int, str]) -> list[str]:
    """Grow groups out from the example rides.

    Repeatedly take the unnamed ride closest to any named ride and give it that
    ride's name. Unlike matching against the examples only, this lets odd rides
    (lying on the board, half hidden in spray) chain onto similar ones.
    """
    names: list[str | None] = [seeds.get(r.id) for r in rides]
    dist = np.linalg.norm(feats[:, None, :] - feats[None, :, :], axis=2)
    # best[i] = (distance, index) of the closest named ride to unnamed ride i
    named = [i for i, n in enumerate(names) if n is not None]
    best_d = dist[:, named].min(axis=1)
    best_j = np.array(named)[dist[:, named].argmin(axis=1)]
    for i in named:
        best_d[i] = np.inf
    for _ in range(len(rides) - len(named)):
        i = int(np.argmin(best_d))
        names[i] = names[best_j[i]]
        best_d[i] = np.inf
        closer = (dist[:, i] < best_d) & np.array([n is None for n in names])
        best_d[closer] = dist[closer, i]
        best_j[closer] = i
    return names


def assign_surfers(rides: list[Ride], sigs: np.ndarray, count: int,
                   people: dict | None = None) -> None:
    feats = np.array([ride_signature(r, sigs) for r in rides])
    if people:
        for ride, name in zip(rides, assign_by_examples(feats, rides, seed_rides(rides, people))):
            ride.surfer = name
        return
    for ride, lab in zip(rides, cluster(feats, count)):
        ride.surfer = f"surfer_{lab + 1}"
