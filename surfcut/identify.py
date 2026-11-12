"""Group rides by surfer.

Each ride gets a feature vector: by default the median re-ID embedding of its boxes
(clothing colour as a fallback). The surfers are the groups with at least
`min_rides` rides; every ride then goes to the most similar surfer, or to
"unsorted" when it is far from all of them (stray people, camera setup, guests).
"""

from __future__ import annotations

import numpy as np

from .config import SurferConfig
from .rides import Ride

UNSORTED = "unsorted"


def ride_signature(ride: Ride, sigs: np.ndarray) -> np.ndarray:
    rows = sigs[[idx for _, _, idx in ride.samples]].astype(np.float32)
    rows = rows[rows.sum(axis=1) > 0]  # skip boxes without a signature
    if len(rows) == 0:
        return np.zeros(sigs.shape[1], np.float32)
    # Median is robust to the odd frame where spray or another person is in the box.
    return np.sqrt(np.median(rows, axis=0))  # Hellinger-style embedding


def ride_embedding(ride: Ride, reid: np.ndarray) -> np.ndarray:
    """Median re-ID embedding of the ride's boxes, renormalised."""
    rows = reid[[idx for _, _, idx in ride.samples]].astype(np.float32)
    rows = rows[np.abs(rows).sum(axis=1) > 0]
    if len(rows) == 0:
        return np.zeros(reid.shape[1], np.float32)
    v = np.median(rows, axis=0)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def ride_features(rides: list[Ride], sigs: np.ndarray, reid: np.ndarray | None,
                  feature: str = "reid") -> np.ndarray:
    if feature == "reid" and reid is not None:
        return np.array([ride_embedding(r, reid) for r in rides])
    return np.array([ride_signature(r, sigs) for r in rides])


def _renumber(labels: np.ndarray) -> np.ndarray:
    """Number groups by first appearance; -1 (unsorted) stays -1."""
    order: dict[int, int] = {}
    for lab in labels:
        if lab >= 0:
            order.setdefault(int(lab), len(order))
    return np.array([order.get(int(l), -1) for l in labels])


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
    return _renumber(model.fit_predict(feats))


def nearest_group(dist: np.ndarray, labels: np.ndarray, k: int = 3
                  ) -> tuple[np.ndarray, np.ndarray]:
    """For each ride: the group whose k most similar rides (not itself) are closest,
    and that mean distance. `labels` marks group members (-1 = not a member)."""
    groups = sorted(set(labels[labels >= 0].tolist()))
    best = np.full(len(dist), -1)
    score = np.full(len(dist), np.inf)
    for g in groups:
        for i in range(len(dist)):
            d = dist[i, (labels == g) & (np.arange(len(dist)) != i)]
            if len(d) == 0:
                continue
            m = float(np.sort(d)[:k].mean())
            if m < score[i]:
                best[i], score[i] = g, m
    return best, score


def find_surfers(feats: np.ndarray, count: int, min_rides: int, extra_groups: int
                 ) -> np.ndarray:
    """Labels for rides that clearly belong to a surfer; -1 for the rest.

    Looks for count + extra_groups groups, keeps those with at least min_rides
    rides, then regroups those rides into (at most) count surfers, so one surfer
    split in two by the extra groups is joined again.
    """
    n = len(feats)
    big_enough = lambda labels: [g for g in set(labels.tolist()) if (labels == g).sum() >= min_rides]
    first = cluster(feats, count + extra_groups if count > 0 else 0)
    big = big_enough(first)
    if not big:  # too few rides to find established surfers: plain grouping
        return cluster(feats, count)
    keep = np.isin(first, big)
    labels = np.full(n, -1)
    labels[keep] = cluster(feats[keep], min(count, len(big)) if count > 0 else len(big))
    return labels


def group_rides(feats: np.ndarray, count: int, min_rides: int = 5, extra_groups: int = 2,
                junk_distance: float = 4.3) -> np.ndarray:
    """A 0-based surfer label per ride, -1 = unsorted."""
    n = len(feats)
    if n <= 1:
        return np.zeros(n, dtype=int)
    surfers = find_surfers(feats, count, min_rides, extra_groups)
    dist = np.linalg.norm(feats[:, None, :] - feats[None, :, :], axis=2)
    best, score = nearest_group(dist, surfers)
    return _renumber(np.where(too_far(score, junk_distance), -1, best))


def too_far(score: np.ndarray, junk_distance: float) -> np.ndarray:
    """Rides whose distance to their surfer is junk_distance x the typical one."""
    finite = score[np.isfinite(score)]
    typical = float(np.median(finite)) if len(finite) else 0.0
    if typical <= 0 or junk_distance <= 0:
        return ~np.isfinite(score)
    return score > junk_distance * typical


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


def assign_surfers(rides: list[Ride], sigs: np.ndarray, cfg: SurferConfig,
                   reid: np.ndarray | None = None) -> None:
    """Set ride.surfer: surfer_N (or the configured names), or "unsorted"."""
    if not rides:
        return
    feats = ride_features(rides, sigs, reid, cfg.feature)
    if cfg.people:
        seeds = seed_rides(rides, cfg.people)
        names = assign_by_examples(feats, rides, seeds)
        labels = np.array([sorted(set(names)).index(n) for n in names])
        dist = np.linalg.norm(feats[:, None, :] - feats[None, :, :], axis=2)
        _, score = nearest_group(dist, labels)
        far = too_far(score, cfg.junk_distance)
        for i, (ride, name) in enumerate(zip(rides, names)):
            ride.surfer = UNSORTED if far[i] and ride.id not in seeds else name
        return
    labels = group_rides(feats, cfg.count, cfg.min_rides, cfg.extra_groups, cfg.junk_distance)
    for ride, lab in zip(rides, labels):
        ride.surfer = UNSORTED if lab < 0 else f"surfer_{lab + 1}"
