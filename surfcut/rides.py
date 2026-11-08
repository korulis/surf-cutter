"""Turn per-frame person detections into ride intervals. Pure logic, no I/O."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

from .config import RideConfig

# A sample is (t, (x1, y1, x2, y2)) with normalised coordinates.
Sample = tuple[float, tuple[float, float, float, float]]


@dataclass
class Ride:
    start: float  # first time the surfer is seen in the zone
    end: float  # last time the surfer is seen in the zone
    samples: list[Sample] = field(default_factory=list)
    track_ids: list[int] = field(default_factory=list)
    clip_start: float = 0.0
    clip_end: float = 0.0
    id: int = 0
    surfer: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start


def point_in_polygon(x: float, y: float, poly: list) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xi:
                inside = not inside
    return inside


def foot_point(box) -> tuple[float, float]:
    x1, _, x2, y2 = box
    return (x1 + x2) / 2, y2


def _segments(samples: list[Sample], gap: float) -> list[list[Sample]]:
    """Split one track's in-zone samples wherever there is a gap longer than `gap`."""
    segs: list[list[Sample]] = []
    for s in sorted(samples):
        if segs and s[0] - segs[-1][-1][0] <= gap:
            segs[-1].append(s)
        else:
            segs.append([s])
    return segs


def find_rides(detections: list, zone: list, duration: float, cfg: RideConfig,
               min_box_height: float = 0.0, aspect: float = 16 / 9) -> list[Ride]:
    """detections: iterable of [t, track_id, x1, y1, x2, y2, conf] (normalised boxes).

    aspect: frame width / height, so stitch distances are measured in consistent units.
    """
    by_track: dict[int, list[Sample]] = defaultdict(list)
    for t, tid, x1, y1, x2, y2, *_ in detections:
        if y2 - y1 < min_box_height:
            continue
        fx, fy = foot_point((x1, y1, x2, y2))
        if point_in_polygon(fx, fy, zone):
            by_track[int(tid)].append((float(t), (x1, y1, x2, y2)))

    segs = []
    for tid, samples in by_track.items():
        for seg in _segments(samples, cfg.gap_merge):
            segs.append((tid, seg))
    segs.sort(key=lambda s: s[1][0][0])

    def dist(a: Sample, b: Sample) -> float:
        ax, ay = foot_point(a[1])
        bx, by = foot_point(b[1])
        return math.hypot(ax - bx, (ay - by) / aspect)

    # Stitch fragments: the tracker often loses a surfer in spray and gives them a
    # new id. Attach a fragment to the ride that ended most recently (within
    # gap_merge) close to where the fragment starts, as long as that ride is not
    # still active at the same time (two people at once means two rides).
    rides: list[Ride] = []
    for tid, seg in segs:
        first = seg[0]
        best, best_d = None, None
        for r in rides:
            gap = first[0] - r.end
            if gap < -1e-6 or gap > cfg.gap_merge:
                continue
            d = dist(r.samples[-1], first)
            if d <= cfg.stitch_distance and (best_d is None or d < best_d):
                best, best_d = r, d
        if best is not None:
            best.samples.extend(seg)
            best.end = seg[-1][0]
            if tid not in best.track_ids:
                best.track_ids.append(tid)
        else:
            rides.append(Ride(start=first[0], end=seg[-1][0], samples=list(seg),
                              track_ids=[tid]))

    rides = [r for r in rides if r.duration >= cfg.min_duration]
    rides.sort(key=lambda r: r.start)
    for i, r in enumerate(rides, 1):
        r.id = i
        r.clip_start = max(0.0, r.start - cfg.pre_roll)
        r.clip_end = min(duration, r.end + cfg.post_roll)
    return rides
