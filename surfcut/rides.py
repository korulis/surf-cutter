"""Turn per-frame person detections into ride intervals. Pure logic, no I/O."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

from .config import RideConfig

Box = tuple[float, float, float, float]


@dataclass
class Ride:
    start: float  # first time the surfer is seen in the zone
    end: float  # last time the surfer is seen in the zone
    # (t, box, detection index) for every detection assigned to this ride
    samples: list[tuple[float, Box, int]] = field(default_factory=list)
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


def find_rides(detections: list, zone: list, duration: float, cfg: RideConfig,
               min_box_height: float = 0.0, aspect: float = 16 / 9,
               max_box_height: float = 1.0, max_box_bottom: float = 1.0) -> list[Ride]:
    """detections: list of [t, _, x1, y1, x2, y2, conf] with normalised boxes.

    A person is "on the wave" when the bottom-centre of their box is inside `zone`.
    Detections are linked frame to frame by nearest foot point; a ride ends when
    nobody is linked to it for more than `gap_merge` seconds.
    aspect: frame width / height, so distances are measured in frame widths.
    """
    frames: dict[float, list[tuple[Box, int]]] = defaultdict(list)
    for idx, (t, _tid, x1, y1, x2, y2, *_) in enumerate(detections):
        if not min_box_height <= y2 - y1 <= max_box_height or y2 > max_box_bottom:
            continue
        if point_in_polygon(*foot_point((x1, y1, x2, y2)), zone):
            frames[float(t)].append(((x1, y1, x2, y2), idx))

    def dist(a: Box, b: Box) -> float:
        ax, ay = foot_point(a)
        bx, by = foot_point(b)
        return math.hypot(ax - bx, (ay - by) / aspect)

    def conf(idx: int) -> float:
        return detections[idx][6] if len(detections[idx]) > 6 else 1.0

    # Before linking, keep one box per person in each frame (most confident first):
    # - a box within duplicate_distance of a kept box is the same person;
    # - a much weaker box within one body height of a kept box is a fragment of that
    #   person (arm, board, spray). Seen from close up these are further apart than
    #   duplicate_distance.
    # Left in, either can sit nearer a ride's last position than the real box and steal
    # the link: the real box then starts a new ride, or a stale ride (a spectator seen a
    # second ago) takes over the surfer. The confidence ratio keeps a passer-by's big
    # box from wiping out a real rider next to it.
    for t, dets in frames.items():
        kept: list[tuple[Box, int]] = []
        for box, idx in sorted(dets, key=lambda d: -conf(d[1])):
            if not any(dist(k, box) <= cfg.duplicate_distance
                       or (conf(idx) < cfg.fragment_conf_ratio * conf(ki)
                           and dist(k, box) <= (k[3] - k[1]) / aspect)
                       for k, ki in kept):
                kept.append((box, idx))
        frames[t] = kept

    rides: list[Ride] = []
    active: list[Ride] = []
    for t in sorted(frames):
        active = [r for r in active if t - r.end <= cfg.gap_merge]
        # Greedy nearest-neighbour assignment of this frame's detections to active rides.
        pairs = []
        for di, (box, _) in enumerate(frames[t]):
            for ri, r in enumerate(active):
                if r.end >= t:  # already got a detection this frame
                    continue
                d = dist(r.samples[-1][1], box)
                if d <= min(cfg.max_jump + cfg.max_speed * (t - r.end), cfg.max_link_distance):
                    pairs.append((d, di, ri))
        pairs.sort()
        used_d, used_r = set(), set()
        for d, di, ri in pairs:
            if di in used_d or ri in used_r:
                continue
            used_d.add(di)
            used_r.add(ri)
            box, idx = frames[t][di]
            active[ri].samples.append((t, box, idx))
            active[ri].end = t
        for di, (box, idx) in enumerate(frames[t]):
            if di not in used_d:
                # A second box right next to someone already matched this frame is a
                # duplicate detection of the same person, not a new surfer.
                if any(r.end == t and dist(r.samples[-1][1], box) <= cfg.duplicate_distance
                       for r in active):
                    continue
                r = Ride(start=t, end=t, samples=[(t, box, idx)])
                rides.append(r)
                active.append(r)

    rides = [r for r in rides if r.duration >= cfg.min_duration]
    rides.sort(key=lambda r: r.start)
    for i, r in enumerate(rides, 1):
        r.id = i
        r.clip_start = max(0.0, r.start - cfg.pre_roll)
        r.clip_end = min(duration, r.end + cfg.post_roll)
    return rides
