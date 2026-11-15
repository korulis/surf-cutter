"""Propose the wave zone automatically, following the hand-drawing rule (README):

1. bottom corners of the pool (frame bottom, or the near pool edge if floor shows),
2. up each side to where the pool ledge meets the frame edge,
3. along the ledges back,
4. back line along the wave crest.

Sides and bottom come from a person-free background image (median of frames): the
pool (blue walls + water) against the beige deck and floor. The back line comes
from the detections: lines further back pull in the people standing in the flat
water behind the wave, so the ride count jumps; the crest is the back end of the
range of lines over which the ride count stays stable.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

SIDE_BAND = 0.25  # outer fraction of columns used to find each ledge
# The sides stay this far inside the ledges, measured at right angles to the ledge
# (fraction of frame width): people hold on to the walls, climb out and sit on them,
# and with the walls in the zone one surfer's ride chains into the next (19:00:
# 44 rides became 87). At right angles, so a wall seen face-on (Virgis, right) does
# not lose more of the wave than one seen at a slant.
INSET = 0.04


@dataclass
class Sides:
    left: tuple[float, float]  # ledge line x = a*y + b (normalised), left side
    right: tuple[float, float]
    bottom: float  # y of the near pool edge (1.0 = frame bottom)
    back_wall: float  # y of the top of the back wall (the line can't go further back)
    aspect: float = 16 / 9  # frame width / height


def background(video: str, n: int = 11, width: int = 640) -> np.ndarray:
    """Median of n frames spread over the video: people vanish, the pool stays."""
    from .video import grab_frame, probe

    d = probe(video).duration
    frames = [grab_frame(video, t, width) for t in np.linspace(d * 0.05, d * 0.95, n)]
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def blue_mask(bg: np.ndarray) -> np.ndarray:
    """Blue walls and water (hue ~90-122, coloured); the deck and floor are beige/grey."""
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = ((h >= 88) & (h <= 122) & (s >= 50) & (v >= 40)).astype(np.uint8)  # 122+: purple lights
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def pool_mask(bg: np.ndarray) -> np.ndarray:
    """The large blue patches that reach the lower half of the frame: walls and water."""
    mask = blue_mask(bg)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return np.zeros_like(mask)
    # Foam splits walls and water into separate patches: keep every large one
    # (small ones are blue boards, clothes, signs; high ones are lit walls).
    H = mask.shape[0]
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.01 * mask.size
           and stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] > H / 2]  # pool is low
    return np.isin(labels, big).astype(np.uint8)


def _fit_x_of_y(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float] | None:
    """Robust line x = a*y + b through (x, y) points; refits without outliers."""
    keep = np.ones(len(xs), bool)
    for _ in range(3):
        if keep.sum() < 5:
            return None
        a, b = np.polyfit(ys[keep], xs[keep], 1)
        err = np.abs(a * ys + b - xs)
        keep = err <= max(2.5 * np.median(err[keep]), 0.004)
    return float(a), float(b)


def edge_strength(bg: np.ndarray) -> np.ndarray:
    """Gradient magnitude, strongest over the colour channels: brightness or colour
    steps both count, whatever the lighting."""
    img = cv2.GaussianBlur(bg, (3, 3), 0).astype(np.float32)
    mag = np.zeros(img.shape[:2], np.float32)
    for c in range(3):
        gx = cv2.Sobel(img[..., c], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img[..., c], cv2.CV_32F, 0, 1, ksize=3)
        mag = np.maximum(mag, cv2.magnitude(gx, gy))
    return mag


def snap_to_edge(mag: np.ndarray, line: tuple[float, float], side: str, bottom: float,
                 reach: float = 0.06) -> tuple[float, float]:
    """Move a rough ledge line (x = a*y + b) onto the strongest straight edge near it.

    The colour guess only says roughly where the wall top is; the ledge itself is a
    sharp straight edge (coping against the wall face) under any lighting."""
    H, W = mag.shape
    a0, b0 = line
    best, best_line = -1.0, line
    ys_all = np.arange(0, int(bottom * H)) / H
    for a in a0 * np.linspace(0.8, 1.2, 21):
        for db in np.linspace(-reach, reach, int(2 * reach * W) + 1):
            b = b0 + db + (a0 - a) * 0.5  # pivot around mid-height
            xs = a * ys_all + b
            band = (xs >= 0) & (xs < SIDE_BAND) if side == "left" else (xs > 1 - SIDE_BAND) & (xs < 1)
            if band.sum() < 0.05 * H:
                continue
            px = (xs[band] * W).astype(int)
            py = (ys_all[band] * H).astype(int)
            score = float(np.median(mag[py, px]))  # median: the edge must run the whole way
            if score > best:
                best, best_line = score, (float(a), float(b))
    return best_line


def find_sides(bg: np.ndarray) -> Sides | None:
    """Ledge lines, near edge and back-wall top from the background image."""
    mask = pool_mask(bg)
    H, W = mask.shape
    if mask.sum() < 0.1 * H * W:
        return None
    tops = np.array([np.argmax(mask[:, x]) if mask[:, x].any() else -1 for x in range(W)])
    # Sunlight can wash out the top of a wall to a pale grey-blue (Virgis, right wall):
    # carry each column's wall top on up through faintly blue pixels to the beige deck.
    hsv = cv2.cvtColor(cv2.GaussianBlur(bg, (5, 5), 0), cv2.COLOR_BGR2HSV)
    faint = (hsv[..., 0] >= 95) & (hsv[..., 0] <= 128) & (hsv[..., 1] >= 12)
    for x in range(W):
        y = tops[x]
        while y > 0 and faint[y - 1, x]:
            y -= 1
        tops[x] = y
    # Near edge: the lowest row that is still mostly pool, scanning up from the bottom.
    frac = mask.mean(axis=1)
    bottom = H
    for y in range(H - 1, H // 2, -1):
        if frac[y] >= 0.6:
            bottom = y + 1
            break
    lines = []
    for cols in (range(0, int(W * SIDE_BAND)), range(W - 1, int(W * (1 - SIDE_BAND)), -1)):
        xs = np.array([x for x in cols if 0 <= tops[x] < bottom - 2], float)
        ys = np.array([tops[int(x)] for x in xs], float)
        fit = _fit_x_of_y(xs / W, ys / H) if len(xs) else None
        if fit is None:
            return None
        lines.append(fit)
    mag = edge_strength(bg)
    lines = [snap_to_edge(mag, lines[0], "left", bottom / H),
             snap_to_edge(mag, lines[1], "right", bottom / H)]
    # Back wall: top of the blue in the middle columns (the back wall is blue too).
    blue = blue_mask(bg)[:, int(W * 0.4):int(W * 0.6)]
    tops_mid = [int(np.argmax(c)) for c in blue.T if c[:bottom].any()]
    back_wall = float(np.median(tops_mid)) / H if tops_mid else 0.0
    # The ledges must still be apart there, or the zone folds over.
    (al, bl), (ar, br) = lines
    while back_wall < 1 and (ar * back_wall + br) - (al * back_wall + bl) < 0.25:
        back_wall += 0.01
    return Sides((al, bl), (ar, br), min(1.0, bottom / H), back_wall, W / H)


def inset(sides: Sides, d: float = INSET) -> Sides:
    """The sides moved inwards from the ledges by d (fraction of frame width),
    measured at right angles to each ledge."""
    def shift(a):  # horizontal shift that moves the line x = a*y + b by d at right angles
        k = a * sides.aspect  # slope in pixels (dx/dy)
        return d * float(np.hypot(1.0, k))
    (al, bl), (ar, br) = sides.left, sides.right
    return replace(sides, left=(al, bl + shift(al)), right=(ar, br - shift(ar)))


def polygon(sides: Sides, back: float) -> list[list[float]]:
    """Zone polygon: near edge, up the frame edges to the ledges, along them to the back line."""
    (al, bl), (ar, br) = sides.left, sides.right
    xl = lambda y: al * y + bl
    xr = lambda y: ar * y + br
    yb = sides.bottom
    pts = [[min(max(xl(back), 0.0), 1.0), back], [min(max(xr(back), 0.0), 1.0), back]]
    # Right side: down the ledge until it leaves the frame, then down the frame edge.
    if xr(yb) > 1.0 and ar != 0:
        pts.append([1.0, (1.0 - br) / ar])
    pts.append([min(xr(yb), 1.0), yb])
    if xl(yb) < 0.0 and al != 0:
        pts.append([max(xl(yb), 0.0), yb])
        pts.append([0.0, -bl / al])
    else:
        pts.append([xl(yb), yb])
    return [[round(x, 4), round(y, 4)] for x, y in pts]


def ride_counts(detections: list, sides: Sides, backs, duration: float, ride_cfg,
                det_cfg, aspect: float) -> list[int]:
    from .rides import find_rides, foot_point, point_in_polygon

    # Every zone in the sweep lies inside the one with the furthest-back line.
    outer = polygon(sides, min(backs))
    dets = [d for d in detections if point_in_polygon(*foot_point(d[2:6]), outer)]
    return [len(find_rides(dets, polygon(sides, b), duration, ride_cfg,
                           det_cfg.min_box_height, aspect, det_cfg.max_box_height,
                           det_cfg.max_box_bottom))
            for b in backs]


def crest_line(backs: list[float], counts: list[int], look: int = 3, flat: float = 0.05,
               peak_within: int = 15) -> float:
    """Where the ride count levels off, coming from the back of the pool.

    Behind the wave the count is inflated by people standing in the flat water; it
    falls steeply as the line moves forward to the crest, then levels off. Start at
    the highest count near the back and take the first line from which the count
    falls by less than `flat` over the next `look` lines. `backs` go from the back
    of the pool towards the camera."""
    if not counts:
        raise ValueError("no lines")
    peak = int(np.argmax(counts[:peak_within]))
    for i in range(peak, len(counts) - look):
        if counts[i] - counts[i + look] < flat * max(counts[i], 1):
            if i > peak or counts[i] == 0:
                return backs[i]
    return backs[-1]


def guess_back(sides: Sides) -> float:
    """Back line without detections: the crest sat 0.09-0.13 in front of the back
    wall on all five measured sessions."""
    return min(sides.back_wall + 0.12, sides.bottom - 0.1)


def auto_zone(video: str, detections: list | None, duration: float, ride_cfg, det_cfg,
              aspect: float) -> tuple[list, str]:
    """The zone to use for a video, and a line saying how it was found."""
    from .config import DEFAULT_ZONE

    bg = background(video)
    zone, sides, backs, counts = propose(bg, detections, duration, ride_cfg, det_cfg, aspect)
    if sides is None:
        return [list(p) for p in DEFAULT_ZONE], ("Auto zone: couldn't find the pool walls; "
                                                 "using the default zone. Draw one with `surfcut zone`.")
    if zone is None:
        back = guess_back(sides)
        return polygon(inset(sides), back), (f"Auto zone: back line guessed at {back:.2f} "
                                             "(run `surfcut run` first to place it on the wave crest).")
    return zone, f"Auto zone: back line on the wave crest at {zone[0][1]:.2f}."


def propose(bg: np.ndarray, detections: list | None, duration: float, ride_cfg, det_cfg,
            aspect: float, step: float = 0.01, span: float = 0.4, margin: float = 0.0):
    """(zone, sides, backs, counts); zone is None when the pool can't be found."""
    sides = find_sides(bg)
    if sides is None:
        return None, None, [], []
    if not detections:
        return None, sides, [], []
    start = sides.back_wall + step
    backs = [round(b, 3) for b in np.arange(start, min(start + span, sides.bottom - 0.1), step)]
    counts = ride_counts(detections, sides, backs, duration, ride_cfg, det_cfg, aspect)
    back = min(crest_line(backs, counts) + margin, sides.bottom - 0.1)
    # The back line is found with the full ledge-to-ledge width (the people standing
    # behind the wave show up best there); the zone itself keeps off the walls.
    return polygon(inset(sides), back), sides, backs, counts
