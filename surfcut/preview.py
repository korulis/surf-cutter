"""Contact sheets for quick human review."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .rides import Ride
from .video import grab_frame


def fmt_time(t: float) -> str:
    m, s = divmod(int(t), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _label(img: np.ndarray, text: str) -> None:
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                cv2.LINE_AA)


def _grid(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = tile
    return sheet


def draw_zone(frame: np.ndarray, zone: list, color=(0, 255, 255)) -> np.ndarray:
    H, W = frame.shape[:2]
    pts = np.array([[int(x * W), int(y * H)] for x, y in zone], np.int32)
    out = frame.copy()
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, 0.25, out, 0.75, 0, out)
    cv2.polylines(out, [pts], True, color, 2, cv2.LINE_AA)
    return out


def rides_preview(video: str, rides: list[Ride], path: Path, width: int = 320) -> None:
    """One tile per ride: the frame at the ride's midpoint with the surfer boxed."""
    if not rides:
        return
    tiles = []
    for r in rides:
        t, box = r.samples[len(r.samples) // 2]
        img = grab_frame(video, t, width)
        H, W = img.shape[:2]
        x1, y1, x2, y2 = box
        cv2.rectangle(img, (int(x1 * W), int(y1 * H)), (int(x2 * W), int(y2 * H)),
                      (0, 255, 255), 2)
        _label(img, f"#{r.id} {fmt_time(r.clip_start)} {r.duration:.0f}s {r.surfer}")
        tiles.append(img)
    cv2.imwrite(str(path), _grid(tiles, 6))


def surfers_sheet(rides: list[Ride], thumbs: list, path: Path, per_row: int = 10,
                  size: tuple[int, int] = (96, 160)) -> None:
    """One row per surfer group showing the crops of their rides."""
    groups: dict[str, list] = defaultdict(list)
    for r, th in zip(rides, thumbs):
        if th is not None and th.size:
            groups[r.surfer].append((r.id, th))
    if not groups:
        return
    tw, th_ = size
    label_w = 110
    rows = []
    for name in sorted(groups, key=lambda s: (len(s), s)):
        items = groups[name][:per_row]
        row = np.zeros((th_, label_w + per_row * tw, 3), np.uint8)
        cv2.putText(row, name, (4, th_ // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(row, f"{len(groups[name])} rides", (4, th_ // 2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
        for i, (rid, crop) in enumerate(items):
            tile = cv2.resize(crop, (tw, th_))
            cv2.putText(tile, f"#{rid}", (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 255), 1, cv2.LINE_AA)
            row[:, label_w + i * tw:label_w + (i + 1) * tw] = tile
        rows.append(row)
    cv2.imwrite(str(path), np.vstack(rows))
