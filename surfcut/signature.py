"""Clothing-colour signature of a detected person (used to tell surfers apart)."""

from __future__ import annotations

import cv2
import numpy as np

H_BINS, S_BINS, V_BINS = 12, 3, 3
HIST_LEN = H_BINS * S_BINS * V_BINS
SIG_LEN = 2 * HIST_LEN  # upper body + lower body


def crop_regions(frame: np.ndarray, box):
    """Return (full crop, upper body, lower body) for a normalised box."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    X1, X2 = int(max(0, x1 * W)), int(min(W, x2 * W))
    Y1, Y2 = int(max(0, y1 * H)), int(min(H, y2 * H))
    crop = frame[Y1:Y2, X1:X2]
    ch, cw = crop.shape[:2]
    cx1, cx2 = int(cw * 0.2), max(int(cw * 0.8), int(cw * 0.2) + 1)
    upper = crop[int(ch * 0.18):max(int(ch * 0.48), int(ch * 0.18) + 1), cx1:cx2]
    lower = crop[int(ch * 0.48):max(int(ch * 0.72), int(ch * 0.48) + 1), cx1:cx2]
    return crop, upper, lower


def _hist(region: np.ndarray) -> np.ndarray | None:
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # Mask out pool water (blue/cyan) and white foam so mostly clothes/skin remain.
    water = (h >= 85) & (h <= 130) & (s > 50)
    foam = (s < 40) & (v > 170)
    mask = (~(water | foam)).astype(np.uint8)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, [H_BINS, S_BINS, V_BINS],
                        [0, 180, 0, 256, 0, 256]).flatten()
    total = hist.sum()
    return hist / total if total > 0 else None


def box_signature(frame: np.ndarray, box) -> np.ndarray | None:
    """Concatenated normalised HSV histograms of upper and lower body, or None."""
    _, upper, lower = crop_regions(frame, box)
    if upper.size == 0 or lower.size == 0:
        return None
    hu, hl = _hist(upper), _hist(lower)
    if hu is None or hl is None:
        return None
    return np.concatenate([hu, hl]).astype(np.float32)
