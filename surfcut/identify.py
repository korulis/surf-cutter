"""Group rides by surfer using a clothing-colour signature."""

from __future__ import annotations

import cv2
import numpy as np
from tqdm import tqdm

from .rides import Ride

H_BINS, S_BINS, V_BINS = 12, 3, 3


def _pick_samples(ride: Ride, n: int):
    """Pick up to n samples spread over the ride, preferring the larger boxes."""
    s = ride.samples
    if len(s) <= n:
        return list(s)
    chunks = np.array_split(np.arange(len(s)), n)
    out = []
    for c in chunks:
        best = max(c, key=lambda i: (s[i][1][3] - s[i][1][1]) * (s[i][1][2] - s[i][1][0]))
        out.append(s[best])
    return out


def _hist(region: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # Mask out pool water (blue/cyan) and white foam so mostly clothes/skin remain.
    water = (h >= 85) & (h <= 130) & (s > 50)
    foam = (s < 40) & (v > 170)
    mask = (~(water | foam)).astype(np.uint8)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, [H_BINS, S_BINS, V_BINS],
                        [0, 180, 0, 256, 0, 256]).flatten()
    total = hist.sum()
    return hist / total if total > 0 else hist


def crop_regions(frame: np.ndarray, box) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def ride_signatures(video: str, rides: list[Ride], samples: int):
    """Compute a colour signature and a representative crop for each ride."""
    cap = cv2.VideoCapture(video)
    sigs, thumbs = [], []
    for ride in tqdm(rides, desc="surfer colours", unit="ride"):
        feats, best_crop, best_area = [], None, -1
        for t, box in _pick_samples(ride, samples):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            crop, upper, lower = crop_regions(frame, box)
            if upper.size == 0 or lower.size == 0:
                continue
            feats.append(np.concatenate([_hist(upper), _hist(lower)]))
            area = crop.shape[0] * crop.shape[1]
            if area > best_area:
                best_area, best_crop = area, crop.copy()
        if feats:
            sig = np.sqrt(np.mean(feats, axis=0))  # Hellinger-style embedding
        else:
            sig = np.zeros(2 * H_BINS * S_BINS * V_BINS)
        sigs.append(sig)
        thumbs.append(best_crop)
    cap.release()
    return np.array(sigs), thumbs


def cluster(sigs: np.ndarray, count: int) -> np.ndarray:
    """Return a 0-based cluster label per ride."""
    from sklearn.cluster import AgglomerativeClustering

    n = len(sigs)
    if n == 0:
        return np.array([], dtype=int)
    if n == 1:
        return np.zeros(1, dtype=int)
    if count and count > 0:
        model = AgglomerativeClustering(n_clusters=min(count, n), linkage="average",
                                        metric="euclidean")
    else:
        model = AgglomerativeClustering(n_clusters=None, distance_threshold=0.6,
                                        linkage="average", metric="euclidean")
    labels = model.fit_predict(sigs)
    # Renumber so surfer_1 is whoever rides first.
    order = {}
    for lab in labels:
        order.setdefault(lab, len(order))
    return np.array([order[l] for l in labels])


def assign_surfers(video: str, rides: list[Ride], count: int, samples: int):
    sigs, thumbs = ride_signatures(video, rides, samples)
    labels = cluster(sigs, count)
    for ride, lab in zip(rides, labels):
        ride.surfer = f"surfer_{lab + 1}"
    return thumbs
