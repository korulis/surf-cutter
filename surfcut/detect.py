"""Person detection + tracking over the sampled video, cached to JSON.

All person boxes are cached (not just those inside the zone), so the zone and
ride parameters can be retuned without re-running the slow detection step.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from tqdm import tqdm

from .config import DetectionConfig
from .video import iter_frames, probe

CACHE_VERSION = 1


def _cache_key(video: str, cfg: DetectionConfig) -> dict:
    st = os.stat(video)
    return {
        "version": CACHE_VERSION,
        "video": str(Path(video).resolve()),
        "size": st.st_size,
        "mtime": int(st.st_mtime),
        "model": cfg.model,
        "sample_fps": cfg.sample_fps,
        "conf": cfg.conf,
        "imgsz": cfg.imgsz,
        "tracker": cfg.tracker,
    }


def load_cached(cache: Path, video: str, cfg: DetectionConfig) -> dict | None:
    if not cache.exists():
        return None
    try:
        data = json.loads(cache.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return data if data.get("key") == _cache_key(video, cfg) else None


def detect(video: str, cfg: DetectionConfig, cache: Path) -> dict:
    """Run YOLO tracking on the video. Returns {key, info, detections}.

    Each detection is [t, track_id, x1, y1, x2, y2, conf] with box coords
    normalised to 0..1.
    """
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(os.cpu_count() or 4)
    info = probe(video)
    model = YOLO(cfg.model)
    total = int(info.duration * cfg.sample_fps)
    dets: list[list] = []

    for t, frame in tqdm(iter_frames(video, cfg.sample_fps, cfg.imgsz, info),
                         total=total, unit="frame", desc="detecting"):
        h, w = frame.shape[:2]
        res = model.track(frame, persist=True, classes=[0], conf=cfg.conf,
                          imgsz=cfg.imgsz, tracker=cfg.tracker, verbose=False)[0]
        boxes = res.boxes
        if boxes is None or boxes.id is None:
            continue
        for (x1, y1, x2, y2), tid, c in zip(boxes.xyxy.tolist(), boxes.id.tolist(),
                                             boxes.conf.tolist()):
            dets.append([round(t, 3), int(tid), round(x1 / w, 4), round(y1 / h, 4),
                         round(x2 / w, 4), round(y2 / h, 4), round(c, 3)])

    data = {
        "key": _cache_key(video, cfg),
        "info": {"width": info.width, "height": info.height,
                 "duration": info.duration, "fps": info.fps},
        "detections": dets,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    return data
