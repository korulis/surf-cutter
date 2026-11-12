"""Person detection over the sampled video, cached to disk.

All person boxes are cached (not just those inside the zone), together with a
clothing-colour signature and a re-ID embedding per box, so the zone, ride and
surfer parameters can be retuned without re-running the slow detection step.

No tracker is used: at a few frames per second a surfer moves too far between
frames for IoU-based trackers, which then silently drop them. Rides are built
from raw detections in rides.py instead.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .config import DetectionConfig
from . import reid as reid_mod
from .signature import SIG_LEN, box_signature
from .video import iter_frames, probe

CACHE_VERSION = 3
MODEL_DIR = Path(os.environ.get("SURFCUT_MODEL_DIR", Path.home() / ".cache" / "surfcut"))
MIN_SIG_HEIGHT = 0.08  # don't bother computing colour for tiny boxes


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
        "decode_width": cfg.decode_width,
    }


def _paths(cache: Path) -> tuple[Path, Path, Path]:
    return (cache, cache.with_name(cache.stem + "_signatures.npy"),
            cache.with_name(cache.stem + "_reid.npy"))


def load_cached(cache: Path, video: str, cfg: DetectionConfig
                ) -> tuple[dict, np.ndarray, np.ndarray | None] | None:
    """(data, colour signatures, re-ID embeddings or None) if the cache matches."""
    jpath, spath, rpath = _paths(cache)
    if not jpath.exists() or not spath.exists():
        return None
    try:
        data = json.loads(jpath.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("key") != _cache_key(video, cfg):
        return None
    sigs = np.load(spath)
    if len(sigs) != len(data["detections"]):
        return None
    reid = np.load(rpath) if rpath.exists() else None
    if reid is not None and len(reid) != len(sigs):
        reid = None
    return data, sigs, reid


def load_model(cfg: DetectionConfig):
    """Load YOLO, exporting to OpenVINO (once, cached) when that backend is selected."""
    from ultralytics import YOLO

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    weights = Path(cfg.model)
    if not weights.exists():
        weights = MODEL_DIR / cfg.model  # ultralytics downloads known models to this path
    if cfg.backend == "openvino" and weights.suffix == ".pt":
        ov_dir = MODEL_DIR / f"{weights.stem}_{cfg.imgsz}_openvino_model"
        if not (ov_dir / f"{weights.stem}.xml").exists():
            try:
                exported = YOLO(str(weights)).export(format="openvino", imgsz=cfg.imgsz,
                                                     half=False, verbose=False)
                Path(exported).rename(ov_dir)
            except Exception as e:  # openvino missing or export failed
                print(f"OpenVINO export failed ({e}); falling back to PyTorch.")
                return YOLO(str(weights))
        return YOLO(str(ov_dir), task="detect")
    if cfg.backend == "torch":
        import torch
        torch.set_num_threads(os.cpu_count() or 4)
    return YOLO(str(weights))


def detect(video: str, cfg: DetectionConfig, cache: Path
           ) -> tuple[dict, np.ndarray, np.ndarray | None]:
    """Detect people in the video.

    Returns (data, signatures, reid). data["detections"] is a list of
    [t, -1, x1, y1, x2, y2, conf] (box coords normalised to 0..1); signatures[i]
    is the colour signature for detection i (zeros for tiny boxes) and reid[i] its
    re-ID embedding (zeros if it couldn't be computed; reid is None if the model
    is unavailable).
    """
    info = probe(video)
    model = load_model(cfg)
    reid_model = reid_mod.load(MODEL_DIR)
    embs: list[np.ndarray] = []
    zero_emb = np.zeros(reid_mod.EMB_LEN, np.float16)
    total = int(info.duration * cfg.sample_fps)
    dets: list[list] = []
    sigs: list[np.ndarray] = []
    zero = np.zeros(SIG_LEN, np.float16)

    for t, frame in tqdm(iter_frames(video, cfg.sample_fps, cfg.decode_width, info),
                         total=total, unit="frame", desc="detecting", mininterval=2):
        h, w = frame.shape[:2]
        res = model.predict(frame, classes=[0], conf=cfg.conf, imgsz=cfg.imgsz,
                            verbose=False)[0]
        for (x1, y1, x2, y2), c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
            box = (round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4))
            dets.append([round(t, 3), -1, *box, round(c, 3)])
            sig = box_signature(frame, box) if box[3] - box[1] >= MIN_SIG_HEIGHT else None
            sigs.append(zero if sig is None else sig.astype(np.float16))
            if reid_model is not None:
                e = reid_model.embed(frame, box)
                embs.append(zero_emb if e is None else e.astype(np.float16))

    data = {
        "key": _cache_key(video, cfg),
        "info": {"width": info.width, "height": info.height,
                 "duration": info.duration, "fps": info.fps},
        "detections": dets,
    }
    sig_arr = np.array(sigs, np.float16).reshape(len(sigs), SIG_LEN)
    reid_arr = None
    if reid_model is not None:
        reid_arr = np.array(embs, np.float16).reshape(len(embs), reid_mod.EMB_LEN)
    jpath, spath, rpath = _paths(cache)
    jpath.parent.mkdir(parents=True, exist_ok=True)
    np.save(spath, sig_arr)
    if reid_arr is not None:
        np.save(rpath, reid_arr)
    elif rpath.exists():
        rpath.unlink()
    jpath.write_text(json.dumps(data))
    return data, sig_arr, reid_arr
