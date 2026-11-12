"""Person re-identification embeddings ("who is this"), used to tell surfers apart.

Uses Intel's Open Model Zoo person-reidentification-retail-0288 via OpenVINO: a
256x128 crop -> a 256-d vector; crops of the same person point the same way even
when the pose changes (standing, lying on the board, half hidden in foam), which
a clothing-colour histogram can't cope with. The model (~1 MB) is downloaded once.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODEL = "person-reidentification-retail-0288"
URL = ("https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/"
       "models_bin/1/{m}/FP16/{m}.{ext}")
EMB_LEN = 256


class ReID:
    def __init__(self, model_dir: Path):
        import openvino as ov

        d = model_dir / "reid"
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("xml", "bin"):
            path = d / f"{MODEL}.{ext}"
            if not path.exists():
                tmp = path.with_suffix(path.suffix + ".part")
                urllib.request.urlretrieve(URL.format(m=MODEL, ext=ext), tmp)
                tmp.rename(path)
        self.net = ov.Core().compile_model(str(d / f"{MODEL}.xml"), "CPU")

    def embed(self, frame: np.ndarray, box) -> np.ndarray | None:
        """L2-normalised embedding of the person in a normalised box, or None."""
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = box
        crop = frame[max(0, int(y1 * H)):int(y2 * H), max(0, int(x1 * W)):int(x2 * W)]
        if crop.shape[0] < 4 or crop.shape[1] < 4:
            return None
        blob = cv2.resize(crop, (128, 256)).transpose(2, 0, 1)[None].astype(np.float32)
        e = self.net(blob)[0][0]
        n = float(np.linalg.norm(e))
        return e / n if n > 0 else None


def load(model_dir: Path) -> ReID | None:
    """The re-ID model, or None (with a message) if it can't be downloaded or loaded."""
    try:
        return ReID(model_dir)
    except Exception as e:  # offline, openvino missing, ...
        print(f"Re-ID model unavailable ({e}); surfers will be grouped by clothing colour.")
        return None
