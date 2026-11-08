"""Video helpers built on ffmpeg/ffprobe."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass
class VideoInfo:
    width: int
    height: int
    duration: float
    fps: float


def probe(path: str) -> VideoInfo:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate:format=duration",
            "-of", "json", path,
        ],
        check=True, capture_output=True, text=True,
    ).stdout
    data = json.loads(out)
    s = data["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return VideoInfo(
        width=int(s["width"]),
        height=int(s["height"]),
        duration=float(data["format"]["duration"]),
        fps=float(num) / float(den),
    )


def iter_frames(path: str, fps: float, width: int, info: VideoInfo | None = None
                ) -> Iterator[tuple[float, np.ndarray]]:
    """Decode the video at `fps` frames per second, scaled to `width`, yielding (t, BGR frame)."""
    info = info or probe(path)
    height = int(round(info.height * width / info.width / 2)) * 2
    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-vf", f"fps={fps},scale={width}:{height}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    size = width * height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=size * 4)
    try:
        i = 0
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield i / fps, np.frombuffer(buf, np.uint8).reshape(height, width, 3)
            i += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def grab_frame(path: str, t: float, width: int | None = None) -> np.ndarray:
    """Grab one frame at time t (seconds) as a BGR array."""
    info = probe(path)
    w = width or info.width
    h = int(round(info.height * w / info.width / 2)) * 2
    out = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", path,
            "-frames:v", "1", "-vf", f"scale={w}:{h}",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(out, np.uint8).reshape(h, w, 3).copy()
