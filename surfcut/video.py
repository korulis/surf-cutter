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


def date_from_tags(tags: dict, fallback_mtime: float) -> str:
    """Recording date as YYYYMMDD, in local time.

    Prefers Apple's creationdate (already local, with offset), then the UTC
    creation_time tag, then the file's modification time.
    """
    from datetime import datetime

    apple = tags.get("com.apple.quicktime.creationdate")
    if apple:
        try:
            return datetime.fromisoformat(apple).strftime("%Y%m%d")
        except ValueError:
            pass
    ct = tags.get("creation_time")
    if ct:
        try:
            dt = datetime.fromisoformat(ct.replace("Z", "+00:00"))
            if dt.year > 1970:  # some cameras write the epoch when the clock isn't set
                return dt.astimezone().strftime("%Y%m%d")
        except ValueError:
            pass
    return datetime.fromtimestamp(fallback_mtime).strftime("%Y%m%d")


def recording_date(path: str) -> str:
    """Date the video was recorded, YYYYMMDD (see date_from_tags)."""
    import os

    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", path],
        capture_output=True, text=True,
    ).stdout
    try:
        tags = json.loads(out).get("format", {}).get("tags", {})
    except json.JSONDecodeError:
        tags = {}
    return date_from_tags(tags, os.path.getmtime(path))
