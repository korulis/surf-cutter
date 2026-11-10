"""Video helpers built on ffmpeg/ffprobe."""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta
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


FILENAME_TIME = re.compile(r"(20\d{2})-?(\d{2})-?(\d{2})[_T -]?(\d{2})[-.:]?(\d{2})[-.:]?(\d{2})")


def start_from_metadata(name: str, tags: dict, duration: float, mtime: float) -> datetime:
    """When the recording started, as a naive local datetime.

    1. A date-time in the file name (Android/Samsung "20261110_103119664.mp4").
    2. Apple's com.apple.quicktime.creationdate (local, with offset).
    3. The UTC creation_time tag. Android writes it when recording *stops*, so
       for Android files (com.android.version tag) the duration is subtracted.
    4. File modification time minus duration (the file is finished at the end).
    """
    m = FILENAME_TIME.search(name)
    if m:
        try:
            return datetime(*map(int, m.groups()))
        except ValueError:
            pass
    apple = tags.get("com.apple.quicktime.creationdate")
    if apple:
        try:
            return datetime.fromisoformat(apple).astimezone().replace(tzinfo=None)
        except ValueError:
            pass
    ct = tags.get("creation_time")
    if ct:
        try:
            dt = datetime.fromisoformat(ct.replace("Z", "+00:00")).astimezone().replace(tzinfo=None)
            if dt.year > 1970:  # some cameras write the epoch when the clock isn't set
                if "com.android.version" in tags:
                    dt -= timedelta(seconds=duration)
                return dt
        except ValueError:
            pass
    return datetime.fromtimestamp(mtime) - timedelta(seconds=duration)


def recording_start(path: str) -> datetime:
    """Local date-time the video started recording (see start_from_metadata)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format_tags:format=duration",
         "-of", "json", path],
        capture_output=True, text=True,
    ).stdout
    try:
        fmt = json.loads(out).get("format", {})
    except json.JSONDecodeError:
        fmt = {}
    return start_from_metadata(os.path.basename(path), fmt.get("tags", {}),
                               float(fmt.get("duration", 0) or 0), os.path.getmtime(path))
