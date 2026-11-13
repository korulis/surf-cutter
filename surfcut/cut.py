"""Cut clips with ffmpeg and read/write the editable rides.csv."""

from __future__ import annotations

import csv
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from tqdm import tqdm

from .config import CutConfig
from .preview import fmt_time


@dataclass
class Clip:
    id: int
    start: float
    end: float
    folder: str  # subfolder of the output dir (surfer name)


CSV_FIELDS = ["id", "surfer", "clip_start", "clip_end", "duration", "at"]


def parse_time(value: str) -> float:
    """Accept seconds ('754.2') or [h:]mm:ss[.f] ('12:34', '1:02:03.5')."""
    value = value.strip()
    if ":" not in value:
        return float(value)
    secs = 0.0
    for part in value.split(":"):
        secs = secs * 60 + float(part)
    return secs


def write_csv(path: Path, rides) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_FIELDS)
        for r in rides:
            w.writerow([r.id, r.surfer or "clips", f"{r.clip_start:.2f}", f"{r.clip_end:.2f}",
                        f"{r.clip_end - r.clip_start:.1f}", fmt_time(r.clip_start)])


def read_csv(path: Path) -> list[Clip]:
    clips = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if not row.get("id", "").strip():
                continue
            start, end = parse_time(row["clip_start"]), parse_time(row["clip_end"])
            if end <= start:
                raise ValueError(f"ride {row['id']}: clip_end must be after clip_start")
            clips.append(Clip(int(row["id"]), start, end,
                              (row.get("surfer") or "clips").strip() or "clips"))
    return clips


def clip_name(c: Clip, recording_start: datetime) -> str:
    """Wall-clock time the clip starts, then the ride number: 2026-11-10-10-31-33_ride_001.mp4"""
    at = recording_start + timedelta(seconds=int(c.start))
    return f"{at:%Y-%m-%d-%H-%M-%S}_ride_{c.id:03d}.mp4"


def _command(video: str, c: Clip, out: Path, cfg: CutConfig) -> list[str]:
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{c.start:.3f}", "-i", video,
           "-t", f"{c.end - c.start:.3f}"]
    if cfg.mode == "copy":
        cmd += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
    else:
        cmd += ["-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf),
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k"]
    cmd += ["-movflags", "+faststart", str(out)]
    return cmd


# Exactly the names cut_clips writes (and the older plain ride_001.mp4). A clip the
# user renamed, e.g. ..._ride_022_good_snaps.mp4, doesn't match and is kept.
CLIP_NAME = re.compile(r"(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}_)?ride_\d{3,}\.mp4")


def clean_old_clips(out_dir: Path) -> None:
    """Remove clips from a previous cut so edits to rides.csv are reflected exactly.
    Only the tool's own file names are removed; renamed clips stay."""
    for f in out_dir.glob("*/*.mp4"):
        if CLIP_NAME.fullmatch(f.name):
            f.unlink()
    for d in out_dir.iterdir():
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()


def folder_name(surfer: str, date: str | None) -> str:
    """Surfer folder, prefixed with the recording date unless it already is."""
    if not date or surfer.startswith(date):
        return surfer
    return f"{date}_{surfer}"


def cut_clips(video: str, clips: list[Clip], out_dir: Path, cfg: CutConfig) -> list[Path]:
    from .video import recording_start

    clean_old_clips(out_dir)
    if cfg.recording_start:
        start = datetime.fromisoformat(str(cfg.recording_start))
    else:
        start = recording_start(video)
    date = f"{start:%Y%m%d}" if cfg.date_prefix else None
    jobs = []
    for c in clips:
        folder = out_dir / folder_name(c.folder, date)
        folder.mkdir(parents=True, exist_ok=True)
        jobs.append((c, folder / clip_name(c, start)))

    def run(job):
        c, path = job
        subprocess.run(_command(video, c, path, cfg), check=True)
        return path

    with ThreadPoolExecutor(max_workers=max(1, cfg.jobs)) as ex:
        return list(tqdm(ex.map(run, jobs), total=len(jobs), desc="cutting", unit="clip"))
