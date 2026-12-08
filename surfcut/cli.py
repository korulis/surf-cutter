"""Command-line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from . import __version__
from .config import add_config_args, find_default_config, load_config, save_zone
from .preview import draw_zone, ride_snapshots, rides_preview, surfers_sheet, zone_image


def _out_dir(video: str, out: str | None) -> Path:
    if out:
        return Path(out)
    v = Path(video)
    return v.with_name(f"{v.stem}_rides")


def _say_config(args) -> None:
    path = args.config or find_default_config(args.video)
    print(f"Config: {path}" if path else "Config: built-in defaults (no surfcut.yaml next to "
          "the video or in the current directory)")


def cmd_run(args) -> int:
    from .cut import read_csv, cut_clips, write_csv
    from .detect import detect, load_cached
    from .rides import find_rides

    _say_config(args)
    cfg = load_config(args.config, args)
    out = _out_dir(args.video, args.output)
    out.mkdir(parents=True, exist_ok=True)

    cache = out / "detections.json"
    cached = None if args.redetect else load_cached(cache, args.video, cfg.detection)
    if cached is None:
        print(f"Detecting surfers in {args.video} (this is the slow part)...")
        data, sigs, reid = detect(args.video, cfg.detection, cache)
    else:
        print(f"Using cached detections from {cache}")
        data, sigs, reid = cached

    info = data["info"]
    zone = cfg.detection.zone
    if zone == "auto":
        from .autozone import auto_zone
        zone, note = auto_zone(args.video, data["detections"], info["duration"], cfg.ride,
                               cfg.detection, info["width"] / info["height"])
        print(note + " Adjust it with `surfcut zone`.")
    zone_image(args.video, zone, info["duration"] / 2, out / "zone.jpg")
    rides = find_rides(data["detections"], zone, info["duration"], cfg.ride,
                       cfg.detection.min_box_height, info["width"] / info["height"],
                       cfg.detection.max_box_height, cfg.detection.max_box_bottom)
    print(f"Found {len(rides)} rides.")
    if not rides:
        return 0

    if cfg.surfers.enabled:
        from .identify import assign_surfers
        assign_surfers(rides, sigs, cfg.surfers, reid)
    else:
        for r in rides:
            r.surfer = "clips"

    csv_path = out / "rides.csv"
    write_csv(csv_path, rides)
    snaps = ride_snapshots(args.video, rides)
    rides_preview(rides, snaps, out / "rides_preview.jpg")
    if cfg.surfers.enabled:
        surfers_sheet(rides, snaps, out / "surfers.jpg")

    if args.no_cut:
        print(f"Wrote {csv_path}. Edit it, then run: surfcut cut {args.video} -o {out}")
        return 0
    paths = cut_clips(args.video, read_csv(csv_path), out, cfg.cut)
    print(f"Wrote {len(paths)} clips to {out}")
    return 0


def cmd_cut(args) -> int:
    from .cut import cut_clips, read_csv

    _say_config(args)
    cfg = load_config(args.config, args)
    out = _out_dir(args.video, args.output)
    rides_csv = Path(args.rides) if args.rides else out / "rides.csv"
    if not rides_csv.exists():
        print(f"error: {rides_csv} not found; run `surfcut run` first", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    paths = cut_clips(args.video, read_csv(rides_csv), out, cfg.cut)
    print(f"Wrote {len(paths)} clips to {out}")
    return 0


def cmd_zone(args) -> int:
    from .video import grab_frame

    cfg_path = (Path(args.config) if args.config else
                find_default_config(args.video) or Path(args.video).parent / "surfcut.yaml")
    print(f"Zone config: {cfg_path}")
    cfg = load_config(cfg_path if cfg_path.exists() else None)
    frame = grab_frame(args.video, args.at)
    zone = cfg.detection.zone
    if zone == "auto":  # start from the automatic proposal
        from .autozone import auto_zone
        from .detect import load_cached
        from .video import probe
        cached = load_cached(_out_dir(args.video, None) / "detections.json", args.video,
                             cfg.detection)
        info = probe(args.video)
        zone, note = auto_zone(args.video, cached[0]["detections"] if cached else None,
                               info.duration, cfg.ride, cfg.detection, info.width / info.height)
        print(note)
    if not args.preview_only:
        edited = edit_zone_or_none(frame, zone)
        if edited is None:
            print("Cancelled; zone unchanged.")
            return 1
        zone = edited
        save_zone(cfg_path, zone)
        print(f"Saved zone to {cfg_path}")
    preview = Path(args.preview) if args.preview else cfg_path.parent / "zone_preview.jpg"
    cv2.imwrite(str(preview), draw_zone(frame, zone))
    print(f"Wrote {preview}")
    return 0


def edit_zone_or_none(frame, zone):
    from .zone import edit_zone
    return edit_zone(frame, zone)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="surfcut",
        description="Cut a fixed-camera wave-pool session into one clip per ride, sorted by surfer.",
    )
    p.add_argument("--version", action="version", version=f"surfcut {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="detect rides, sort by surfer and cut clips")
    run.add_argument("video")
    run.add_argument("-o", "--output", help="output folder (default: <video>_rides next to the video)")
    run.add_argument("-c", "--config", help="YAML config file (default: surfcut.yaml or config.yaml next to the video, else in the current directory)")
    run.add_argument("--redetect", action="store_true", help="ignore cached detections")
    run.add_argument("--no-cut", action="store_true",
                     help="stop after writing rides.csv and previews, so you can review first")
    add_config_args(run)
    run.set_defaults(func=cmd_run)

    cut = sub.add_parser("cut", help="cut clips from an (edited) rides.csv")
    cut.add_argument("video")
    cut.add_argument("-o", "--output", help="output folder (default: <video>_rides)")
    cut.add_argument("-r", "--rides", help="rides CSV (default: <output>/rides.csv)")
    cut.add_argument("-c", "--config", help="YAML config file")
    add_config_args(cut, sections=["cut"])
    cut.set_defaults(func=cmd_cut)

    zone = sub.add_parser("zone", help="draw the wave-zone polygon on a frame")
    zone.add_argument("video")
    zone.add_argument("-c", "--config", help="config file to save the zone to (default: the config next to the video, else a new surfcut.yaml there)")
    zone.add_argument("--at", type=float, default=60.0, help="frame time in seconds (default: 60)")
    zone.add_argument("--preview-only", action="store_true",
                      help="don't open a window, just write the zone preview image")
    zone.add_argument("--preview", help="preview image path (default: ./zone_preview.jpg)")
    zone.set_defaults(func=cmd_zone)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
