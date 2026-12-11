"""Configuration: built-in defaults < YAML config file < command-line flags."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

# Wave-zone polygon in normalised (x, y) coordinates (0..1 of frame width/height).
# Fallback when the automatic zone can't find the pool. It fits the Citywave Vilnius tripod view (from the 2026-11-10 10:30 session):
# bottom corners (or the near pool edge if the floor shows), up each side to where
# the pool ledge meets the frame edge, along
# the ledges, and across the back along the top of the wave crest.
DEFAULT_ZONE = [
    [0.2459, 0.36],
    [0.8496, 0.349],
    [0.9984, 0.4444],
    [1.0, 1.0],
    [0.0, 1.0],
    [0.0, 0.5875],
]


@dataclass
class DetectionConfig:
    model: str = "yolo11n.pt"
    # openvino = ~3x faster on Intel CPUs (model is exported once and cached); torch = plain PyTorch
    backend: str = "openvino"
    sample_fps: float = 5.0
    # Low enough to keep finding a surfer lying on the board in foam (pop-ups).
    conf: float = 0.2
    imgsz: int = 640  # inference size
    decode_width: int = 1280  # frames are decoded at this width (also used for colour/re-ID crops)
    # Ignore boxes shorter than this fraction of the frame height (heads of swimmers etc.)
    min_box_height: float = 0.0
    # Ignore boxes taller than this: people walking right in front of the camera.
    max_box_height: float = 0.55
    # Ignore boxes reaching below this (cut off by the frame bottom): their feet aren't in
    # view, so the foot point means nothing. 0.97 drops spectators right by the camera
    # (competitions); off by default, as on a low camera riders do reach the frame bottom.
    max_box_bottom: float = 1.0
    # "auto": found per video from the pool image and the detections (autozone.py);
    # a list of points is your own zone and always wins.
    zone: list | str = "auto"


@dataclass
class RideConfig:
    pre_roll: float = 1.0
    post_roll: float = 2.0
    gap_merge: float = 1.8
    min_duration: float = 1.5
    # A detection continues a ride if its feet are within
    #   max_jump + max_speed * (seconds since the ride was last seen)
    # of where the ride was last seen (distances in frame widths).
    max_jump: float = 0.1
    max_speed: float = 0.8
    # ...but never further than this, so a different surfer dropping in after a
    # short gap isn't glued onto the previous ride.
    max_link_distance: float = 0.5
    # Extra boxes this close to an already-matched surfer in the same frame are
    # treated as duplicate detections of that surfer.
    duplicate_distance: float = 0.1
    # A box with less than this fraction of the confidence of a box within one body
    # height of it (same frame) is a fragment of that person and is dropped.
    fragment_conf_ratio: float = 0.5


@dataclass
class SurferConfig:
    enabled: bool = True
    count: int = 6  # 0 = estimate automatically
    # What tells surfers apart: reid = a person re-identification model (copes with
    # pose changes like lying on the board); colour = clothing-colour histograms.
    feature: str = "reid"
    # Surfers are the groups with at least this many rides; every ride then goes to
    # the most similar surfer. Smaller groups (stray people, camera setup, one-off
    # guests) go to unsorted/ instead of taking a surfer's folder.
    min_rides: int = 5
    extra_groups: int = 2  # look for this many more groups than `count` when finding surfers
    # A ride further than this from every surfer (x the typical distance) is unsorted.
    junk_distance: float = 4.3
    # Optional: name -> times (seconds or mm:ss) inside example rides of that person.
    # When set, every ride goes to the person with the most similar example ride and
    # `count` is ignored. Give several examples for very different looks (e.g. lying down).
    people: dict = field(default_factory=dict)


@dataclass
class CutConfig:
    mode: str = "copy"  # copy | reencode
    crf: int = 20
    preset: str = "veryfast"
    jobs: int = 2
    # Prefix surfer folders with the recording date, e.g. 20261109_surfer_1
    date_prefix: bool = True
    # When the video started recording, "YYYY-MM-DD HH:MM:SS" local time. Empty = read
    # it from the file name / metadata. Used for folder dates and clip file names.
    recording_start: str = ""


@dataclass
class Config:
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    ride: RideConfig = field(default_factory=RideConfig)
    surfers: SurferConfig = field(default_factory=SurferConfig)
    cut: CutConfig = field(default_factory=CutConfig)

    def to_dict(self) -> dict:
        return asdict(self)


SECTIONS = {
    "detection": DetectionConfig,
    "ride": RideConfig,
    "surfers": SurferConfig,
    "cut": CutConfig,
}

# Short aliases for frequently used flags.
ALIASES = {
    ("ride", "pre_roll"): ["--pre"],
    ("ride", "post_roll"): ["--post"],
    ("surfers", "count"): ["--surfers"],
    ("cut", "mode"): ["--mode"],
}

# Flags whose plain key name would be ambiguous or unclear get an explicit name.
FLAG_NAMES = {
    ("surfers", "count"): "--surfer-count",
    ("surfers", "enabled"): "--sort-surfers",
    ("cut", "mode"): "--cut-mode",
    ("cut", "jobs"): "--jobs",
}

NOT_CLI = {("detection", "zone"), ("surfers", "people")}


def _flag(section: str, key: str) -> str:
    return FLAG_NAMES.get((section, key), "--" + key.replace("_", "-"))


def _dest(section: str, key: str) -> str:
    return f"cfg__{section}__{key}"


def _parse_bool(v: str) -> bool:
    if v.lower() in ("1", "true", "yes", "on"):
        return True
    if v.lower() in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {v!r}")


def add_config_args(parser: argparse.ArgumentParser, sections=None) -> None:
    """Add one flag per config key. Defaults are None so unset flags don't override."""
    for section, cls in SECTIONS.items():
        if sections is not None and section not in sections:
            continue
        group = parser.add_argument_group(f"{section} settings")
        defaults = cls()
        for f in fields(cls):
            if (section, f.name) in NOT_CLI:
                continue
            default = getattr(defaults, f.name)
            typ = _parse_bool if isinstance(default, bool) else type(default)
            names = [_flag(section, f.name)] + ALIASES.get((section, f.name), [])
            group.add_argument(
                *names,
                dest=_dest(section, f.name),
                type=typ,
                default=None,
                metavar=type(default).__name__.upper(),
                help=f"{section}.{f.name} (default: {default})",
            )


def _apply(cfg: Config, data: dict) -> None:
    for section, values in (data or {}).items():
        if section not in SECTIONS:
            raise ValueError(f"unknown config section: {section}")
        target = getattr(cfg, section)
        valid = {f.name for f in fields(SECTIONS[section])}
        for key, value in (values or {}).items():
            if key not in valid:
                raise ValueError(f"unknown config key: {section}.{key}")
            setattr(target, key, value)


def find_default_config(video: str | Path | None = None) -> Path | None:
    """surfcut.yaml / config.yaml next to the video first, then in the current directory."""
    dirs = ([Path(video).parent] if video else []) + [Path(".")]
    for d in dirs:
        for name in ("surfcut.yaml", "config.yaml"):
            p = d / name
            if p.exists():
                return p
    return None


def load_config(path: str | Path | None, args: argparse.Namespace | None = None) -> Config:
    cfg = Config()
    if path is None:
        path = find_default_config(getattr(args, "video", None))
    if path is not None:
        with open(path) as fh:
            _apply(cfg, yaml.safe_load(fh) or {})
    if args is not None:
        for name, value in vars(args).items():
            if name.startswith("cfg__") and value is not None:
                _, section, key = name.split("__", 2)
                setattr(getattr(cfg, section), key, value)
    if cfg.detection.backend not in ("openvino", "torch"):
        raise ValueError("detection.backend must be 'openvino' or 'torch'")
    if cfg.cut.mode not in ("reencode", "copy"):
        raise ValueError("cut.mode must be 'reencode' or 'copy'")
    if cfg.cut.recording_start:
        from datetime import datetime
        try:
            datetime.fromisoformat(str(cfg.cut.recording_start))
        except ValueError:
            raise ValueError("cut.recording_start must look like 2026-11-09 18:30:00") from None
    if cfg.surfers.feature not in ("reid", "colour"):
        raise ValueError("surfers.feature must be 'reid' or 'colour'")
    if not isinstance(cfg.surfers.people, dict):
        raise ValueError("surfers.people must be a mapping of name -> list of times")
    if cfg.detection.zone != "auto" and (not isinstance(cfg.detection.zone, list)
                                         or len(cfg.detection.zone) < 3):
        raise ValueError("detection.zone must be 'auto' or a list of at least 3 points")
    return cfg


def save_config(cfg: Config, path: str | Path) -> None:
    with open(path, "w") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False, default_flow_style=None)


def save_zone(path: str | Path, zone: list) -> None:
    """Write detection.zone into a config file, leaving everything else (comments,
    other settings) as it is; creates the file if needed."""
    path = Path(path)
    lines = path.read_text().splitlines() if path.exists() else []
    block = ["  zone:"] + [f"    - [{x}, {y}]" for x, y in zone]
    top = lambda line: line and not line[0].isspace() and not line.startswith("#")
    det = next((i for i, l in enumerate(lines) if l.rstrip() == "detection:"), None)
    if det is None:
        lines = (lines + [""] if lines else []) + ["detection:"] + block
    else:
        end = next((i for i in range(det + 1, len(lines)) if top(lines[i])), len(lines))
        z = next((i for i in range(det + 1, end) if lines[i].strip().startswith("zone:")), None)
        if z is None:
            lines[det + 1:det + 1] = block
        else:
            stop = z + 1
            while stop < end and lines[stop].startswith("    "):
                stop += 1  # the old zone's points (indented deeper than "zone:")
            lines[z:stop] = block
    path.write_text("\n".join(lines) + "\n")
