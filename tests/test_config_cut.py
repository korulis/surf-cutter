import argparse

import pytest

from surfcut.cli import build_parser
from surfcut.config import load_config, save_config
from surfcut.cut import Clip, clip_name, parse_time, read_csv, write_csv
from surfcut.rides import Ride


def test_cli_overrides_beat_file(tmp_path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("ride:\n  pre_roll: 5\n  post_roll: 4\ncut:\n  mode: copy\n")
    args = build_parser().parse_args(
        ["run", "v.mp4", "-c", str(cfg_file), "--pre", "3", "--surfers", "4"])
    cfg = load_config(args.config, args)
    assert cfg.ride.pre_roll == 3.0  # flag wins
    assert cfg.ride.post_roll == 4  # file wins over default
    assert cfg.cut.mode == "copy"
    assert cfg.surfers.count == 4


def test_bool_flag_and_unknown_key(tmp_path):
    args = build_parser().parse_args(["run", "v.mp4", "--sort-surfers", "no"])
    assert load_config(None, args).surfers.enabled is False
    bad = tmp_path / "bad.yaml"
    bad.write_text("ride:\n  nope: 1\n")
    with pytest.raises(ValueError):
        load_config(bad)


def test_save_and_reload_roundtrip(tmp_path):
    cfg = load_config(None)
    cfg.detection.zone = [[0, 0], [1, 0], [1, 1]]
    p = tmp_path / "s.yaml"
    save_config(cfg, p)
    assert load_config(p).detection.zone == [[0, 0], [1, 0], [1, 1]]


def test_parse_time():
    assert parse_time("12.5") == 12.5
    assert parse_time("01:02") == 62
    assert parse_time("1:00:01.5") == 3601.5


def test_csv_roundtrip(tmp_path):
    r = Ride(start=10, end=20, id=3, surfer="surfer_2", clip_start=8, clip_end=22)
    p = tmp_path / "rides.csv"
    write_csv(p, [r])
    assert read_csv(p) == [Clip(3, 8.0, 22.0, "surfer_2")]
    assert clip_name(Clip(3, 754.2, 760, "x")) == "ride_003_12m34s.mp4"
