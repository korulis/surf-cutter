import argparse
from datetime import datetime, timedelta, timezone

import pytest

from surfcut.cli import build_parser
from surfcut.config import load_config, save_config
from surfcut.cut import Clip, clean_old_clips, clip_name, folder_name, parse_time, read_csv, write_csv
from surfcut.rides import Ride
from surfcut.video import start_from_metadata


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
    start = datetime(2026, 11, 10, 10, 31, 19)
    assert clip_name(Clip(3, 754.2, 760, "x"), start) == "2026-11-10-10-43-53_ride_003.mp4"


def test_folder_name_date_prefix():
    assert folder_name("surfer_1", "20261109") == "20261109_surfer_1"
    assert folder_name("20261109_Karolis", "20261109") == "20261109_Karolis"  # no double prefix
    assert folder_name("surfer_1", None) == "surfer_1"


def test_start_from_filename_beats_tags():
    tags = {"creation_time": "2026-11-10T09:03:07.000000Z", "com.android.version": "16"}
    assert start_from_metadata("20261110_103119664.mp4", tags, 1906.8, 0) == \
        datetime(2026, 11, 10, 10, 31, 19)


def test_android_creation_time_is_the_end():
    end_utc = datetime(2026, 11, 10, 9, 3, 7, tzinfo=timezone.utc)
    tags = {"creation_time": "2026-11-10T09:03:07Z", "com.android.version": "16"}
    expected = end_utc.astimezone().replace(tzinfo=None) - timedelta(seconds=100)
    assert start_from_metadata("clip.mp4", tags, 100, 0) == expected


def test_start_from_other_tags_and_mtime():
    assert start_from_metadata("IMG_1.MOV", {"com.apple.quicktime.creationdate":
                                             "2026-11-09T18:30:00+02:00"}, 60, 0) == \
        datetime(2026, 11, 9, 16, 30, tzinfo=timezone.utc).astimezone().replace(tzinfo=None)
    utc = datetime(2026, 11, 8, 19, 32, 5, tzinfo=timezone.utc)
    assert start_from_metadata("IMG_3984.MP4", {"creation_time": "2026-11-08T19:32:05Z"}, 60, 0) \
        == utc.astimezone().replace(tzinfo=None)
    mtime = datetime(2026, 10, 6, 21, 0).timestamp()
    assert start_from_metadata("x.mp4", {"creation_time": "1970-01-01T00:00:00Z"}, 1800, mtime) \
        == datetime(2026, 10, 6, 20, 30)


def test_config_next_to_video_wins(tmp_path, monkeypatch):
    from surfcut.config import find_default_config
    vdir, cwd = tmp_path / "video", tmp_path / "cwd"
    vdir.mkdir(), cwd.mkdir()
    monkeypatch.chdir(cwd)
    assert find_default_config(vdir / "a.mp4") is None
    (cwd / "surfcut.yaml").write_text("{}\n")
    assert find_default_config(vdir / "a.mp4").resolve() == (cwd / "surfcut.yaml").resolve()
    (vdir / "surfcut.yaml").write_text("{}\n")
    assert find_default_config(vdir / "a.mp4") == vdir / "surfcut.yaml"


def test_save_zone_keeps_comments_and_other_settings(tmp_path):
    from surfcut.config import save_zone
    p = tmp_path / "surfcut.yaml"
    p.write_text("# camera on the left\ndetection:\n  zone:\n    - [0.1, 0.1]\n    - [0.9, 0.1]\n"
                 "    - [0.5, 0.9]\n  conf: 0.25\n\n# names\nsurfers:\n  count: 3\n")
    save_zone(p, [[0, 0], [1, 0], [1, 1], [0, 1]])
    text = p.read_text()
    assert "# camera on the left" in text and "# names" in text
    cfg = load_config(p)
    assert cfg.detection.zone == [[0, 0], [1, 0], [1, 1], [0, 1]]
    assert cfg.detection.conf == 0.25 and cfg.surfers.count == 3


def test_save_zone_creates_or_adds_section(tmp_path):
    from surfcut.config import save_zone
    new = tmp_path / "new.yaml"
    save_zone(new, [[0, 0], [1, 0], [1, 1]])
    assert load_config(new).detection.zone == [[0, 0], [1, 0], [1, 1]]
    other = tmp_path / "other.yaml"
    other.write_text("surfers:\n  count: 2\n")
    save_zone(other, [[0, 0], [1, 0], [1, 1]])
    cfg = load_config(other)
    assert cfg.detection.zone == [[0, 0], [1, 0], [1, 1]] and cfg.surfers.count == 2


def test_clean_old_clips_keeps_renamed_clips(tmp_path):
    a, b = tmp_path / "20261110_surfer_1", tmp_path / "20261110_surfer_2_karolis"
    a.mkdir(); b.mkdir()
    (a / "2026-11-10-19-01-43_ride_001.mp4").touch()
    (a / "ride_002.mp4").touch()
    (b / "2026-11-10-19-05-59_ride_004.mp4").touch()
    (b / "2026-11-10-19-15-48_ride_022_good_snaps.mp4").touch()
    (tmp_path / "2026-11-10-19-01-43_ride_001.mp4").touch()  # top level: not a surfer folder
    clean_old_clips(tmp_path)
    assert not a.exists()  # emptied, so removed
    assert sorted(f.name for f in b.iterdir()) == ["2026-11-10-19-15-48_ride_022_good_snaps.mp4"]
    assert (tmp_path / "2026-11-10-19-01-43_ride_001.mp4").exists()
