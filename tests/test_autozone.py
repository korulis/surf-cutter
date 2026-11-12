import cv2
import numpy as np
import pytest

from surfcut.autozone import crest_line, find_sides, guess_back, inset, polygon
from surfcut.config import load_config
from surfcut.rides import point_in_polygon

W, H = 640, 360
BEIGE = (150, 170, 190)  # BGR: deck and floor
WALL = (170, 60, 20)     # BGR: saturated blue
WATER = (200, 170, 90)   # BGR: lighter cyan-blue


def pool_image(left=((0, 0.70), (0.30, 0.35)), right=((1, 0.70), (0.70, 0.35)), bottom=0.92):
    """Beige hall; a blue pool between two slanted ledges, back wall at y=0.3."""
    img = np.full((H, W, 3), BEIGE, np.uint8)
    px = lambda x, y: (int(x * W), int(y * H))
    (lx0, ly0), (lx1, ly1) = left
    (rx0, ry0), (rx1, ry1) = right
    pool = np.array([px(lx0, bottom), px(lx0, ly0), px(lx1, ly1), px(lx1, 0.30), px(rx1, 0.30),
                     px(rx1, ry1), px(rx0, ry0), px(rx0, bottom)], np.int32)
    cv2.fillPoly(img, [pool], WALL)
    water = np.array([px(0.15, bottom), px(0.33, 0.45), px(0.67, 0.45), px(0.85, bottom)], np.int32)
    cv2.fillPoly(img, [water], WATER)
    return img


def x_at(line, y):
    a, b = line
    return a * y + b


def test_finds_ledges_and_near_edge():
    s = find_sides(pool_image())
    assert s is not None
    # left ledge from (0, 0.70) to (0.30, 0.35); right mirrored
    assert x_at(s.left, 0.70) == pytest.approx(0.0, abs=0.02)
    assert x_at(s.left, 0.35) == pytest.approx(0.30, abs=0.02)
    assert x_at(s.right, 0.70) == pytest.approx(1.0, abs=0.02)
    assert x_at(s.right, 0.35) == pytest.approx(0.70, abs=0.02)
    assert s.bottom == pytest.approx(0.92, abs=0.02)


def test_no_pool_found_in_a_beige_room():
    assert find_sides(np.full((H, W, 3), BEIGE, np.uint8)) is None


def test_zone_keeps_inside_the_ledges_and_above_the_near_edge():
    s = find_sides(pool_image())
    zone = polygon(inset(s), guess_back(s))
    assert point_in_polygon(0.5, 0.7, zone)          # middle of the wave
    assert not point_in_polygon(0.02, 0.69, zone)    # on the left wall, by the ledge
    assert not point_in_polygon(0.5, 0.97, zone)     # near-side floor
    assert not point_in_polygon(0.5, 0.25, zone)     # behind the back wall


def test_crest_is_where_the_count_levels_off():
    # back of the pool first: people behind the wave inflate the count, then it settles
    backs = [0.30 + 0.01 * i for i in range(15)]
    counts = [160, 165, 170, 150, 120, 95, 80, 72, 70, 70, 71, 70, 69, 75, 90]
    assert crest_line(backs, counts) == pytest.approx(0.37)


def test_zone_defaults_to_auto_and_rejects_bad_values(tmp_path):
    assert load_config(None).detection.zone == "auto"
    bad = tmp_path / "bad.yaml"
    bad.write_text("detection:\n  zone: [[0, 0], [1, 1]]\n")
    with pytest.raises(ValueError):
        load_config(bad)
