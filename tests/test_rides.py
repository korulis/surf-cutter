from surfcut.config import DEFAULT_ZONE, RideConfig
from surfcut.rides import find_rides, point_in_polygon

ZONE = [[0, 0.4], [1, 0.4], [1, 1], [0, 1]]  # lower 60% of the frame
CFG = RideConfig(pre_roll=2, post_roll=2, gap_merge=1.0, min_duration=1.5, max_jump=0.1,
                 max_speed=0.8)


def track(tid, t0, t1, x=0.5, y=0.8, fps=5, dx=0.0):
    """Synthetic detections for one track: a 0.1x0.2 box whose foot is at (x, y)."""
    out = []
    n = int(round((t1 - t0) * fps))
    for i in range(n + 1):
        t = t0 + i / fps
        cx = x + dx * i
        out.append([round(t, 3), tid, cx - 0.05, y - 0.2, cx + 0.05, y, 0.9])
    return out


def test_point_in_polygon():
    assert point_in_polygon(0.5, 0.5, ZONE)
    assert not point_in_polygon(0.5, 0.3, ZONE)
    assert point_in_polygon(0.5, 0.7, DEFAULT_ZONE)
    assert not point_in_polygon(0.5, 0.3, DEFAULT_ZONE)


def test_single_ride_with_padding():
    rides = find_rides(track(1, 10, 20), ZONE, 100, CFG)
    assert len(rides) == 1
    r = rides[0]
    assert (r.start, r.end) == (10, 20)
    assert (r.clip_start, r.clip_end) == (8, 22)


def test_people_outside_zone_ignored():
    dets = track(1, 0, 50, y=0.35) + track(2, 10, 20)
    rides = find_rides(dets, ZONE, 100, CFG)
    assert len(rides) == 1 and rides[0].start == 10


def test_short_gap_merged_long_gap_split():
    dets = track(1, 10, 15) + track(1, 15.8, 20) + track(1, 25, 30)
    rides = find_rides(dets, ZONE, 100, CFG)
    assert [(r.start, r.end) for r in rides] == [(10, 20), (25, 30)]


def test_min_duration_drops_blips():
    dets = track(1, 10, 11) + track(2, 30, 40)
    rides = find_rides(dets, ZONE, 100, CFG)
    assert [(r.start, r.end) for r in rides] == [(30, 40)]


def test_fast_moving_rider_stays_one_ride():
    # Rider crosses the wave at 0.5 frame widths per second, missed for 0.6 s mid-ride.
    dets = track(1, 10, 11, x=0.1, dx=0.1) + track(2, 11.6, 13, x=0.9, dx=-0.1)
    rides = find_rides(dets, ZONE, 100, CFG)
    assert len(rides) == 1
    assert (rides[0].start, rides[0].end) == (10, 13)


def test_next_surfer_far_away_is_new_ride():
    # Previous surfer flushed out bottom-left, next surfer drops in top-right.
    dets = track(1, 10, 15, x=0.1, y=0.95) + track(2, 15.4, 25, x=0.9, y=0.45)
    rides = find_rides(dets, ZONE, 100, CFG)
    assert len(rides) == 2


def test_back_to_back_overlapping_riders_are_separate():
    dets = track(1, 10, 20, x=0.3) + track(2, 19, 30, x=0.8)
    rides = find_rides(dets, ZONE, 100, CFG)
    assert len(rides) == 2


def test_clamped_to_video_edges():
    dets = track(1, 0.5, 5) + track(2, 95, 99.8)
    rides = find_rides(dets, ZONE, 100, CFG)
    assert rides[0].clip_start == 0
    assert rides[-1].clip_end == 100


def test_min_box_height_filters_small_boxes():
    dets = track(1, 10, 20)  # boxes are 0.2 tall
    assert find_rides(dets, ZONE, 100, CFG, min_box_height=0.25) == []
    assert len(find_rides(dets, ZONE, 100, CFG, min_box_height=0.1)) == 1


def test_ids_are_sequential_by_start():
    dets = track(5, 50, 60) + track(3, 10, 20)
    rides = find_rides(dets, ZONE, 100, CFG)
    assert [(r.id, r.start) for r in rides] == [(1, 10), (2, 50)]


def test_duplicate_box_does_not_split_ride():
    dets = track(1, 10, 20, x=0.5)
    # A second, slightly offset box on the same person for one frame mid-ride.
    dets.append([15.0, -1, 0.46, 0.58, 0.56, 0.77, 0.5])
    rides = find_rides(dets, ZONE, 100, CFG)
    assert len(rides) == 1
    assert (rides[0].start, rides[0].end) == (10, 20)


def test_passerby_in_front_of_camera_ignored():
    dets = track(1, 10, 20, x=0.5)
    # Someone walking past the camera: a huge box whose bottom lands near the rider.
    dets += [[t, -1, 0.40, 0.05, 0.62, 0.81, 0.9] for t in (14.0, 14.2, 14.4)]
    rides = find_rides(dets, ZONE, 100, CFG, max_box_height=0.55)
    assert len(rides) == 1
    assert all(b[3] - b[1] <= 0.55 for _, b, _ in rides[0].samples)


def test_default_gap_bridges_short_detection_dropout():
    cfg = RideConfig(pre_roll=0, post_roll=0)  # defaults: gap_merge 1.8
    dets = track(1, 10, 20, x=0.3) + track(1, 21.6, 30, x=0.35)  # 1.6 s unseen in spray
    assert len(find_rides(dets, ZONE, 100, cfg)) == 1


def test_far_rider_after_short_gap_is_new_ride():
    cfg = RideConfig(pre_roll=0, post_roll=0)
    # Previous surfer last seen at x 0.8; next one drops in at x 0.2 1.4 s later.
    dets = track(1, 10, 20, x=0.8) + track(2, 21.4, 30, x=0.2)
    assert len(find_rides(dets, ZONE, 100, cfg)) == 2


def test_boxes_cut_off_by_the_frame_bottom_are_ignored():
    # a spectator by the camera: box runs off the bottom edge, "foot point" inside the zone
    dets = [[t / 5, -1, 0.40, 0.55, 0.55, 0.99, 0.9] for t in range(50)]
    assert len(find_rides(dets, ZONE, 100, CFG)) == 1
    assert find_rides(dets, ZONE, 100, CFG, max_box_bottom=0.97) == []


def test_default_gap_does_not_bridge_into_next_surfer():
    # Next surfer drops in 2.0 s after the previous one was last seen, 0.24 frame widths away.
    cfg = RideConfig(pre_roll=0, post_roll=0)
    dets = track(1, 10, 20, x=0.5) + track(2, 22.0, 30, x=0.74)
    assert len(find_rides(dets, ZONE, 100, cfg)) == 2


def _box(t, fx, fy, h, conf, w=0.1):
    return [t, -1, fx - w / 2, fy - h, fx + w / 2, fy, conf]


def test_weak_fragment_next_to_close_up_rider_does_not_split_the_ride():
    # Close camera (2026-12-11): a fast turn gives a weak fragment box behind the rider,
    # nearer the last position than the real box; it used to steal the link and split
    # the ride in two.
    cfg = RideConfig(pre_roll=0, post_roll=0)
    feet = [(0.17, 0.55)] * 10 + [(0.20, 0.56), (0.23, 0.56), (0.26, 0.60), (0.34, 0.61),
                                  (0.44, 0.58), (0.53, 0.52), (0.61, 0.46), (0.68, 0.47),
                                  (0.73, 0.48)]
    dets = [_box(10 + i * 0.2, x, y, 0.28, 0.9) for i, (x, y) in enumerate(feet)]
    dets.append(_box(12.6, 0.21, 0.59, 0.16, 0.22))  # fragment, same frame as (0.34, 0.61)
    dets += [_box(13.8 + i * 0.2, 0.73 + i * 0.01, 0.48, 0.28, 0.9) for i in range(10)]
    assert len(find_rides(dets, ZONE, 100, cfg)) == 1


def test_passer_by_box_does_not_hide_rider_next_to_it():
    # A big confident box of someone walking by the camera must not suppress a real rider
    # within its body height when the rider's box isn't much weaker.
    cfg = RideConfig(pre_roll=0, post_roll=0, min_duration=0.5)
    rider = [_box(10 + i * 0.2, 0.72, 0.79, 0.11, 0.46) for i in range(10)]
    walker = [_box(10 + i * 0.2, 0.85, 0.99, 0.34, 0.72, w=0.3) for i in range(10)]
    rides = find_rides(rider + walker, ZONE, 100, cfg)
    assert any(abs(b[0] + 0.05 - 0.72) < 1e-6 for r in rides for _, b, _ in r.samples)
