import numpy as np
import pytest

from surfcut.config import SurferConfig
from surfcut.identify import UNSORTED, assign_surfers, group_rides
from surfcut.rides import Ride

DIM = 4


def ride(rid, start, end, det):
    return Ride(start=start, end=end, samples=[(start, (0, 0, 1, 1), det)],
                clip_start=start - 2, clip_end=end + 2, id=rid)


def named(people):
    # Colour features, no junk check: these tests are about the example matching.
    return SurferConfig(feature="colour", people=people, junk_distance=0)


def setup():
    # Signature per detection: A looks like e0, A lying like e1, B like e2.
    sigs = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0],
                     [0.9, 0.1, 0, 0], [0.1, 0.9, 0, 0], [0, 0.1, 0.9, 0]], np.float32)
    rides = [ride(1, 10, 20, 0), ride(2, 30, 40, 1), ride(3, 50, 60, 2),
             ride(4, 70, 80, 3), ride(5, 90, 100, 4), ride(6, 110, 120, 5)]
    return rides, sigs


def test_rides_go_to_nearest_example_and_person_can_have_two_looks():
    rides, sigs = setup()
    assign_surfers(rides, sigs, named({"Ann": ["00:15", 35], "Bob": ["0:55"]}))
    assert [r.surfer for r in rides] == ["Ann", "Ann", "Bob", "Ann", "Ann", "Bob"]


def test_overlapping_clips_pick_the_ride_in_progress():
    rides, sigs = setup()
    rides[1].clip_start = 19  # ride 2's clip overlaps ride 1's post-roll
    assign_surfers(rides, sigs, named({"Ann": [21], "Bob": [55]}))
    assert rides[0].surfer == "Ann"


def test_unknown_time_raises():
    rides, sigs = setup()
    with pytest.raises(ValueError, match="no ride at 99:00"):
        assign_surfers(rides, sigs, named({"Ann": ["99:00"]}))


def test_same_ride_for_two_people_raises():
    rides, sigs = setup()
    with pytest.raises(ValueError, match="both"):
        assign_surfers(rides, sigs, named({"Ann": [15], "Bob": [16]}))


def blobs(centres, per, spread=0.05, seed=0):
    rng = np.random.default_rng(seed)
    return np.vstack([c + rng.normal(0, spread, (per, len(c))) for c in centres])


def test_outliers_go_to_unsorted_instead_of_taking_a_surfer_group():
    centres = np.eye(8)[:5] * 3
    feats = np.vstack([blobs(centres, 8), [[0, 0, 0, 0, 0, 9, 0, 0]], [[0, 0, 0, 0, 0, 0, 0, 9]]])
    labels = group_rides(feats, count=6)
    assert len(set(labels[:40])) == 5 and -1 not in labels[:40]
    for k in range(5):  # each blob is one surfer
        assert len(set(labels[k * 8:(k + 1) * 8])) == 1
    assert list(labels[40:]) == [-1, -1]


def test_small_junk_group_does_not_merge_two_surfers():
    feats = np.vstack([blobs(np.eye(6)[:2] * 3, 12), blobs([np.eye(6)[5] * 3], 3, seed=1)])
    labels = group_rides(feats, count=3)
    assert labels[0] != labels[12]  # the two surfers stay apart
    assert list(labels[24:]) == [-1, -1, -1]


def test_reid_feature_is_used_when_available():
    # Colour says rides 2 and 3 look alike; re-ID says 1 and 3 are the same person.
    sigs = np.array([[1, 0], [0, 1], [0, 1]], np.float32)
    reid = np.array([[1, 0], [0, 1], [1, 0]], np.float32)
    rides = [ride(1, 10, 20, 0), ride(2, 30, 40, 1), ride(3, 50, 60, 2)]
    cfg = SurferConfig(people={"Ann": [15], "Bob": [35]}, junk_distance=0)
    assign_surfers(rides, sigs, cfg, reid)
    assert [r.surfer for r in rides] == ["Ann", "Bob", "Ann"]
    assign_surfers(rides, sigs, cfg, None)  # no re-ID cache: colour fallback
    assert [r.surfer for r in rides] == ["Ann", "Bob", "Bob"]


def test_named_mode_sends_far_rides_to_unsorted():
    reid = np.vstack([blobs(np.eye(4)[:2] * 3, 6), [[0, 0, 0, 9]]]).astype(np.float32)
    sigs = np.ones((13, 2), np.float32)
    rides = [ride(i + 1, 10 * i + 10, 10 * i + 15, i) for i in range(13)]
    cfg = SurferConfig(people={"Ann": [10], "Bob": [70]})
    assign_surfers(rides, sigs, cfg, reid)
    assert rides[12].surfer == UNSORTED
    assert {r.surfer for r in rides[:6]} == {"Ann"} and {r.surfer for r in rides[6:12]} == {"Bob"}
