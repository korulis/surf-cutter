import numpy as np
import pytest

from surfcut.identify import assign_surfers
from surfcut.rides import Ride

DIM = 4


def ride(rid, start, end, det):
    return Ride(start=start, end=end, samples=[(start, (0, 0, 1, 1), det)],
                clip_start=start - 2, clip_end=end + 2, id=rid)


def setup():
    # Signature per detection: A looks like e0, A lying like e1, B like e2.
    sigs = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0],
                     [0.9, 0.1, 0, 0], [0.1, 0.9, 0, 0], [0, 0.1, 0.9, 0]], np.float32)
    rides = [ride(1, 10, 20, 0), ride(2, 30, 40, 1), ride(3, 50, 60, 2),
             ride(4, 70, 80, 3), ride(5, 90, 100, 4), ride(6, 110, 120, 5)]
    return rides, sigs


def test_rides_go_to_nearest_example_and_person_can_have_two_looks():
    rides, sigs = setup()
    assign_surfers(rides, sigs, 6, {"Ann": ["00:15", 35], "Bob": ["0:55"]})
    assert [r.surfer for r in rides] == ["Ann", "Ann", "Bob", "Ann", "Ann", "Bob"]


def test_overlapping_clips_pick_the_ride_in_progress():
    rides, sigs = setup()
    rides[1].clip_start = 19  # ride 2's clip overlaps ride 1's post-roll
    assign_surfers(rides, sigs, 6, {"Ann": [21], "Bob": [55]})
    assert rides[0].surfer == "Ann"


def test_unknown_time_raises():
    rides, sigs = setup()
    with pytest.raises(ValueError, match="no ride at 99:00"):
        assign_surfers(rides, sigs, 6, {"Ann": ["99:00"]})


def test_same_ride_for_two_people_raises():
    rides, sigs = setup()
    with pytest.raises(ValueError, match="both"):
        assign_surfers(rides, sigs, 6, {"Ann": [15], "Bob": [16]})
