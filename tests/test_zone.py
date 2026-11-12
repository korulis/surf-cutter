from surfcut.zone import insert_index, nearest_corner

SQUARE = [[0, 0], [100, 0], [100, 100], [0, 100]]


def test_nearest_corner_grabs_only_within_radius():
    assert nearest_corner(SQUARE, 3, 4, 10) == 0
    assert nearest_corner(SQUARE, 98, 97, 10) == 2
    assert nearest_corner(SQUARE, 50, 50, 10) is None


def test_nearest_corner_picks_closest_of_two():
    pts = [[0, 0], [8, 0]]
    assert nearest_corner(pts, 5, 0, 10) == 1


def test_new_corner_goes_into_nearest_side():
    assert insert_index(SQUARE, 50, -5) == 1    # top side: between 0 and 1
    assert insert_index(SQUARE, 105, 50) == 2   # right side
    assert insert_index(SQUARE, 50, 103) == 3   # bottom side
    assert insert_index(SQUARE, -5, 50) == 4    # left side (closing edge): appended


def test_without_polygon_corners_are_appended():
    assert insert_index([], 10, 10) == 0
    assert insert_index([[0, 0], [10, 0]], 5, 5) == 2
