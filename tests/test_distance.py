import pytest

from nazardoori.distance import interpolate_distance, prepare_markers


def test_linear_interpolation_between_markers():
    times = [0, 2, 4, 6]
    dists = [90, 66, 44, 24]
    assert interpolate_distance(times, dists, 3.0) == pytest.approx((55.0, True))
    assert interpolate_distance(times, dists, 1.0) == pytest.approx((78.0, True))
    assert interpolate_distance(times, dists, 0.0) == pytest.approx((90.0, True))
    assert interpolate_distance(times, dists, 6.0) == pytest.approx((24.0, True))


def test_outside_marker_range_is_flagged_and_held_at_nearest_marker():
    times = [1, 3, 5]
    dists = [80, 50, 20]
    dist, in_range = interpolate_distance(times, dists, 0.0)
    assert dist == pytest.approx(80.0)
    assert in_range is False
    dist, in_range = interpolate_distance(times, dists, 6.0)
    assert dist == pytest.approx(20.0)
    assert in_range is False


def test_unsorted_markers_are_sorted():
    t_sorted, d_sorted = prepare_markers([6, 0, 4], [24, 90, 44])
    assert list(t_sorted) == [0, 4, 6]
    assert list(d_sorted) == [90, 44, 24]
    dist, in_range = interpolate_distance([6, 0, 4], [24, 90, 44], 2.0)
    assert dist == pytest.approx(67.0)  # 0 s -> 90 m, 4 s -> 44 m, so 2 s -> 67 m
    assert in_range is True


def test_prepare_markers_rejects_bad_input():
    with pytest.raises(ValueError):
        prepare_markers([0], [80])
    with pytest.raises(ValueError):
        prepare_markers([], [])
    with pytest.raises(ValueError):
        prepare_markers([0, 0], [80, 50])
    with pytest.raises(ValueError):
        prepare_markers([0, 2], [80, -5])
    with pytest.raises(ValueError):
        prepare_markers([0, 2], [80, 0])
    with pytest.raises(ValueError):
        prepare_markers([-1, 2], [80, 50])
    with pytest.raises(ValueError):
        prepare_markers([0, float("nan")], [80, 50])
    with pytest.raises(ValueError):
        prepare_markers([0, 2], [80])
