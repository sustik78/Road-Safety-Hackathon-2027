"""Distance interpolation from user-tagged distance markers."""

from __future__ import annotations

import numpy as np


def prepare_markers(times_s, distances_m):
    """Validate and sort marker pairs.

    Returns (times, distances) as float arrays sorted by time.
    Raises ValueError with a user-readable message on bad input.
    """
    times_raw = list(times_s)
    dists_raw = list(distances_m)
    if len(times_raw) != len(dists_raw):
        raise ValueError("Each marker needs one time and one distance.")
    if len(times_raw) < 2:
        raise ValueError("Add at least two distance markers so the distance can be interpolated.")

    times = np.asarray(times_raw, dtype=float)
    dists = np.asarray(dists_raw, dtype=float)
    if not (np.all(np.isfinite(times)) and np.all(np.isfinite(dists))):
        raise ValueError("Marker times and distances must be numbers.")
    if np.any(times < 0):
        raise ValueError("Marker times cannot be negative.")
    if np.any(dists <= 0):
        raise ValueError("Marker distances must be greater than zero.")

    order = np.argsort(times, kind="stable")
    times = times[order]
    dists = dists[order]
    if np.any(np.diff(times) <= 0):
        raise ValueError("Marker times must be different. Two markers have the same time.")
    return times, dists


def interpolate_distance(times_s, distances_m, t_query_s, assume_sorted: bool = False):
    """Return (distance_m, in_range) at a time between distance markers.

    Distances are linearly interpolated between markers. Outside the marker
    time range the distance is held at the nearest marker and in_range is False.
    """
    if not assume_sorted:
        times, dists = prepare_markers(times_s, distances_m)
    else:
        times = np.asarray(times_s, dtype=float)
        dists = np.asarray(distances_m, dtype=float)
        if len(times) < 2 or len(times) != len(dists):
            raise ValueError("Add at least two distance markers.")
    t = float(t_query_s)
    if not np.isfinite(t):
        raise ValueError("Query time must be a finite number.")
    in_range = bool(times[0] <= t <= times[-1])
    value = float(np.interp(t, times, dists))
    return value, in_range
