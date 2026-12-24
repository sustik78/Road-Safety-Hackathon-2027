"""Stopping distance, speed solver and screening verdict.

Formula (V in km/h, D in metres, f from IRC:66-1976):

    D = 0.278 * V * t + V * V / (254 * f)
"""

from __future__ import annotations

import math

from . import config


def _check_speed(speed_kmh: float) -> float:
    v = float(speed_kmh)
    if not math.isfinite(v) or v < 0:
        raise ValueError("Speed must be a finite number of 0 km/h or more.")
    return v


def friction_coefficient(speed_kmh: float) -> float:
    """Return f for a speed in km/h, interpolated from the IRC:66-1976 table."""
    v = _check_speed(speed_kmh)
    table = config.FRICTION_TABLE
    if v <= config.FRICTION_LOW_SPEED:
        return table[0][1]
    if v >= config.FRICTION_HIGH_SPEED:
        return config.FRICTION_HIGH_VALUE
    for (v0, f0), (v1, f1) in zip(table, table[1:]):
        if v0 <= v <= v1:
            if v1 == v0:
                return f0
            return f0 + (f1 - f0) * (v - v0) / (v1 - v0)
    return config.FRICTION_HIGH_VALUE


def stopping_distance(speed_kmh: float) -> float:
    """Total stopping distance in metres (reaction + braking)."""
    v = _check_speed(speed_kmh)
    if v == 0:
        return 0.0
    f = friction_coefficient(v)
    return 0.278 * v * config.REACTION_TIME_S + (v * v) / (254.0 * f)


def max_safe_speed(detection_distance_m):
    """Largest speed (km/h) whose stopping distance fits in the detection distance.

    Returns None when the detection distance is None (never detected).
    Returns 0.0 when the detection distance is zero or less.
    """
    if detection_distance_m is None:
        return None
    d = float(detection_distance_m)
    if not math.isfinite(d):
        raise ValueError("Detection distance must be a finite number.")
    if d <= 0:
        return 0.0
    hi = config.SPEED_SEARCH_MAX_KMH
    if stopping_distance(hi) <= d:
        return hi
    lo = 0.0
    # Stopping distance rises with speed, so bisection is safe.
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if stopping_distance(mid) <= d:
            lo = mid
        else:
            hi = mid
    candidate = round(lo, 9)
    if stopping_distance(candidate) <= d:
        return candidate
    return lo


def classify(detection_distance_m, required_distance_m, road_speed_kmh=None) -> dict:
    """Classify a result as red, amber, green or insufficient."""
    colors = config.VERDICT_COLORS
    if detection_distance_m is None or required_distance_m is None:
        return {
            "status": "insufficient",
            "label": "INSUFFICIENT DATA",
            "detail": "The target was not reliably detected, so no speed result is given.",
            "color": colors["insufficient"],
            "margin": None,
        }

    dd = float(detection_distance_m)
    req = float(required_distance_m)
    speed_text = f"At {float(road_speed_kmh):g} km/h" if road_speed_kmh is not None else "At this speed"

    if dd <= 0:
        margin = None
        status = "red"
        label = "RED - stopping distance exceeds detection distance"
        detail = f"{speed_text} you need {req:.1f} m to stop, but the target was at 0.0 m or less when detected."
    else:
        margin = (dd - req) / dd
        if req > dd + 1e-9:
            status = "red"
            label = "RED - stopping distance exceeds detection distance"
            detail = (
                f"{speed_text} you need {req:.1f} m to stop, "
                f"but the hazard was first reliably detected at {dd:.1f} m."
            )
        elif margin < config.AMBER_MARGIN - 1e-9:
            status = "amber"
            label = f"AMBER - margin under {round(config.AMBER_MARGIN * 100)}%"
            detail = (
                f"{speed_text} you need {req:.1f} m and detect the hazard at {dd:.1f} m. "
                f"The margin is {margin * 100:.0f}%, under our {round(config.AMBER_MARGIN * 100)}% threshold."
            )
        else:
            status = "green"
            label = "GREEN - margin is adequate"
            detail = (
                f"{speed_text} you need {req:.1f} m and detect the hazard at {dd:.1f} m. "
                f"The margin is {margin * 100:.0f}%."
            )

    return {"status": status, "label": label, "detail": detail, "color": colors[status], "margin": margin}


def assess(detection_distance_m, road_speed_kmh: float) -> dict:
    """Full screening result for a detection distance and a usual road speed."""
    speed = _check_speed(road_speed_kmh)
    if detection_distance_m is None:
        base = classify(None, None, speed)
        result = dict(base)
        result.update(
            {
                "found": False,
                "road_speed_kmh": speed,
                "detection_distance_m": None,
                "required_distance_m": None,
                "max_safe_speed_kmh": None,
                "threshold": config.AMBER_MARGIN,
            }
        )
        return result

    dd = float(detection_distance_m)
    required = stopping_distance(speed)
    vmax = max_safe_speed(dd)
    base = classify(dd, required, speed)
    result = dict(base)
    result.update(
        {
            "found": True,
            "road_speed_kmh": speed,
            "detection_distance_m": dd,
            "required_distance_m": required,
            "max_safe_speed_kmh": vmax,
            "threshold": config.AMBER_MARGIN,
        }
    )
    return result


def max_safe_speed_whole(detection_distance_m):
    """Whole km/h value to display (rounded down), or None."""
    vmax = max_safe_speed(detection_distance_m)
    if vmax is None:
        return None
    return int(math.floor(vmax))
