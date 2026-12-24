"""DEMO DATA for NazarDoori AI.

Every row here is DEMO DATA: made-up spots and results for testing the map,
CSV export and report. They are not real measurements or real locations.
"""

from __future__ import annotations

from . import config
from .kinematics import classify, max_safe_speed, stopping_distance


def _demo_row(location_name, lat, lon, lighting, target, road_speed, det_time, det_dist, confidence, notes):
    status = classify(det_dist, stopping_distance(road_speed) if det_dist is not None else None, road_speed)
    required = stopping_distance(road_speed) if det_dist is not None else None
    vmax = max_safe_speed(det_dist) if det_dist is not None else None
    margin = status.get("margin")
    return {
        "added_at": "demo",
        "location_name": location_name,
        "latitude": lat,
        "longitude": lon,
        "lighting": lighting,
        "target": target,
        "road_speed_kmh": float(road_speed),
        "verdict_code": status["status"],
        "verdict": status["label"],
        "detection_time_s": det_time,
        "detection_distance_m": det_dist,
        "stopping_distance_m": required,
        "max_safe_speed_kmh": vmax,
        "margin_pct": round(margin * 100, 1) if margin is not None else None,
        "confidence": confidence,
        "frames_required": config.RELIABLE_FRAMES,
        "notes": notes,
        "model": config.MODEL_NAME,
        "is_demo": True,
        "disclaimer": config.DISCLAIMER,
    }


DEMO_COLUMNS = [
    "added_at",
    "location_name",
    "latitude",
    "longitude",
    "lighting",
    "target",
    "road_speed_kmh",
    "verdict_code",
    "verdict",
    "detection_time_s",
    "detection_distance_m",
    "stopping_distance_m",
    "max_safe_speed_kmh",
    "margin_pct",
    "confidence",
    "frames_required",
    "notes",
    "model",
    "is_demo",
    "disclaimer",
]

# DEMO DATA - made-up values, not real measurements.
DEMO_SPOTS = [
    _demo_row(
        "DEMO DATA · SH-12 school approach, Nagpur (demo data)",
        21.1458, 79.0882, "night", "person", 60, 2.4, 41.5, 0.71,
        "Demo data only. Child near the edge at night.",
    ),
    _demo_row(
        "DEMO DATA · MDR-7 canal bridge, Wardha (demo data)",
        20.7453, 78.6022, "dusk", "motorcycle", 50, 3.1, 68.0, 0.63,
        "Demo data only. Two-wheeler pulling out near the bridge.",
    ),
    _demo_row(
        "DEMO DATA · NH-44 bypass, Nagpur (demo data)",
        21.0570, 79.0520, "day", "truck", 80, 5.8, 112.0, 0.82,
        "Demo data only. Parked truck partly on the shoulder.",
    ),
    _demo_row(
        "DEMO DATA · Village road near temple, Bhandara (demo data)",
        21.1710, 79.6550, "day", "bicycle", 40, 1.9, 60.0, 0.58,
        "Demo data only. Cyclist crossing near the temple entrance.",
    ),
    _demo_row(
        "DEMO DATA · ZP road near market, Amravati (demo data)",
        20.9320, 77.7523, "night", "person", 50, None, None, None,
        "Demo data only. Target not detected reliably; insufficient data.",
    ),
]
