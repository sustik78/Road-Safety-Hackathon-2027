"""Central settings for NazarDoori AI.

Change screening thresholds and model settings here.
"""

from __future__ import annotations

import os
import tempfile

APP_NAME = "NazarDoori AI"
TAGLINE = "Safer speeds on rural roads and highways (India)"

# --- Legal / safety text -----------------------------------------------------
DISCLAIMER = "Screening estimate, not a legal speed limit."
SAFETY_NOTE = "Film only in closed, traffic-free areas. Never film on a live road."

# --- Stopping distance model -------------------------------------------------
# D = 0.278 * V * t + V * V / (254 * f), with V in km/h and D in metres.
REACTION_TIME_S = 2.5

# IRC:66-1976 longitudinal friction factor table: (speed km/h, f).
FRICTION_TABLE = [
    (30.0, 0.40),
    (40.0, 0.38),
    (50.0, 0.37),
    (60.0, 0.36),
    (65.0, 0.36),
    (80.0, 0.35),
]
# Below the lowest table speed use the first value; at and above 80 km/h use 0.35.
FRICTION_LOW_SPEED = FRICTION_TABLE[0][0]
FRICTION_HIGH_SPEED = FRICTION_TABLE[-1][0]
FRICTION_HIGH_VALUE = FRICTION_TABLE[-1][1]

# Highest speed the solver will report, in km/h.
SPEED_SEARCH_MAX_KMH = 250.0

# --- Screening verdict thresholds -------------------------------------------
# Margin = (detection distance - stopping distance) / detection distance.
# Red: stopping distance exceeds detection distance.
# Amber: margin is under 20% (our own threshold, not a legal rule).
# Green: margin is 20% or more.
AMBER_MARGIN = 0.20

VERDICT_COLORS = {
    "red": "#c0392b",
    "amber": "#d68910",
    "green": "#1e8449",
    "insufficient": "#6b7280",
}

VERDICT_CODES = ("red", "amber", "green", "insufficient")

# --- Detection ---------------------------------------------------------------
MODEL_NAME = "yolo11n.pt"  # Ultralytics YOLO11 nano, COCO-pretrained (AGPL-3.0)
CONF_THRESHOLD = 0.25
RELIABLE_FRAMES = 5  # found in 5 consecutive frames = first reliable detection

# COCO class ids for the targets we support.
TARGET_CLASSES = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
}
TARGET_ORDER = ["person", "bicycle", "motorcycle", "car", "bus", "truck"]

# Model weights are cached outside the project folder.
WEIGHTS_DIR = os.environ.get(
    "NAZARDOORI_WEIGHTS_DIR",
    os.path.join(tempfile.gettempdir(), "NazarDoori_weights"),
)

# --- Spots -------------------------------------------------------------------
LIGHTING_OPTIONS = ["day", "dusk", "night"]

# --- Known failures (shown in the app and the report) ------------------------
KNOWN_FAILURES = [
    "Rain, fog and dust cut detection range and image contrast.",
    "Glare, low sun and headlight bloom can hide objects or create false ones.",
    "Curves, crests and slopes break the straight-line distance assumption.",
    "Motion blur, shaky video and low resolution can delay detection.",
    "Phone differences: lens, exposure, zoom and stabilisation change results between phones.",
    "The COCO-trained model cannot name objects outside its 80 classes, such as hand carts, tractor trolleys, bullock carts and animals. These are not detected.",
]
