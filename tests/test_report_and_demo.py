import numpy as np

from nazardoori import config
from nazardoori.demo_data import DEMO_COLUMNS, DEMO_SPOTS
from nazardoori.fixes import suggest_fixes
from nazardoori.kinematics import assess, stopping_distance
from nazardoori.mapview import build_map
from nazardoori.report import SPOT_COLUMNS, build_report_pdf, spots_to_csv


def _sample_report(is_demo=False, frame_rgb=None):
    result = assess(70.0, 50)
    return {
        "generated_at": "2026-01-01T10:00",
        "location_name": "Test spot <school>",
        "latitude": 20.9,
        "longitude": 77.7,
        "lighting": "dusk",
        "target": "person",
        "road_speed_kmh": 50,
        "verdict_code": result["status"],
        "verdict_label": result["label"],
        "verdict_detail": result["detail"],
        "detection_time_s": 3.2,
        "detection_distance_m": 70.0,
        "stopping_distance_m": result["required_distance_m"],
        "max_safe_speed_kmh": result["max_safe_speed_kmh"],
        "margin_pct": result["margin"] * 100,
        "frames_required": config.RELIABLE_FRAMES,
        "confidence_threshold": config.CONF_THRESHOLD,
        "notes": "Unit test note",
        "model": config.MODEL_NAME,
        "fixes": suggest_fixes("person", "dusk", result["status"]),
        "is_demo": is_demo,
    }, frame_rgb


def test_fixes_cover_all_required_categories():
    fixes = suggest_fixes("person", "night", "red")
    text = " ".join(f["title"] + " " + f["detail"] for f in fixes).lower()
    for word in ("reflector", "light", "warning sign", "marking", "speed calming"):
        assert word in text
    assert "Lighting" in {f["title"] for f in fixes}


def test_fixes_for_insufficient_do_not_claim_a_good_result():
    fixes = suggest_fixes("car", "day", "insufficient")
    assert fixes
    assert fixes[0]["priority"] == "High"
    assert "unknown" in fixes[0]["detail"].lower()


def test_demo_data_is_labelled_and_covers_all_verdicts():
    assert len(DEMO_SPOTS) >= 4
    for row in DEMO_SPOTS:
        assert row["is_demo"] is True
        assert "demo data" in row["location_name"].lower()
    assert {"red", "amber", "green", "insufficient"} <= {row["verdict_code"] for row in DEMO_SPOTS}
    insufficient = [r for r in DEMO_SPOTS if r["verdict_code"] == "insufficient"]
    assert all(r["detection_distance_m"] is None and r["max_safe_speed_kmh"] is None for r in insufficient)


def test_demo_rows_match_kinematics():
    for row in DEMO_SPOTS:
        if row["detection_distance_m"] is None:
            continue
        assert row["stopping_distance_m"] == pytest_approx(stopping_distance(row["road_speed_kmh"]))


def pytest_approx(value):
    import pytest

    return pytest.approx(value)


def test_spots_csv_has_columns_and_disclaimer():
    csv_text = spots_to_csv(DEMO_SPOTS)
    header = csv_text.splitlines()[0].split(",")
    assert header == SPOT_COLUMNS
    assert config.DISCLAIMER in csv_text
    assert csv_text.count("True") >= len(DEMO_SPOTS)  # is_demo column
    empty = spots_to_csv([])
    assert empty.splitlines()[0].split(",") == SPOT_COLUMNS


def test_map_renders_with_osm_and_demo_label():
    rendered = build_map(DEMO_SPOTS).get_root().render()
    assert "openstreetmap" in rendered.lower()
    assert "DEMO DATA" in rendered
    assert "Screening estimate, not a legal speed limit." in rendered


def test_report_pdf_is_one_page_with_disclaimer_and_demo_label():
    report, frame = _sample_report(is_demo=True)
    pdf = build_report_pdf(report, frame_rgb=frame)
    assert pdf.startswith(b"%PDF")
    assert b"/Count 1" in pdf
    assert b"Screening estimate, not a legal speed limit." in pdf
    assert b"DEMO DATA" in pdf
    assert b"Suggested fixes" in pdf


def test_report_pdf_with_image_stays_one_page():
    frame_rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    report, _ = _sample_report(is_demo=False)
    pdf = build_report_pdf(report, frame_rgb=frame_rgb)
    assert pdf.startswith(b"%PDF")
    assert b"/Count 1" in pdf

    insufficient, _ = _sample_report(is_demo=False)
    insufficient.update(
        verdict_code="insufficient",
        verdict_label="INSUFFICIENT DATA",
        verdict_detail="The target was not reliably detected, so no speed result is given.",
        detection_time_s=None,
        detection_distance_m=None,
        stopping_distance_m=None,
        max_safe_speed_kmh=None,
        margin_pct=None,
    )
    pdf = build_report_pdf(insufficient)
    assert pdf.startswith(b"%PDF")
    assert b"/Count 1" in pdf
    assert b"Insufficient data" in pdf


def test_demo_columns_match_report_columns():
    assert DEMO_COLUMNS == SPOT_COLUMNS
