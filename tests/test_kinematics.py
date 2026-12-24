import pytest

from nazardoori import config
from nazardoori.kinematics import (
    assess,
    classify,
    friction_coefficient,
    max_safe_speed,
    max_safe_speed_whole,
    stopping_distance,
)


def test_friction_table_values():
    assert friction_coefficient(20) == pytest.approx(0.40)
    assert friction_coefficient(30) == pytest.approx(0.40)
    assert friction_coefficient(40) == pytest.approx(0.38)
    assert friction_coefficient(50) == pytest.approx(0.37)
    assert friction_coefficient(60) == pytest.approx(0.36)
    assert friction_coefficient(65) == pytest.approx(0.36)
    assert friction_coefficient(80) == pytest.approx(0.35)
    assert friction_coefficient(120) == pytest.approx(0.35)


def test_friction_interpolates_between_table_points():
    assert friction_coefficient(35) == pytest.approx(0.39)
    assert friction_coefficient(45) == pytest.approx(0.375)
    assert friction_coefficient(62.5) == pytest.approx(0.36)
    assert friction_coefficient(70) == pytest.approx(0.36 - 0.01 * 5 / 15)
    assert friction_coefficient(75) == pytest.approx(0.35 + 0.01 * 5 / 15)


def test_stopping_distance_40_kmh_is_about_45_m():
    d = stopping_distance(40)
    assert 44.0 <= d <= 45.0
    assert d == pytest.approx(0.278 * 40 * config.REACTION_TIME_S + 40**2 / (254 * 0.38))


def test_stopping_distance_80_kmh_matches_the_specified_table():
    # The task brief expected "about 118 m" at 80 km/h. With the IRC:66-1976
    # friction table in config (f = 0.35 at 80 km/h) and t = 2.5 s, the stated
    # formula gives 127.6 m. 118 m only appears if f = 0.40 is used (118.6 m).
    d = stopping_distance(80)
    assert d == pytest.approx(55.6 + 6400 / (254 * 0.35), abs=1e-9)
    assert 127.4 <= d <= 127.8
    d_with_f_040 = 0.278 * 80 * config.REACTION_TIME_S + 80**2 / (254 * 0.40)
    assert 118.0 <= d_with_f_040 <= 119.0  # 118.6 m, shown for reference only


def test_stopping_distance_zero_and_bad_speed():
    assert stopping_distance(0) == 0.0
    with pytest.raises(ValueError):
        stopping_distance(-5)
    with pytest.raises(ValueError):
        stopping_distance(float("nan"))


def test_max_safe_speed_is_tight():
    for d in (20, 41.5, 60, 100, 150):
        v = max_safe_speed(d)
        assert stopping_distance(v) == pytest.approx(d, abs=1e-6)
        assert stopping_distance(v + 0.01) > d


def test_max_safe_speed_inverts_40_kmh():
    v = max_safe_speed(stopping_distance(40))
    assert v == pytest.approx(40, abs=1e-4)
    assert max_safe_speed_whole(stopping_distance(40)) == 40
    assert max_safe_speed_whole(stopping_distance(40) + 0.5) == 40


def test_max_safe_speed_none_and_zero():
    assert max_safe_speed(None) is None
    assert max_safe_speed(0) == 0.0
    assert max_safe_speed_whole(None) is None


def test_verdict_red_when_stopping_distance_exceeds_detection_distance():
    v = classify(100.0, stopping_distance(80), 80)
    assert v["status"] == "red"
    assert v["label"].startswith("RED")
    assert v["margin"] < 0


def test_verdict_amber_when_margin_under_threshold():
    v = classify(70.0, stopping_distance(50), 50)  # 61.4 m needed, 12.3% margin
    assert v["status"] == "amber"
    assert v["label"].startswith("AMBER")
    assert 0 < v["margin"] < config.AMBER_MARGIN


def test_verdict_green_when_margin_is_large_enough():
    v = classify(100.0, stopping_distance(50), 50)
    assert v["status"] == "green"
    assert v["label"].startswith("GREEN")


def test_verdict_threshold_is_configurable_and_exact():
    assert config.AMBER_MARGIN == 0.20
    dd = 100.0
    exact = dd * (1 - config.AMBER_MARGIN)  # 80 m -> margin exactly 20%
    assert classify(dd, exact)["status"] == "green"  # amber is "under 20%"
    assert classify(dd, exact + 0.001)["status"] == "amber"
    assert classify(dd, dd + 0.001)["status"] == "red"


def test_never_detected_is_insufficient_not_a_number():
    result = assess(None, 60)
    assert result["status"] == "insufficient"
    assert result["label"].lower().startswith("insufficient data")
    assert result["found"] is False
    assert result["detection_distance_m"] is None
    assert result["required_distance_m"] is None
    assert result["max_safe_speed_kmh"] is None
    assert result["margin"] is None


def test_assess_combines_formula_and_verdict():
    result = assess(70.0, 50)
    assert result["status"] == "amber"
    assert result["required_distance_m"] == pytest.approx(stopping_distance(50))
    assert result["max_safe_speed_kmh"] == pytest.approx(max_safe_speed(70.0))
    assert result["margin"] == pytest.approx((70.0 - stopping_distance(50)) / 70.0)

    red = assess(41.5, 60)
    assert red["status"] == "red"
    assert red["max_safe_speed_kmh"] < 60

    insufficient = assess(None, 50)
    assert insufficient["status"] == "insufficient"


def test_disclaimer_text_is_required_wording():
    assert config.DISCLAIMER == "Screening estimate, not a legal speed limit."
