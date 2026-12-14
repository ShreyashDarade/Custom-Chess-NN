"""SkillCalibrator: MLE performance rating, CI, damped nudging, persistence, idempotency."""

from __future__ import annotations

import math

import pytest

from chess_ml.inference.calibration import SkillCalibrator, expected_score, mle_performance_rating


def test_expected_score_symmetry():
    assert expected_score(1500, 1500) == pytest.approx(0.5)
    assert expected_score(1900, 1500) == pytest.approx(1 / (1 + 10 ** (-1)))
    assert expected_score(1500, 1700) + expected_score(1700, 1500) == pytest.approx(1.0)


def test_mle_known_values():
    r, ci = mle_performance_rating([1500] * 20, [0.5] * 20)
    assert r == pytest.approx(1500, abs=0.5)
    r, _ = mle_performance_rating([1500] * 40, [1.0] * 30 + [0.0] * 10)  # 75% -> +400*log10(3)
    assert r == pytest.approx(1500 + 400 * math.log10(3), abs=0.5)
    r, _ = mle_performance_rating([1200, 1800], [1.0, 0.0])  # symmetric -> midpoint
    assert r == pytest.approx(1500, abs=0.5)
    # CI shrinks ~ 1/sqrt(n)
    _, ci20 = mle_performance_rating([1500] * 20, [1.0, 0.0] * 10)
    _, ci80 = mle_performance_rating([1500] * 80, [1.0, 0.0] * 40)
    assert ci80 == pytest.approx(ci20 / 2, rel=0.05)
    # Fisher-information CI at 50%: 1.96 / sqrt(n * 0.25 * (ln10/400)^2)
    assert ci20 == pytest.approx(1.96 / math.sqrt(20 * 0.25 * (math.log(10) / 400) ** 2), rel=1e-3)
    # all wins is finite with a prior, and above every opponent
    r, ci = mle_performance_rating([1000] * 10, [1.0] * 10, prior_elo=1000)
    assert 1000 < r < 2500 and math.isfinite(ci)


def test_report_nudges_towards_tier_range_and_persists(tmp_path):
    path = tmp_path / "cal.json"
    cal = SkillCalibrator(path, min_games=10, damping=0.35, max_step=60)
    base_elo, base_t = cal.current("casual")
    # casual (800-1200) keeps losing to 1100-rated humans -> measured far below the range
    for i in range(10):
        t = cal.report("casual", 1100, 0.0 if i % 10 else 0.5, game_id=f"g{i}")
    r, ci, n = cal.performance("casual")
    assert n == 10 and r < 800
    elo1, t1 = cal.current("casual")
    assert elo1 > base_elo and t1 < base_t           # strengthened: higher Elo, cooler sampling
    assert elo1 - base_elo <= 60 + 1e-9               # clamped step
    assert len(t.adjustments) == 1 and t.games_since_adjust == 0
    # cool-down: no second nudge before min_games new results
    for i in range(10, 15):
        cal.report("casual", 1100, 0.0, game_id=f"g{i}")
    assert cal.current("casual")[0] == pytest.approx(elo1)
    # persistence
    again = SkillCalibrator(path)
    assert again.current("casual")[0] == pytest.approx(elo1) and again.performance("casual")[2] == 15
    # untouched tiers keep defaults
    assert again.current("master") == cal.current("master")


def test_in_range_tier_is_not_nudged(tmp_path):
    cal = SkillCalibrator(tmp_path / "c.json", min_games=5)
    for i in range(12):
        cal.report("intermediate", 1400, [1.0, 0.0, 0.5][i % 3])
    assert cal.current("intermediate")[0] == 1400
    r, ci, n = cal.performance("intermediate")
    assert 1200 <= r <= 1600 and ci > 0 and n == 12


def test_too_strong_tier_is_weakened_and_clamped(tmp_path):
    cal = SkillCalibrator(tmp_path / "c.json", min_games=4, max_step=60, max_offset=100)
    base = cal.current("beginner")[0]
    for i in range(80):
        cal.report("beginner", 1500, 1.0)
    elo, temp = cal.current("beginner")
    assert elo == pytest.approx(base - 100)   # clamped at max_offset
    assert temp > cal.tiers["beginner"].base_temperature


def test_idempotent_and_validation(tmp_path):
    cal = SkillCalibrator(tmp_path / "c.json")
    cal.report("expert", 2000, 1.0, game_id="same")
    cal.report("expert", 2000, 1.0, game_id="same")
    assert cal.performance("expert")[2] == 1
    with pytest.raises(KeyError):
        cal.report("grandmaster", 2000, 1.0)
    with pytest.raises(ValueError):
        cal.report("expert", 2000, 2.0)
    cal.reset("expert")
    assert cal.performance("expert")[2] == 0
