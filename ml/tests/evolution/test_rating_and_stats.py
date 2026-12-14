from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pytest

from chess_ml.evolution.fitness import DEFAULT_WEIGHTS, compute_fitness, consistency_scores, rank01, weights_from_pb
from chess_ml.evolution.gating import decide
from chess_ml.evolution.rating import PairRecord, expected_score, fit_elo, merge_records, wilson_interval
from chess_ml.rpc.generated import ml_service_pb2 as pb


def _simulate(true: dict[str, float], games: int, draw_rate: float, rng: np.random.Generator) -> list[PairRecord]:
    recs = []
    for a, b in combinations(true, 2):
        p = expected_score(true[a], true[b])
        dr = draw_rate * 2 * min(p, 1 - p)          # draws keep E[score] = p (draws = half points)
        w = d = l_ = 0
        for _ in range(games):
            u = rng.random()
            if u < dr:
                d += 1
            elif u < dr + (p - dr / 2):
                w += 1
            else:
                l_ += 1
        recs.append(PairRecord(a, b, w, d, l_))
    return recs


def test_elo_mle_recovers_known_strengths():
    rng = np.random.default_rng(0)
    true = {"a": 1300.0, "b": 1450.0, "c": 1500.0, "d": 1650.0, "e": 1800.0}
    recs = _simulate(true, 400, 0.2, rng)
    res = fit_elo(recs, anchor="c", anchor_rating=1500.0, prior_games=0.5)
    assert res.ratings["c"] == pytest.approx(1500.0)
    covered = 0
    for n, r in true.items():
        assert abs(res.ratings[n] - r) < 60, (n, res.ratings[n], r)
        lo, hi = res.interval(n)
        covered += lo <= r <= hi
        if n != "c":
            assert 5 < res.stderr[n] < 60
    assert covered >= 4
    order = sorted(res.ratings, key=res.ratings.get)
    assert order == ["a", "b", "c", "d", "e"]


def test_elo_unanchored_mean_and_perfect_scores_finite():
    recs = [PairRecord("x", "y", 10, 0, 0), PairRecord("y", "z", 6, 2, 2)]
    res = fit_elo(recs, anchor=None, anchor_rating=1500.0)
    assert all(math.isfinite(v) for v in res.ratings.values())
    assert np.mean(list(res.ratings.values())) == pytest.approx(1500.0, abs=1e-6)
    assert res.ratings["x"] > res.ratings["y"] > res.ratings["z"]
    boot = fit_elo(recs, anchor="y", bootstrap=50, rng=np.random.default_rng(1))
    assert boot.ci_low["x"] < boot.ratings["x"] < boot.ci_high["x"] + 1e-6


def test_merge_records_orients_pairs():
    m = merge_records([PairRecord("a", "b", 3, 1, 2), PairRecord("b", "a", 1, 0, 4)])
    assert len(m) == 1 and (m[0].a_wins, m[0].draws, m[0].b_wins) == (7, 1, 3)


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(0.5, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    lo, hi = wilson_interval(1.0, 10)
    assert lo == pytest.approx(0.7225, abs=1e-3) and hi == pytest.approx(1.0)
    lo, hi = wilson_interval(0.0, 0)
    assert (lo, hi) == (0.0, 1.0)
    # monotone in n
    assert wilson_interval(0.7, 400)[0] > wilson_interval(0.7, 40)[0]


def test_gating_rule():
    strong = decide(PairRecord("c", "champ", 45, 10, 5), 0.60, 0.55, 0.02)
    assert strong.promote and strong.wilson_low > 0.5
    noisy = decide(PairRecord("c", "champ", 33, 4, 23), 0.70, 0.55, 0.02)   # 0.583 over 60: not significant
    assert not noisy.promote and "Wilson" in noisy.reason
    regress = decide(PairRecord("c", "champ", 45, 10, 5), 0.40, 0.55, 0.02)
    assert not regress.promote and "regression" in regress.reason
    edge = decide(PairRecord("c", "champ", 45, 10, 5), 0.53, 0.55, 0.02)    # within margin
    assert edge.promote


def test_rank01_and_fitness():
    assert rank01([3, 1, 2]).tolist() == [1.0, 0.0, 0.5]
    assert rank01([3, 1, 2], higher_is_better=False).tolist() == [0.0, 1.0, 0.5]
    assert rank01([1, 1, 1]).tolist() == [0.5, 0.5, 0.5]
    assert rank01([1, 2, 2]).tolist() == [0.0, 0.75, 0.75]
    raw = {
        "m1": {"tournament_elo": 1600, "benchmark_score": 0.7, "acpl": 40.0, "human_top1": 0.30},
        "m2": {"tournament_elo": 1500, "benchmark_score": 0.6, "acpl": 60.0, "human_top1": 0.31},
        "m3": {"tournament_elo": 1400, "benchmark_score": 0.5, "acpl": None, "human_top1": 0.29},
    }
    fr = compute_fitness(raw, {"tournament_elo": 1.0, "benchmark_score": 1.0, "acpl": 5.0, "human_top1": 1.0})
    assert "acpl" not in fr.used_weights          # not measured for everyone -> dropped
    assert fr.fitness["m1"] > fr.fitness["m2"] > fr.fitness["m3"]
    # scale invariance: multiplying Elo by 1000 changes nothing
    raw2 = {k: dict(v, tournament_elo=v["tournament_elo"] * 1000) for k, v in raw.items()}
    fr2 = compute_fitness(raw2, {"tournament_elo": 1.0, "benchmark_score": 1.0, "human_top1": 1.0})
    assert fr2.fitness == compute_fitness(raw, {"tournament_elo": 1.0, "benchmark_score": 1.0, "human_top1": 1.0}).fitness


def test_consistency_penalises_single_opponent_overfit():
    per = {
        "balanced": {"random": 0.8, "greedy": 0.6, "seed": 0.55, "sf": 0.1},
        "overfit": {"random": 1.0, "greedy": 0.3, "seed": 0.40, "sf": 0.0},
        "base": {"random": 0.75, "greedy": 0.55, "seed": 0.5, "sf": 0.05},
    }
    c = consistency_scores(per)
    assert c["overfit"] < c["balanced"] and c["overfit"] < c["base"]


def test_weights_from_pb_defaults_and_validation():
    assert weights_from_pb(pb.FitnessWeights()) == DEFAULT_WEIGHTS
    w = weights_from_pb(pb.FitnessWeights(benchmark_score=1.0))
    assert w["benchmark_score"] == 1.0 and w["tournament_elo"] == 0.0
    with pytest.raises(ValueError):
        weights_from_pb(pb.FitnessWeights(acpl=-1.0))
