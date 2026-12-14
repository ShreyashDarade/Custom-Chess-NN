"""Move selection: legality for every tier, determinism, measurable tier and personality differences."""

from __future__ import annotations

import itertools
from dataclasses import replace

import chess
import numpy as np
import pytest

from chess_ml.config import get_settings
from chess_ml.core.profiles import PERSONALITIES
from chess_ml.inference.move_selector import (
    DEFAULT_TIER_POLICIES,
    MoveSelector,
    TierPolicy,
    shape_distribution,
    think_time_seconds,
)
from chess_ml.nn.evaluator import Conditioning

TIERS = list(DEFAULT_TIER_POLICIES)


def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _js(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float((a[mask] * np.log(a[mask] / b[mask])).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


# ── pure shaping ────────────────────────────────────────────────────────────


def test_shape_distribution_temperature_nucleus_blend():
    prior = np.array([0.5, 0.3, 0.15, 0.05])
    flat = shape_distribution(prior, None, TierPolicy("t", 1000, 1.0, 0, 1.0, 0.0))
    np.testing.assert_allclose(flat, prior)
    cold = shape_distribution(prior, None, TierPolicy("t", 1000, 0.25, 0, 1.0, 0.0))
    assert cold[0] > 0.85 and _entropy(cold) < _entropy(flat)
    greedy = shape_distribution(prior, None, TierPolicy("t", 1000, 0.0, 0, 1.0, 0.0))
    assert greedy.tolist() == [1.0, 0.0, 0.0, 0.0]
    nucleus = shape_distribution(prior, None, TierPolicy("t", 1000, 1.0, 0, 0.75, 0.0))
    assert nucleus[2] == 0 and nucleus[3] == 0 and nucleus.sum() == pytest.approx(1.0)
    visits = np.array([0, 0, 10, 0])
    blended = shape_distribution(prior, visits, TierPolicy("t", 1000, 1.0, 8, 1.0, 0.5))
    assert blended[2] == pytest.approx(0.5 * 0.15 + 0.5)


def test_think_time_clock_pressure():
    free = think_time_seconds(12.0, Conditioning(remaining_sec=None), ply=20)
    assert free == pytest.approx(12.0)
    low = think_time_seconds(12.0, Conditioning(clock_base_sec=180, clock_increment_sec=0, remaining_sec=6.0), ply=60)
    assert low < 1.0
    assert think_time_seconds(0.0, Conditioning(), 0) >= 0.2


# ── legality / determinism ─────────────────────────────────────────────────


def test_every_tier_plays_legal_moves_on_300_positions(engine, diverse_positions):
    """All 6 tiers x >= 300 diverse positions. Search tiers keep their temperature / nucleus / blend with
    the search budget capped at 8 simulations so the suite stays fast (full budgets: the slow test)."""
    assert len(diverse_positions) >= 300
    sel = MoveSelector(engine)
    personalities = itertools.cycle(PERSONALITIES)
    for i, board in enumerate(diverse_positions):
        legal = set(board.legal_moves)
        for tid in TIERS:
            pol = DEFAULT_TIER_POLICIES[tid]
            pol = replace(pol, simulations=min(pol.simulations, 8))
            dec = sel.select(board, profile_id=tid, personality=next(personalities), seed=i + 1, policy=pol)
            assert dec.move in legal, (tid, board.fen(), dec.uci)
            assert dec.san == board.san(dec.move)
            assert dec.candidates and all(chess.Move.from_uci(c.uci) in legal for c in dec.candidates)
            assert sum(dec.distribution.values()) == pytest.approx(1.0, abs=1e-6)
            assert dec.think_time_ms >= 200
            base = "policy+search" if pol.simulations > 1 and len(legal) > 1 else "policy"
            assert dec.decision_source in (base, base + "+guard")


@pytest.mark.slow
def test_full_budget_tiers_legal(engine, diverse_positions):
    sel = MoveSelector(engine)
    for i, board in enumerate(diverse_positions[::6][:60]):
        for tid in ("expert", "master"):
            dec = sel.select(board, profile_id=tid, seed=i + 1)
            assert dec.move in board.legal_moves
            assert sum(c.visits for c in dec.candidates) > 0 or board.legal_moves.count() == 1


def test_seeded_selection_is_deterministic(engine, diverse_positions):
    sel = MoveSelector(engine)
    for board in diverse_positions[:12]:
        for tid in ("beginner", "intermediate"):
            a = sel.select(board, profile_id=tid, seed=42)
            engine.clear_cache()
            b = sel.select(board, profile_id=tid, seed=42)
            assert a.uci == b.uci and a.distribution == pytest.approx(b.distribution)
    # beginner sampling actually varies across seeds
    moves = {sel.select(chess.Board(), profile_id="beginner", seed=s).uci for s in range(1, 40)}
    assert len(moves) >= 3


def test_no_legal_moves_rejected(engine):
    sel = MoveSelector(engine)
    with pytest.raises(ValueError):
        sel.select(chess.Board("7k/5QQ1/8/8/8/8/8/K7 b - - 0 1"), profile_id="casual")  # checkmated
    with pytest.raises(ValueError):
        sel.select(chess.Board(), profile_id="grandmaster")
    with pytest.raises(ValueError):
        sel.select(chess.Board(), profile_id="casual", personality="berserker")


# ── tiers measurably differ ────────────────────────────────────────────────


def _tier_stats(engine, positions, tiers, sims_cap=None):
    sel = MoveSelector(engine)
    stats = {}
    for tid in tiers:
        pol = DEFAULT_TIER_POLICIES[tid]
        if sims_cap is not None:
            pol = replace(pol, simulations=min(pol.simulations, sims_cap))
        ent, top_mass = [], []
        dists = []
        for i, b in enumerate(positions):
            dec = sel.select(b, profile_id=tid, seed=i + 1, policy=pol)
            p = np.array([dec.distribution[m.uci()] for m in dec.root_eval.moves])
            ent.append(_entropy(p))
            # mass on the move the network itself rates best at master conditioning (fixed reference)
            top_mass.append(p)
            dists.append((b, dec))
        stats[tid] = {"entropy": float(np.mean(ent)), "dists": dists}
    return stats


def test_tiers_differ_entropy_and_greediness(engine, diverse_positions):
    positions = diverse_positions[:40]
    stats = _tier_stats(engine, positions, TIERS, sims_cap=0)
    ents = [stats[t]["entropy"] for t in TIERS]
    # sharper (lower-entropy) choices as the tier rises
    assert all(a > b for a, b in zip(ents, ents[1:])), ents
    assert ents[0] - ents[-1] > 0.8
    # probability that each tier plays a *reference strong* move (argmax of the master-conditioned prior)
    ref = {}
    for b, dec in stats["master"]["dists"]:
        ev = dec.root_eval
        ref[b.fen()] = ev.moves[int(np.argmax(ev.priors))].uci()
    mass = {t: float(np.mean([dec.distribution[ref[b.fen()]] for b, dec in stats[t]["dists"]])) for t in TIERS}
    assert mass["master"] > mass["advanced"] > mass["casual"] > mass["beginner"], mass
    assert mass["master"] - mass["beginner"] > 0.3, mass


@pytest.mark.slow
@pytest.mark.stockfish
def test_tiers_differ_vs_stockfish(engine, diverse_positions):
    """Stronger tiers put more probability on Stockfish's best move (full search budgets)."""
    import chess.engine

    sf = get_settings().stockfish_path
    if not sf:
        pytest.skip("Stockfish not available")
    positions = [b for b in diverse_positions[:200:5] if b.legal_moves.count() > 3][:30]
    eng_sf = chess.engine.SimpleEngine.popen_uci(sf)
    try:
        best = {b.fen(): eng_sf.play(b, chess.engine.Limit(depth=10)).move.uci() for b in positions}
    finally:
        eng_sf.quit()
    sel = MoveSelector(engine)
    agree = {}
    for tid in ("beginner", "intermediate", "master"):
        vals = [sel.select(b, profile_id=tid, seed=i + 1).distribution.get(best[b.fen()], 0.0)
                for i, b in enumerate(positions)]
        agree[tid] = float(np.mean(vals))
    assert agree["master"] > agree["beginner"] + 0.08, agree
    assert agree["intermediate"] > agree["beginner"], agree


# ── personalities measurably differ (learned conditioning only) ────────────


def _personality_dists(engine, positions, elo=1500):
    """Raw human-policy distributions under each personality (no temperature / nucleus / search)."""
    out = {}
    for pers in PERSONALITIES:
        evs = engine.evaluate(positions, Conditioning(elo=elo, personality=pers))
        out[pers] = [ev.priors.astype(np.float64) for ev in evs]
    return out


def _behaviour(positions, dists):
    """Expected rate of forcing moves (captures + checks) and of captures, under a distribution."""
    caps, forcing = [], []
    for b, p in zip(positions, dists):
        moves = list(b.legal_moves)
        is_cap = np.array([b.is_capture(m) for m in moves], dtype=float)
        is_chk = np.array([b.gives_check(m) for m in moves], dtype=float)
        caps.append(float(p @ is_cap))
        forcing.append(float(p @ np.maximum(is_cap, is_chk)))
    return float(np.mean(caps)), float(np.mean(forcing))


# Measured on human-transformer-v1 (70 positions): mean pairwise JSD 0.0019, max 0.0040; a +100 Elo
# conditioning change gives 0.00008 and +400 Elo 0.00094, i.e. a personality switch moves the human
# policy about as much as ~600 Elo. Thresholds sit ~2x below the measured values.
PERSONALITY_JSD_MEAN_MIN = 0.001
PERSONALITY_JSD_MAX_MIN = 0.002
BEHAVIOUR_SPREAD_MIN = 0.006


def test_personalities_measurably_differ(engine, diverse_positions):
    positions = [b for b in diverse_positions[:240:3] if b.legal_moves.count() > 2][:70]
    dists = _personality_dists(engine, positions)
    pairs = list(itertools.combinations(PERSONALITIES, 2))
    jsd = {(a, b): float(np.mean([_js(p, q) for p, q in zip(dists[a], dists[b])])) for a, b in pairs}
    # noise floor: the same personality evaluated twice is identical (the difference is purely learned)
    again = _personality_dists(engine, positions[:10])
    assert max(_js(p, q) for p, q in zip(again["aggressive_attacker"], dists["aggressive_attacker"][:10])) < 1e-9
    mean_jsd, max_jsd = float(np.mean(list(jsd.values()))), max(jsd.values())
    assert mean_jsd > PERSONALITY_JSD_MEAN_MIN, (mean_jsd, max_jsd)
    assert max_jsd > PERSONALITY_JSD_MAX_MIN, (mean_jsd, max_jsd)
    # larger than the effect of a 100-Elo change in the skill conditioning (reference scale)
    base = [ev.priors.astype(np.float64) for ev in engine.evaluate(positions, Conditioning(elo=1500))]
    shifted = [ev.priors.astype(np.float64) for ev in engine.evaluate(positions, Conditioning(elo=1600))]
    elo_jsd = float(np.mean([_js(p, q) for p, q in zip(base, shifted)]))
    assert mean_jsd > 5 * elo_jsd, (mean_jsd, elo_jsd)
    # behavioural statistic: expected capture / forcing-move rate differs across personalities
    beh = {p: _behaviour(positions, dists[p]) for p in PERSONALITIES}
    cap_rates = [v[0] for v in beh.values()]
    forcing_rates = [v[1] for v in beh.values()]
    assert max(cap_rates) - min(cap_rates) > BEHAVIOUR_SPREAD_MIN or \
        max(forcing_rates) - min(forcing_rates) > BEHAVIOUR_SPREAD_MIN, beh
    # and in the labelled direction: tactical specialists play more forcing moves than defensive players
    assert beh["tactical_specialist"][1] > beh["defensive_positional"][1], beh


def test_latency_guard_only_for_unseeded_requests(engine):
    sel = MoveSelector(engine, search_budget_ms=100.0)
    assert sel.guarded_simulations(128, seed=0) == 128          # no estimate yet
    sel._observe_search(64, 640.0)                              # 10 ms / simulation observed
    assert sel.guarded_simulations(128, seed=0) == 16           # 100 ms budget -> floor of 16
    assert sel.guarded_simulations(128, seed=7) == 128          # seeded: full, reproducible budget
    assert sel.guarded_simulations(8, seed=0) == 8              # small budgets untouched
    sel.search_budget_ms = 0
    assert sel.guarded_simulations(128, seed=0) == 128          # guard disabled
