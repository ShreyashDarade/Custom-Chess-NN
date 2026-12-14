"""Adaptive skill calibration of the AI tiers.

Each finished human game reports ``(tier, opponent rating, AI score)``. Per tier we keep a window of
results and compute the **maximum-likelihood performance rating** R that solves

    sum_i  s_i - E(R, r_i) = 0,      E(R, r) = 1 / (1 + 10^((r - R)/400))

with a weak prior (one virtual draw against the tier's nominal Elo) so all-win / all-loss records stay
finite.  The 95% CI half-width is ``1.96 / sqrt(I(R))`` with Fisher information
``I(R) = sum_i E_i (1 - E_i) (ln 10 / 400)^2``.

Once a tier has ``min_games`` results and its measured strength lies outside the tier's Elo range, the
calibrator **nudges** the conditioning Elo fed to the network (and the policy temperature, in the same
direction: stronger -> cooler) by a damped, clamped step, then waits ``min_games`` new results before the
next adjustment (results gathered under old settings are down-weighted by that cool-down).
State is persisted atomically to ``Settings.calibration_path``.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from chess_ml.core.profiles import SKILL_TIERS, TIER_BY_ID

LN10_400 = math.log(10.0) / 400.0


def expected_score(r: float, opp: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((opp - r) / 400.0))


def mle_performance_rating(opponents: list[float], scores: list[float], prior_elo: float | None = None,
                           prior_games: float = 1.0) -> tuple[float, float]:
    """MLE performance rating and 95% CI half-width. ``prior_elo`` adds ``prior_games`` virtual draws."""
    opps = list(opponents)
    sc = list(scores)
    w = [1.0] * len(opps)
    if prior_elo is not None and prior_games > 0:
        opps.append(prior_elo)
        sc.append(0.5)
        w.append(prior_games)
    if not opps:
        return 0.0, float("inf")
    total = sum(wi * si for wi, si in zip(w, sc))
    lo, hi = -2000.0, 6000.0
    for _ in range(100):  # bisection: sum E(R) is monotone increasing in R
        mid = 0.5 * (lo + hi)
        f = sum(wi * expected_score(mid, o) for wi, o in zip(w, opps)) - total
        if f > 0:
            hi = mid
        else:
            lo = mid
    r = 0.5 * (lo + hi)
    info = sum(wi * expected_score(r, o) * (1 - expected_score(r, o)) for wi, o in zip(w, opps)) * LN10_400**2
    ci = 1.96 / math.sqrt(info) if info > 0 else float("inf")
    return r, ci


@dataclass
class TierCalibration:
    tier_id: str
    base_conditioning_elo: float
    base_temperature: float
    conditioning_elo: float
    temperature: float
    results: list[list[float]] = field(default_factory=list)   # [opponent_rating, score, ts_ms]
    total_games: int = 0
    games_since_adjust: int = 0
    adjustments: list[dict] = field(default_factory=list)
    measured_elo: float = 0.0
    measured_ci: float = 0.0
    recent_game_ids: list[str] = field(default_factory=list)  # idempotency for client retries


class SkillCalibrator:
    def __init__(self, path: str | Path, tier_policies: dict | None = None, min_games: int = 10, damping: float = 0.35,
                 max_step: float = 60.0, window: int = 300, max_offset: float = 500.0, persist: bool = True):
        from chess_ml.inference.move_selector import DEFAULT_TIER_POLICIES

        self.path = Path(path)
        self.policies = tier_policies or DEFAULT_TIER_POLICIES
        self.min_games = min_games
        self.damping = damping
        self.max_step = max_step
        self.window = window
        self.max_offset = max_offset
        self.persist = persist
        self._lock = threading.RLock()
        self.tiers: dict[str, TierCalibration] = {}
        for t in SKILL_TIERS:
            pol = self.policies[t["id"]]
            self.tiers[t["id"]] = TierCalibration(t["id"], pol.conditioning_elo, pol.temperature, pol.conditioning_elo,
                                                  pol.temperature)
        self._load()

    # ── persistence ─────────────────────────────────────────────────────────
    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        for tid, d in raw.get("tiers", {}).items():
            if tid in self.tiers:
                known = set(TierCalibration.__dataclass_fields__)
                self.tiers[tid] = TierCalibration(**{k: v for k, v in d.items() if k in known})

    def save(self) -> None:
        if not self.persist:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"updated_at_ms": int(time.time() * 1000), "tiers": {k: asdict(v) for k, v in self.tiers.items()}}
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1)
        os.replace(tmp, self.path)

    # ── queries ─────────────────────────────────────────────────────────────
    def current(self, tier_id: str) -> tuple[float, float] | None:
        with self._lock:
            t = self.tiers.get(tier_id)
            return (t.conditioning_elo, t.temperature) if t else None

    def performance(self, tier_id: str) -> tuple[float, float, int]:
        """(measured Elo, 95% CI half-width, games); Elo 0 when there are fewer than 3 games."""
        with self._lock:
            t = self.tiers[tier_id]
            n = len(t.results)
            if n < 3:
                return 0.0, 0.0, t.total_games
            r, ci = mle_performance_rating([x[0] for x in t.results], [x[1] for x in t.results],
                                           prior_elo=TIER_BY_ID[tier_id]["default_elo"])
            return r, ci, t.total_games

    # ── updates ─────────────────────────────────────────────────────────────
    def report(self, tier_id: str, opponent_rating: float, ai_score: float, game_id: str = "") -> TierCalibration:
        if tier_id not in self.tiers:
            raise KeyError(f"unknown tier {tier_id!r}")
        if not (0.0 <= ai_score <= 1.0):
            raise ValueError("ai_score must be in [0, 1]")
        if not (0 < opponent_rating < 4000):
            raise ValueError("opponent_rating must be in (0, 4000)")
        with self._lock:
            t = self.tiers[tier_id]
            if game_id:
                if game_id in t.recent_game_ids:
                    return t  # duplicate report (retry) -> no double counting
                t.recent_game_ids = (t.recent_game_ids + [game_id])[-1000:]
            t.results.append([float(opponent_rating), float(ai_score), int(time.time() * 1000)])
            t.results = t.results[-self.window:]
            t.total_games += 1
            t.games_since_adjust += 1
            r, ci, _ = self.performance(tier_id)
            t.measured_elo, t.measured_ci = r, ci
            if len(t.results) >= self.min_games and t.games_since_adjust >= self.min_games:
                self._maybe_nudge(t, r, ci)
            self.save()
            return t

    def _maybe_nudge(self, t: TierCalibration, r: float, ci: float) -> None:
        tier = TIER_BY_ID[t.tier_id]
        lo, hi = tier["elo_min"], tier["elo_max"]
        if lo <= r <= hi:
            return
        width = hi - lo
        target = min(max(r, lo + 0.25 * width), hi - 0.25 * width)
        delta = target - r                                     # >0: the AI is too weak -> strengthen
        confidence = 1.0 / (1.0 + ci / 200.0)
        step = max(-self.max_step, min(self.max_step, self.damping * delta * confidence))
        new_elo = t.conditioning_elo + step
        new_elo = min(max(new_elo, t.base_conditioning_elo - self.max_offset, 400.0),
                      t.base_conditioning_elo + self.max_offset, 2800.0)
        applied = new_elo - t.conditioning_elo
        new_temp = t.temperature * math.exp(-applied / 400.0)
        new_temp = min(max(new_temp, 0.5 * t.base_temperature, 0.05), 1.6 * t.base_temperature)
        t.adjustments.append({"ts_ms": int(time.time() * 1000), "measured_elo": round(r, 1), "ci": round(ci, 1),
                              "elo_step": round(applied, 2), "conditioning_elo": round(new_elo, 1),
                              "temperature": round(new_temp, 4)})
        t.adjustments = t.adjustments[-50:]
        t.conditioning_elo, t.temperature = new_elo, new_temp
        t.games_since_adjust = 0

    def reset(self, tier_id: str | None = None) -> None:
        with self._lock:
            for tid in [tier_id] if tier_id else list(self.tiers):
                t = self.tiers[tid]
                self.tiers[tid] = TierCalibration(tid, t.base_conditioning_elo, t.base_temperature,
                                                  t.base_conditioning_elo, t.base_temperature)
            self.save()


# ───────────────────────────── Stockfish calibration matches ─────────────────────────────


def calibrate_against_stockfish(selector, calibrator: SkillCalibrator, stockfish_path: str, tiers: list[str],
                                games_per_tier: int = 10, movetime_ms: int = 50, max_plies: int = 200,
                                model_id: str | None = None, seed: int = 1, log=print) -> dict[str, dict]:
    """Play each tier against Stockfish ``UCI_LimitStrength``/``UCI_Elo`` and feed results to the calibrator.

    Stockfish cannot play below its UCI_Elo minimum (1320 in SF 16/17), so lower tiers face that floor;
    the MLE handles any opponent rating, but those tiers' estimates are less precise.
    """
    import chess
    import chess.engine

    summary: dict[str, dict] = {}
    eng = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    try:
        opt = eng.options.get("UCI_Elo")
        sf_min = int(opt.min) if opt is not None else 1320
        sf_max = int(opt.max) if opt is not None else 3190
        for tid in tiers:
            sf_elo = int(min(max(TIER_BY_ID[tid]["default_elo"], sf_min), sf_max))
            eng.configure({"UCI_LimitStrength": True, "UCI_Elo": sf_elo})
            score = 0.0
            for g in range(games_per_tier):
                board = chess.Board()
                ai_white = g % 2 == 0
                while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
                    if board.turn == (chess.WHITE if ai_white else chess.BLACK):
                        dec = selector.select(board, profile_id=tid, model_id=model_id, opponent_elo=sf_elo,
                                              seed=seed * 100003 + g * 1009 + board.ply())
                        board.push(dec.move)
                    else:
                        board.push(eng.play(board, chess.engine.Limit(time=movetime_ms / 1000.0)).move)
                outcome = board.outcome(claim_draw=True)
                if outcome is None or outcome.winner is None:
                    s = 0.5
                else:
                    s = 1.0 if outcome.winner == (chess.WHITE if ai_white else chess.BLACK) else 0.0
                score += s
                calibrator.report(tid, sf_elo, s)
                log(f"[calibrate] {tid} game {g + 1}/{games_per_tier} vs SF{sf_elo}: {s}")
            r, ci, n = calibrator.performance(tid)
            cur = calibrator.current(tid)
            summary[tid] = {"stockfish_elo": sf_elo, "games": games_per_tier, "score": score / max(1, games_per_tier),
                            "measured_elo": round(r, 1), "ci95": round(ci, 1), "total_games": n,
                            "conditioning_elo": round(cur[0], 1), "temperature": round(cur[1], 4)}
    finally:
        eng.quit()
    return summary
