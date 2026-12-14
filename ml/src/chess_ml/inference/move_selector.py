"""Skill-tier-aware, human-like move selection.

Every tier is a tuple (conditioning Elo, temperature, search simulations, nucleus top-p, search blend):

* the network is conditioned on the tier's (calibrated) Elo, the requested personality and the clock -
  personality acts **only** through that learned conditioning (no scripted style heuristics, no engine);
* stronger tiers run PUCT search over the *same* human-conditioned policy/value ("humans who calculate
  more") and blend the visit distribution with the human prior;
* the blend is sharpened/flattened by the temperature, truncated to the nucleus (top-p) and sampled with a
  seeded RNG (seed != 0 -> deterministic);
* with a tier-dependent probability (``guard``) the player "checks for blunders": moves that lose material
  to a forced capture sequence or allow mate in one are removed before sampling (see ``tactical_guard``),
  so the network chooses among safe moves. Lower tiers skip the check more often and blunder more;
* think time comes from the network's decision-time head (median of its log-normal), capped by clock
  pressure.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace

import chess
import numpy as np

from chess_ml.core.profiles import DEFAULT_PERSONALITY, PERSONALITY_TO_ID, SKILL_TIERS, TIER_BY_ID, tier_for_elo
from chess_ml.inference.engine import InferenceEngine
from chess_ml.nn.evaluator import Conditioning, PositionEval
from chess_ml.inference.tactical_guard import move_safety_scores, unsafe_mask
from chess_ml.search.mcts import SearchConfig, run_search


@dataclass(frozen=True)
class TierPolicy:
    id: str
    conditioning_elo: int
    temperature: float
    simulations: int
    top_p: float
    search_blend: float        # weight of the search visit distribution vs. the raw human prior
    guard: float = 0.0         # probability of running the tactical blunder check before moving


# Tuned so that strength rises monotonically with the tier (see tests/inference/test_move_selector.py and
# docs/BENCHMARKS.md); the SkillCalibrator nudges conditioning Elo / temperature from real results.
DEFAULT_TIER_POLICIES: dict[str, TierPolicy] = {
    "beginner": TierPolicy("beginner", 600, 1.0, 0, 0.98, 0.0, guard=0.25),
    "casual": TierPolicy("casual", 1000, 0.85, 0, 0.95, 0.0, guard=0.55),
    "intermediate": TierPolicy("intermediate", 1400, 0.6, 16, 0.9, 0.4, guard=0.8),
    "advanced": TierPolicy("advanced", 1800, 0.45, 32, 0.85, 0.55, guard=0.92),
    "expert": TierPolicy("expert", 2100, 0.3, 64, 0.8, 0.7, guard=0.97),
    "master": TierPolicy("master", 2350, 0.2, 128, 0.75, 0.8, guard=0.99),
}
DEFAULT_TIER_ID = "intermediate"


@dataclass
class Candidate:
    move: chess.Move
    uci: str
    san: str
    probability: float
    prior: float
    q_value: float
    visits: int


@dataclass
class MoveDecision:
    move: chess.Move
    uci: str
    san: str
    candidates: list[Candidate]
    root_eval: PositionEval
    think_time_ms: int
    decision_source: str
    inference_ms: float
    model_id: str
    policy: TierPolicy
    conditioning: Conditioning
    distribution: dict[str, float] = field(default_factory=dict)   # full final selection distribution (uci -> p)


def shape_distribution(prior: np.ndarray, visits: np.ndarray | None, policy: TierPolicy,
                       allowed: np.ndarray | None = None) -> np.ndarray:
    """prior (+ visit blend) -> [restrict to ``allowed``] -> temperature -> nucleus. Normalised output."""
    p = prior.astype(np.float64)
    p = p / max(1e-12, p.sum())
    if visits is not None and visits.sum() > 0 and policy.search_blend > 0:
        v = visits.astype(np.float64) / visits.sum()
        p = (1.0 - policy.search_blend) * p + policy.search_blend * v
    if allowed is not None and allowed.any():
        p = np.where(allowed, np.maximum(p, 1e-9), 0.0)
        p = p / p.sum()
    t = policy.temperature
    if t <= 0.05:
        out = np.zeros_like(p)
        out[int(np.argmax(p))] = 1.0
        return out
    logp = np.where(p > 0, np.log(np.maximum(p, 1e-12)), -np.inf) / t
    q = np.exp(logp - logp.max())
    q /= q.sum()
    if policy.top_p < 1.0:
        order = np.argsort(-q, kind="stable")
        csum = np.cumsum(q[order])
        keep_n = int(np.searchsorted(csum, policy.top_p) + 1)
        mask = np.zeros_like(q, dtype=bool)
        mask[order[:keep_n]] = True
        q = np.where(mask, q, 0.0)
        q /= q.sum()
    return q


def think_time_seconds(pred_sec: float, cond: Conditioning, ply: int) -> float:
    """Network-predicted median think time, capped by clock pressure."""
    t = max(0.0, pred_sec)
    if cond.remaining_sec is not None:
        remaining = max(0.0, cond.remaining_sec)
        moves_left = max(10, 40 - ply // 2)
        budget = remaining / moves_left + 0.8 * cond.clock_increment_sec
        t = min(t, 1.5 * budget)
        if remaining < 10.0:
            t = min(t, 0.05 * remaining + 0.2)
    return float(min(max(t, 0.2), 60.0))


MIN_GUARDED_SIMULATIONS = 16


class MoveSelector:
    """``search_budget_ms`` is a latency guard for *unseeded* requests (seed == 0): the simulation count is
    capped from a running estimate of ms per simulation, so an overloaded host degrades search depth instead
    of blowing the move-latency target. Seeded requests always run the tier's full budget (reproducible)."""

    def __init__(self, engine: InferenceEngine, calibrator=None, tier_policies: dict[str, TierPolicy] | None = None,
                 search_budget_ms: float = 1500.0):
        self.engine = engine
        self.calibrator = calibrator
        self.base_policies = dict(tier_policies or DEFAULT_TIER_POLICIES)
        self.search_budget_ms = search_budget_ms
        self._ms_per_sim: float | None = None   # EMA of observed search cost
        self._lock = threading.Lock()

    def guarded_simulations(self, requested: int, seed: int) -> int:
        if seed or self.search_budget_ms <= 0 or self._ms_per_sim is None or requested <= MIN_GUARDED_SIMULATIONS:
            return requested
        affordable = int(self.search_budget_ms / max(1e-3, self._ms_per_sim))
        return max(MIN_GUARDED_SIMULATIONS, min(requested, affordable))

    def _observe_search(self, sims: int, elapsed_ms: float) -> None:
        if sims <= 0:
            return
        per = elapsed_ms / sims
        with self._lock:
            self._ms_per_sim = per if self._ms_per_sim is None else 0.7 * self._ms_per_sim + 0.3 * per

    def tier_policy(self, profile_id: str | None, target_elo: int = 0) -> TierPolicy:
        tid = profile_id or (tier_for_elo(target_elo)["id"] if target_elo else DEFAULT_TIER_ID)
        if tid not in self.base_policies:
            raise ValueError(f"unknown profile_id {profile_id!r}; expected one of {', '.join(self.base_policies)}")
        pol = self.base_policies[tid]
        if self.calibrator is not None:
            cal = self.calibrator.current(tid)
            if cal is not None:
                pol = replace(pol, conditioning_elo=int(round(cal[0])), temperature=float(cal[1]))
        return pol

    def build_conditioning(self, policy: TierPolicy, target_elo: int = 0, personality: str = "", opponent_elo: int = 0,
                           clock_base_ms: int = 0, clock_increment_ms: int = 0, remaining_ms: int = 0) -> Conditioning:
        elo = float(target_elo) if target_elo > 0 else float(policy.conditioning_elo)
        elo = float(min(max(elo, 400.0), 2800.0))
        pers = personality if personality in PERSONALITY_TO_ID else DEFAULT_PERSONALITY
        if personality and personality not in PERSONALITY_TO_ID:
            raise ValueError(f"unknown personality {personality!r}")
        if clock_base_ms > 0:
            base, inc = clock_base_ms / 1000.0, clock_increment_ms / 1000.0
            remaining = (remaining_ms if remaining_ms > 0 else clock_base_ms) / 1000.0
        else:  # untimed games are treated as 300 s rapid (proto contract)
            base, inc, remaining = 300.0, clock_increment_ms / 1000.0, None
        return Conditioning(elo=elo, opponent_elo=float(opponent_elo) if opponent_elo > 0 else None,
                            personality=pers, clock_base_sec=base, clock_increment_sec=inc, remaining_sec=remaining)

    def select(self, board: chess.Board, profile_id: str | None = None, model_id: str | None = None, target_elo: int = 0,
               personality: str = "", opponent_elo: int = 0, clock_base_ms: int = 0, clock_increment_ms: int = 0,
               remaining_ms: int = 0, seed: int = 0, policy: TierPolicy | None = None,
               coach: bool = False) -> MoveDecision:
        """``coach=True`` (move hints): the blunder check always runs and the most probable move of the
        tier's final distribution is returned instead of a sample."""
        if not any(True for _ in board.legal_moves):
            raise ValueError("position has no legal moves")
        t0 = time.perf_counter()
        policy = policy or self.tier_policy(profile_id, target_elo)
        cond = self.build_conditioning(policy, target_elo, personality, opponent_elo, clock_base_ms,
                                       clock_increment_ms, remaining_ms)
        mid = self.engine.resolve_model_id(model_id)
        rng = np.random.default_rng(seed if seed else None)
        root = self.engine.evaluate([board], [cond], mid)[0]
        moves = root.moves
        visits = np.zeros(len(moves), dtype=np.int64)
        qs = np.zeros(len(moves), dtype=np.float32)
        source = "policy"
        if policy.simulations > 1 and len(moves) > 1:
            sims = self.guarded_simulations(policy.simulations, seed)
            ts = time.perf_counter()
            res = run_search(board, self.engine.batch_eval_fn(mid, cond),
                             SearchConfig(simulations=sims, leaf_batch=8), rng=rng, root_eval=root)
            self._observe_search(res.simulations, (time.perf_counter() - ts) * 1000.0)
            visits, qs = res.visits, res.q_values
            source = "policy+search"
        search_visits = visits if source != "policy" else None
        dist = shape_distribution(root.priors, search_visits, policy)
        if len(moves) > 1 and (coach or (policy.guard > 0 and rng.random() < policy.guard)):
            safe = ~np.array(unsafe_mask(move_safety_scores(board, moves)))
            if safe.any() and not safe[dist > 0].all():
                dist = shape_distribution(root.priors, search_visits, policy, allowed=safe)
                source += "+guard"
        choice = int(np.argmax(dist)) if coach else int(rng.choice(len(moves), p=dist))
        move = moves[choice]
        order = sorted(range(len(moves)), key=lambda i: (-dist[i], -root.priors[i]))
        cands = [Candidate(moves[i], moves[i].uci(), board.san(moves[i]), float(dist[i]), float(root.priors[i]),
                           float(qs[i]), int(visits[i])) for i in order[:8]]
        think = think_time_seconds(root.think_time_sec, cond, board.ply())
        return MoveDecision(move=move, uci=move.uci(), san=board.san(move), candidates=cands, root_eval=root,
                            think_time_ms=int(round(think * 1000)), decision_source=source,
                            inference_ms=(time.perf_counter() - t0) * 1000.0, model_id=mid, policy=policy,
                            conditioning=cond, distribution={m.uci(): float(p) for m, p in zip(moves, dist)})


def all_tier_ids() -> list[str]:
    return [t["id"] for t in SKILL_TIERS]


__all__ = ["DEFAULT_TIER_POLICIES", "TierPolicy", "MoveSelector", "MoveDecision", "Candidate", "shape_distribution",
           "think_time_seconds", "TIER_BY_ID", "all_tier_ids"]
