"""Multi-objective fitness.

fitness(m) = sum_k w_k * rank01_k(m) / sum_k w_k

for objectives k in {tournament_elo, benchmark_score, win_rate, draw_rate, acpl(-), blunder_rate(-),
tactical_accuracy, human_top1, human_similarity, consistency}. `rank01` is the member's
rank-normalised position within the current population on that objective (0 = worst, 1 = best,
ties share the average rank), so no objective dominates through its scale (Elo spans hundreds of
points, accuracies a few hundredths). Objectives with zero weight or that were not measured this
run (e.g. ACPL without Stockfish) are dropped and the remaining weights renormalised.

Overfitting guards:
  * benchmark_score is a macro average over opponents (see benchmark_pool);
  * consistency = -(std over opponents of the member's score residual vs the population's mean
    score against that opponent). A member that only got better against one opponent has a large
    residual spread and is penalised.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from chess_ml.rpc.generated import ml_service_pb2 as pb

OBJECTIVES: tuple[tuple[str, bool], ...] = (  # (name, higher_is_better)
    ("tournament_elo", True),
    ("benchmark_score", True),
    ("win_rate", True),
    ("draw_rate", True),
    ("acpl", False),
    ("blunder_rate", False),
    ("tactical_accuracy", True),
    ("human_top1", True),
    ("human_similarity", True),
    ("consistency", True),
)

DEFAULT_WEIGHTS: dict[str, float] = {
    "tournament_elo": 1.0,
    "benchmark_score": 2.0,
    "win_rate": 0.25,
    "draw_rate": 0.0,
    "acpl": 0.5,
    "blunder_rate": 0.5,
    "tactical_accuracy": 0.5,
    "human_top1": 0.5,
    "human_similarity": 0.5,
    "consistency": 0.5,
}


def default_weights_pb() -> pb.FitnessWeights:
    return pb.FitnessWeights(**DEFAULT_WEIGHTS)


def weights_from_pb(msg: pb.FitnessWeights | None) -> dict[str, float]:
    """All-zero / unset weights mean "use the defaults"; otherwise the message is taken literally."""
    if msg is None:
        return dict(DEFAULT_WEIGHTS)
    w = {name: float(getattr(msg, name)) for name, _ in OBJECTIVES}
    if all(v == 0.0 for v in w.values()):
        return dict(DEFAULT_WEIGHTS)
    if any(v < 0 for v in w.values()):
        raise ValueError("fitness weights must be >= 0 (direction is built into each objective)")
    return w


def rank01(values: Sequence[float], higher_is_better: bool = True) -> np.ndarray:
    """Average-rank normalisation to [0, 1]; all-equal -> 0.5 for everyone."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n == 0:
        return v
    if n == 1 or np.allclose(v, v[0]):
        return np.full(n, 0.5)
    x = v if higher_is_better else -v
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n)
    ranks[order] = np.arange(n, dtype=np.float64)
    # average ties
    for val in np.unique(x):
        m = x == val
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return ranks / (n - 1)


def consistency_scores(per_opponent: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """-(std of residual scores across opponents); residual = own score - population mean score."""
    members = list(per_opponent)
    opps = sorted({o for m in members for o in per_opponent[m]})
    if not members or not opps:
        return {m: 0.0 for m in members}
    mean_by_opp = {o: float(np.mean([per_opponent[m][o] for m in members if o in per_opponent[m]])) for o in opps}
    out: dict[str, float] = {}
    for m in members:
        res = [per_opponent[m][o] - mean_by_opp[o] for o in opps if o in per_opponent[m]]
        out[m] = -float(np.std(res)) if len(res) > 1 else 0.0
    return out


@dataclass
class FitnessResult:
    fitness: dict[str, float]
    components: dict[str, dict[str, float]]   # member -> objective -> rank01
    used_weights: dict[str, float]


def compute_fitness(raw: Mapping[str, Mapping[str, float | None]], weights: Mapping[str, float]) -> FitnessResult:
    """raw: member -> objective -> value (None / missing = not measured)."""
    members = list(raw)
    used: dict[str, float] = {}
    comps: dict[str, dict[str, float]] = {m: {} for m in members}
    total = np.zeros(len(members))
    for name, hib in OBJECTIVES:
        w = float(weights.get(name, 0.0))
        if w <= 0:
            continue
        vals = [raw[m].get(name) for m in members]
        if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in vals):
            continue
        r = rank01([float(v) for v in vals], hib)  # type: ignore[arg-type]
        used[name] = w
        total += w * r
        for m, rv in zip(members, r):
            comps[m][name] = float(rv)
    wsum = sum(used.values())
    fit = {m: float(total[i] / wsum) if wsum > 0 else 0.0 for i, m in enumerate(members)}
    return FitnessResult(fit, comps, used)
