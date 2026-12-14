"""Champion gating: promotion requires statistically significant superiority AND no regression.

A challenger replaces the champion only if BOTH hold:
  (a) the Wilson 95% lower bound of its score against the champion over `gating_games`
      (colour-balanced, fixed openings) is > 0.5, and
  (b) its fixed-benchmark score >= champion benchmark score - `min_promotion_margin`.
Otherwise the champion is retained, so the published champion can never get worse by chance.
"""

from __future__ import annotations

from dataclasses import dataclass

from chess_ml.evolution.rating import PairRecord, wilson_interval


@dataclass
class GatingDecision:
    promote: bool
    score: float
    wilson_low: float
    wilson_high: float
    games: int
    challenger_benchmark: float
    champion_benchmark: float
    reason: str

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def decide(record: PairRecord, challenger_benchmark: float, champion_benchmark: float,
           min_promotion_margin: float) -> GatingDecision:
    """`record`: a = challenger, b = champion."""
    n = record.games
    score = (record.a_wins + 0.5 * record.draws) / n if n else 0.5
    lo, hi = wilson_interval(score, n)
    head_to_head = lo > 0.5
    no_regression = challenger_benchmark >= champion_benchmark - min_promotion_margin
    if head_to_head and no_regression:
        reason = f"promoted: Wilson LB {lo:.3f} > 0.5 and benchmark {challenger_benchmark:.3f} >= {champion_benchmark:.3f} - {min_promotion_margin:.3f}"
    elif not head_to_head:
        reason = f"retained champion: Wilson LB {lo:.3f} <= 0.5 (score {score:.3f} over {n} games)"
    else:
        reason = (f"retained champion: benchmark regression {challenger_benchmark:.3f} < "
                  f"{champion_benchmark:.3f} - {min_promotion_margin:.3f}")
    return GatingDecision(head_to_head and no_regression, score, lo, hi, n, challenger_benchmark,
                          champion_benchmark, reason)
