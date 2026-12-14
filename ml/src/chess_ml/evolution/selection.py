"""Survivor and parent selection.

* Elitism: the top `elite_count` members by fitness survive unchanged (frozen weights, byte-copied
  checkpoints) into the next generation.
* CI-aware elimination: a non-elite member is only eliminated if the upper end of its tournament
  Elo 95% CI lies below the elite cutoff (the lowest elite's Elo point estimate). Members whose CI
  overlaps the cutoff are statistically indistinguishable from an elite and also survive, up to a
  cap that guarantees at least `min_offspring` new members per generation.
* Parents for offspring: k-tournament selection on fitness (sample k members uniformly without
  replacement, the fittest wins).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from chess_ml.evolution.population import Member


@dataclass
class SelectionResult:
    elites: list[Member]
    protected: list[Member]          # non-elite survivors (CI overlaps the elite cutoff)
    eliminated: list[Member]
    cutoff_elo: float

    @property
    def survivors(self) -> list[Member]:
        return self.elites + self.protected


def select_survivors(members: Sequence[Member], elite_count: int, min_offspring: int = 1) -> SelectionResult:
    ranked = sorted(members, key=lambda m: (-m.fitness, m.member_id))
    k = max(0, min(elite_count, len(ranked)))
    elites = ranked[:k]
    rest = ranked[k:]
    cutoff = min((m.elo for m in elites), default=float("inf"))
    cap = max(0, len(members) - k - max(0, min_offspring))
    protected: list[Member] = []
    eliminated: list[Member] = []
    for m in rest:
        if len(protected) < cap and m.elo_ci_high >= cutoff:
            protected.append(m)
        else:
            eliminated.append(m)
    return SelectionResult(elites, protected, eliminated, cutoff)


def tournament_select(members: Sequence[Member], k: int, rng: np.random.Generator) -> Member:
    if not members:
        raise ValueError("cannot select from an empty population")
    k = max(1, min(k, len(members)))
    idx = rng.choice(len(members), size=k, replace=False)
    pool = [members[i] for i in idx]
    return max(pool, key=lambda m: m.fitness)  # ties -> first sampled
