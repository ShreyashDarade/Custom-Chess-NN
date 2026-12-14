"""The FIXED benchmark opponent pool.

Opponents: uniform random, greedy-material (1-ply), the frozen seed network, and Stockfish at low
skill levels with a node budget when a binary is available. The pool never changes during a run
and none of its members is ever trained against (self-play is member-vs-member only), so a rising
benchmark score is genuine generalisation, not adaptation to the yardstick.

Every candidate plays the SAME opening lines against every opponent (fixed per run, each line with
both colours), so differences between candidates and across generations are not opening noise.

Benchmark score = macro average of per-opponent scores (each opponent weighs equally, so beating
the random mover more often cannot hide a collapse against Stockfish). Its 95% CI uses the
per-opponent binomial variances (with +0.5/+1 smoothing).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from chess_ml.evolution.rating import Z95, PairRecord
from chess_ml.evolution.tournament import paired_specs, tally
from chess_ml.selfplay.agents import Agent, GreedyMaterialAgent, RandomAgent, StockfishAgent
from chess_ml.selfplay.game_batch import BatchStats, GameResult, play_games


@dataclass
class BenchmarkResult:
    name: str
    per_opponent: dict[str, PairRecord] = field(default_factory=dict)  # a = candidate, b = opponent

    def opponent_scores(self) -> dict[str, float]:
        return {o: (r.a_wins + 0.5 * r.draws) / r.games for o, r in self.per_opponent.items() if r.games}

    @property
    def games(self) -> int:
        return sum(r.games for r in self.per_opponent.values())

    @property
    def score(self) -> float:
        s = self.opponent_scores()
        return float(np.mean(list(s.values()))) if s else 0.0

    def ci(self) -> tuple[float, float]:
        k = len(self.per_opponent)
        if k == 0:
            return 0.0, 1.0
        var = 0.0
        for r in self.per_opponent.values():
            p = (r.a_wins + 0.5 * r.draws + 0.5) / (r.games + 1.0)
            var += p * (1 - p) / max(1, r.games)
        half = Z95 * math.sqrt(var) / k
        return max(0.0, self.score - half), min(1.0, self.score + half)

    def to_dict(self) -> dict:
        return {o: [r.a_wins, r.draws, r.b_wins] for o, r in self.per_opponent.items()}

    @classmethod
    def from_dict(cls, name: str, d: dict) -> "BenchmarkResult":
        return cls(name, {o: PairRecord(name, o, int(v[0]), int(v[1]), int(v[2])) for o, v in d.items()})


class BenchmarkPool:
    def __init__(self, seed_agent: Agent | None, stockfish_path: str | None = None, stockfish_levels: Sequence[int] = (0,),
                 stockfish_nodes: int = 2000, include_random: bool = True, include_greedy: bool = True,
                 stockfish_pool_size: int = 4):
        self.opponents: list[Agent] = []
        if include_random:
            self.opponents.append(RandomAgent("random"))
        if include_greedy:
            self.opponents.append(GreedyMaterialAgent("greedy-material"))
        if seed_agent is not None:
            self.opponents.append(seed_agent)
        self.stockfish_available = False
        if stockfish_path:
            for lvl in stockfish_levels:
                sf = StockfishAgent(stockfish_path, skill_level=int(lvl), nodes=stockfish_nodes,
                                    pool_size=stockfish_pool_size, name=f"stockfish-skill{lvl}")
                if sf.available:
                    self.opponents.append(sf)
                    self.stockfish_available = True
                else:
                    sf.close()

    @property
    def names(self) -> list[str]:
        return [o.name for o in self.opponents]

    def evaluate(self, candidates: Sequence[Agent], games_per_candidate: int, openings: Sequence[Sequence[str]],
                 rng: np.random.Generator, max_plies: int = 240, parallel: int = 64,
                 control: Callable[[], None] | None = None, stats: BatchStats | None = None,
                 on_game_end: Callable[[GameResult], None] | None = None,
                 collect_games: dict[str, list[GameResult]] | None = None) -> dict[str, BenchmarkResult]:
        """Play every candidate against every opponent; `openings` is the run's fixed suite."""
        k = max(1, len(self.opponents))
        per_opp = max(2, games_per_candidate // k)
        lines = [openings[i % len(openings)] for i in range(per_opp // 2)] if openings else [()] * (per_opp // 2)
        specs = []
        for cand in candidates:
            for opp in self.opponents:
                specs += paired_specs(cand, opp, lines, group=cand.name)
        results, _ = play_games(specs, rng, max_plies=max_plies, parallel=parallel, control=control, stats=stats,
                                on_game_end=on_game_end, record_moves=collect_games is not None)
        if collect_games is not None:
            for r in results:
                collect_games.setdefault(r.spec.tag.a, []).append(r)
        recs = tally(results)
        out = {c.name: BenchmarkResult(c.name) for c in candidates}
        for (group, a, b), rec in recs.items():
            out[a].per_opponent[b] = rec
        return out

    def close(self) -> None:
        for o in self.opponents:
            o.close()


def pool_agent_specs(seed_checkpoint: str, stockfish_path: str | None, stockfish_levels: Sequence[int] = (0,),
                     stockfish_nodes: int = 2000, include_random: bool = True, include_greedy: bool = True,
                     seed_name: str = "seed-frozen") -> dict[str, str]:
    """The fixed pool as worker agent specs (see evolution.workers.build_agent)."""
    specs: dict[str, str] = {}
    if include_random:
        specs["random"] = "random"
    if include_greedy:
        specs["greedy-material"] = "greedy"
    specs[seed_name] = f"ckpt:{seed_checkpoint}"
    if stockfish_path:
        from chess_ml.analysis.engine_pool import EnginePool

        probe = EnginePool(stockfish_path, size=1)
        ok = probe.available
        probe.close()
        if ok:
            for lvl in stockfish_levels:
                specs[f"stockfish-skill{int(lvl)}"] = f"stockfish:{int(lvl)}:{int(stockfish_nodes)}"
    return specs


def benchmark_games(candidate: str, opponents: Sequence[str], games_per_candidate: int,
                    openings: Sequence[Sequence[str]]) -> list[tuple[str, str, tuple[str, ...], tuple]]:
    """Colour-balanced games of one candidate vs every opponent on the fixed opening suite.
    Tags are (a=candidate, b=opponent, a_white, group=candidate)."""
    from chess_ml.evolution.tournament import MatchTag

    k = max(1, len(opponents))
    per_opp = max(2, games_per_candidate // k)
    lines = [tuple(openings[i % len(openings)]) for i in range(per_opp // 2)] if openings else [()] * (per_opp // 2)
    games = []
    for opp in opponents:
        for line in lines:
            games.append((candidate, opp, line, MatchTag(candidate, opp, True, candidate)))
            games.append((opp, candidate, line, MatchTag(candidate, opp, False, candidate)))
    return games
