"""Matches and round-robin tournaments on top of the vectorised game batch.

Colour balance: every opening line is played twice with colours swapped, so each pairing has the
same number of White and Black games and opening advantages cancel. Openings come from the human
opening tree (popularity-weighted random walk), different per pairing for variety.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from chess_ml.evolution.rating import PairRecord
from chess_ml.rpc.generated import ml_service_pb2 as pb
from chess_ml.selfplay.agents import Agent
from chess_ml.selfplay.game_batch import BatchStats, GameResult, GameSpec, play_games
from chess_ml.selfplay.openings import OpeningBook


@dataclass(frozen=True)
class MatchTag:
    a: str
    b: str
    a_white: bool
    group: str = ""


def paired_specs(a: Agent, b: Agent, openings: Sequence[Sequence[str]], group: str = "") -> list[GameSpec]:
    """Two games per opening line, colours swapped."""
    specs: list[GameSpec] = []
    for line in openings:
        specs.append(GameSpec(a, b, tuple(line), tag=MatchTag(a.name, b.name, True, group)))
        specs.append(GameSpec(b, a, tuple(line), tag=MatchTag(a.name, b.name, False, group)))
    return specs


def tally(results: Sequence[GameResult]) -> dict[tuple[str, str, str], PairRecord]:
    """Aggregate results into PairRecords keyed by (group, a, b) using each spec's MatchTag."""
    out: dict[tuple[str, str, str], PairRecord] = {}
    for r in results:
        tag: MatchTag = r.spec.tag
        rec = out.setdefault((tag.group, tag.a, tag.b), PairRecord(tag.a, tag.b))
        a_score = r.white_score if tag.a_white else 1.0 - r.white_score
        if a_score == 1.0:
            rec.a_wins += 1
        elif a_score == 0.0:
            rec.b_wins += 1
        else:
            rec.draws += 1
    return out


def games_per_pair(budget: int, n_players: int) -> int:
    pairs = n_players * (n_players - 1) // 2
    if pairs == 0:
        return 0
    g = budget // pairs
    return max(2, g - (g % 2))


def round_robin(agents: Sequence[Agent], budget: int, book: OpeningBook, rng: np.random.Generator,
                max_plies: int = 240, parallel: int = 64, control: Callable[[], None] | None = None,
                stats: BatchStats | None = None, opening_plies: int = 8,
                on_game_end: Callable[[GameResult], None] | None = None) -> list[PairRecord]:
    """Round robin over `agents` with `budget` total games split evenly (and evenly coloured)."""
    gpp = games_per_pair(budget, len(agents))
    specs: list[GameSpec] = []
    for a, b in combinations(agents, 2):
        lines = book.suite(gpp // 2, rng, max_plies=opening_plies)
        specs += paired_specs(a, b, lines, group="rr")
    # interleave pairings so concurrently running games share few distinct agents per step
    results, _ = play_games(specs, rng, max_plies=max_plies, parallel=parallel, control=control, stats=stats,
                            on_game_end=on_game_end)
    recs = tally(results)
    return [recs[k] for k in sorted(recs)]


def match(a: Agent, b: Agent, openings: Sequence[Sequence[str]], rng: np.random.Generator, max_plies: int = 240,
          parallel: int = 64, control: Callable[[], None] | None = None, stats: BatchStats | None = None,
          on_game_end: Callable[[GameResult], None] | None = None) -> PairRecord:
    results, _ = play_games(paired_specs(a, b, openings, group="match"), rng, max_plies=max_plies,
                            parallel=parallel, control=control, stats=stats, on_game_end=on_game_end)
    recs = tally(results)
    return next(iter(recs.values())) if recs else PairRecord(a.name, b.name)


def to_pb(records: Sequence[PairRecord]) -> list[pb.PairwiseResult]:
    return [pb.PairwiseResult(a=r.a, b=r.b, a_wins=r.a_wins, draws=r.draws, b_wins=r.b_wins) for r in records]


def member_wdl(records: Sequence[PairRecord], name: str) -> tuple[int, int, int]:
    w = d = l_ = 0
    for r in records:
        if r.a == name:
            w += r.a_wins; d += r.draws; l_ += r.b_wins  # noqa: E702
        elif r.b == name:
            w += r.b_wins; d += r.draws; l_ += r.a_wins  # noqa: E702
    return w, d, l_
