"""Stockfish quality metrics: average centipawn loss (ACPL) and blunder rate.

A fixed number of an agent's own moves are sampled from its games; Stockfish evaluates the
position before the move (best play) and after it, at a fixed depth. Centipawn loss is
max(0, eval_best - eval_after) from the mover's point of view, with evaluations clipped to
+/-1000 cp (mate scores map to +/-1000) like Lichess. A blunder is a loss >= `blunder_cp`.
When Stockfish is unavailable every function returns None and callers skip the metric.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import chess
import chess.engine
import numpy as np

from chess_ml.analysis.engine_pool import EnginePool

CP_CLIP = 1000


@dataclass
class MoveSample:
    fen: str           # position before the move
    uci: str           # move played


@dataclass
class StockfishQuality:
    acpl: float
    blunder_rate: float
    n_moves: int


def _cp(score: chess.engine.PovScore, pov: chess.Color) -> int:
    return int(np.clip(score.pov(pov).score(mate_score=100_000), -CP_CLIP, CP_CLIP))


def sample_moves(games_moves: Sequence[Sequence[str]], colors: Sequence[chess.Color | None], n: int,
                 rng: np.random.Generator, skip_plies: int = 8) -> list[MoveSample]:
    """Sample up to `n` moves played by the agent (colour `colors[i]` in game i, None = both)."""
    cands: list[tuple[int, int]] = []
    for gi, (moves, color) in enumerate(zip(games_moves, colors)):
        for ply in range(skip_plies, len(moves)):
            mover = chess.WHITE if ply % 2 == 0 else chess.BLACK
            if color is None or mover == color:
                cands.append((gi, ply))
    if not cands:
        return []
    pick = rng.choice(len(cands), size=min(n, len(cands)), replace=False)
    out: list[MoveSample] = []
    for k in sorted(pick.tolist()):
        gi, ply = cands[k]
        b = chess.Board()
        for u in games_moves[gi][:ply]:
            b.push_uci(u)
        out.append(MoveSample(b.fen(), games_moves[gi][ply]))
    return out


def evaluate_moves(pool: EnginePool, samples: Sequence[MoveSample], depth: int = 8,
                   blunder_cp: int = 200) -> StockfishQuality | None:
    if not samples or not pool.available:
        return None
    limit = chess.engine.Limit(depth=depth)

    def loss(eng: chess.engine.SimpleEngine, s: MoveSample) -> int:
        b = chess.Board(s.fen)
        mover = b.turn
        before = _cp(eng.analyse(b, limit)["score"], mover)
        b.push_uci(s.uci)
        if b.is_checkmate():
            after = CP_CLIP
        elif b.is_game_over(claim_draw=False):
            after = 0
        else:
            after = _cp(eng.analyse(b, limit)["score"], mover)
        return max(0, before - after)

    losses = np.asarray(pool.map(loss, samples), dtype=np.float64)
    return StockfishQuality(float(losses.mean()), float((losses >= blunder_cp).mean()), int(len(losses)))
