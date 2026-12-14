"""Vectorised play of many concurrent games.

Each step gathers every game whose side to move is controlled by the same agent and asks that
agent for all of those moves at once, so a neural agent costs ONE batched forward pass per step no
matter how many games it is playing. Games are refilled from the queue as they finish, so the
batch stays full. Termination uses python-chess rules: checkmate, stalemate, insufficient material,
the fifty-move rule (claimable, applied automatically), threefold repetition (claimable, applied
automatically) and a `max_plies` draw adjudication.

Positions played by agents flagged for recording become training samples
(planes, context, style id, legal-move indices, played move or search visit distribution,
behaviour log-prob, network value, and the final outcome from the mover's point of view).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import chess
import numpy as np

from chess_ml.selfplay.agents import Agent, Decision
from chess_ml.selfplay.openings import apply_line


class StopRequested(Exception):
    """Raised by a control hook to abort a batch of games (run stopping)."""


@dataclass
class GameSpec:
    white: Agent
    black: Agent
    opening: Sequence[str] = ()
    record_white: bool = False
    record_black: bool = False
    tag: Any = None


@dataclass
class GameResult:
    spec: GameSpec
    result: str                    # "1-0" | "0-1" | "1/2-1/2"
    termination: str               # checkmate | stalemate | insufficient_material | fifty_moves | threefold | max_plies
    plies: int
    moves: list[str] = field(default_factory=list)  # UCI, including the opening
    opening_plies: int = 0

    @property
    def white_score(self) -> float:
        return 1.0 if self.result == "1-0" else 0.0 if self.result == "0-1" else 0.5

    @property
    def winner(self) -> bool | None:
        return chess.WHITE if self.result == "1-0" else chess.BLACK if self.result == "0-1" else None


@dataclass
class SampleSet:
    """Training samples for one agent, ready for the Track B trainer."""

    planes: np.ndarray            # (N,22,8,8) float32
    ctx: np.ndarray               # (N,24) float32
    styles: np.ndarray            # (N,) int64
    legal_idx: np.ndarray         # (N,L) int64 policy indices, padded with -1
    chosen_pos: np.ndarray        # (N,) int64 position of the played move in the legal list
    outcome: np.ndarray           # (N,) float32 final result from the mover's POV: +1 / 0 / -1
    behaviour_logp: np.ndarray    # (N,) float32
    values: np.ndarray            # (N,) float32 network value at play time
    targets: np.ndarray | None = None  # (N,L) float32 visit distribution (search self-play)

    def __len__(self) -> int:
        return int(self.planes.shape[0])

    @staticmethod
    def concat(parts: Sequence["SampleSet"]) -> "SampleSet | None":
        parts = [p for p in parts if p is not None and len(p)]
        if not parts:
            return None
        width = max(p.legal_idx.shape[1] for p in parts)

        def pad(a: np.ndarray, fill: float) -> np.ndarray:
            if a.shape[1] == width:
                return a
            out = np.full((a.shape[0], width), fill, dtype=a.dtype)
            out[:, : a.shape[1]] = a
            return out

        has_t = all(p.targets is not None for p in parts)
        return SampleSet(
            planes=np.concatenate([p.planes for p in parts]),
            ctx=np.concatenate([p.ctx for p in parts]),
            styles=np.concatenate([p.styles for p in parts]),
            legal_idx=np.concatenate([pad(p.legal_idx, -1) for p in parts]),
            chosen_pos=np.concatenate([p.chosen_pos for p in parts]),
            outcome=np.concatenate([p.outcome for p in parts]),
            behaviour_logp=np.concatenate([p.behaviour_logp for p in parts]),
            values=np.concatenate([p.values for p in parts]),
            targets=np.concatenate([pad(p.targets, 0.0) for p in parts]) if has_t else None,  # type: ignore[arg-type]
        )


@dataclass
class _Rec:
    planes: list[np.ndarray] = field(default_factory=list)
    ctx: list[np.ndarray] = field(default_factory=list)
    styles: list[int] = field(default_factory=list)
    legal_idx: list[np.ndarray] = field(default_factory=list)
    chosen: list[int] = field(default_factory=list)
    blogp: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    targets: list[np.ndarray] = field(default_factory=list)
    colors: list[bool] = field(default_factory=list)


@dataclass
class _Game:
    spec: GameSpec
    board: chess.Board
    legal: list[chess.Move]
    opening_plies: int
    rec: dict[str, _Rec] = field(default_factory=dict)


@dataclass
class BatchStats:
    games: int = 0
    plies: int = 0
    neural_positions: int = 0
    steps: int = 0
    seconds: float = 0.0
    illegal_fallbacks: int = 0

    @property
    def positions_per_sec(self) -> float:
        return self.plies / self.seconds if self.seconds > 0 else 0.0

    @property
    def games_per_sec(self) -> float:
        return self.games / self.seconds if self.seconds > 0 else 0.0


# Material adjudication. Policy-only networks often fail to convert won positions within the ply budget;
# scoring those games as draws starves selection and value training of signal. A game is adjudicated as a
# win when one side is ADJUDICATE_EARLY_MARGIN pawns ahead (after ADJUDICATE_EARLY_MIN_PLY), or at the ply
# limit when one side is ADJUDICATE_LIMIT_MARGIN pawns ahead; otherwise the ply limit is a draw.
ADJUDICATE_EARLY_MARGIN = 10.0
ADJUDICATE_EARLY_MIN_PLY = 30
ADJUDICATE_LIMIT_MARGIN = 3.0
_PIECE_VALUES = ((chess.PAWN, 1.0), (chess.KNIGHT, 3.0), (chess.BISHOP, 3.0), (chess.ROOK, 5.0), (chess.QUEEN, 9.0))


def material_balance(board: chess.Board) -> float:
    """White material minus black material, in pawns."""
    return sum(v * (len(board.pieces(p, chess.WHITE)) - len(board.pieces(p, chess.BLACK))) for p, v in _PIECE_VALUES)


def _terminal(board: chess.Board, legal: list[chess.Move], max_plies: int) -> tuple[str, str] | None:
    """(result, termination) if the game is over, else None. `legal` = legal moves of `board`."""
    if not legal:
        if board.is_check():
            return ("0-1" if board.turn == chess.WHITE else "1-0"), "checkmate"
        return "1/2-1/2", "stalemate"
    if board.is_insufficient_material():
        return "1/2-1/2", "insufficient_material"
    if board.halfmove_clock >= 100:
        return "1/2-1/2", "fifty_moves"
    if board.halfmove_clock >= 4 and board.is_repetition(3):
        return "1/2-1/2", "threefold"
    at_limit = board.ply() >= max_plies
    if at_limit or board.ply() >= ADJUDICATE_EARLY_MIN_PLY:
        bal = material_balance(board)
        margin = ADJUDICATE_LIMIT_MARGIN if at_limit else ADJUDICATE_EARLY_MARGIN
        if abs(bal) >= margin:
            return ("1-0" if bal > 0 else "0-1"), "adjudication"
    if at_limit:
        return "1/2-1/2", "max_plies"
    return None


def play_games(
    specs: Sequence[GameSpec],
    rng: np.random.Generator,
    max_plies: int = 240,
    parallel: int = 64,
    control: Callable[[], None] | None = None,
    on_game_end: Callable[[GameResult], None] | None = None,
    record_moves: bool = False,
    stats: BatchStats | None = None,
    control_every: int = 4,
) -> tuple[list[GameResult], dict[str, SampleSet]]:
    """Play all `specs` with up to `parallel` games in flight. Returns results (same order as
    `specs`) and recorded samples keyed by agent name. `control()` is called every few steps and
    may block (pause) or raise `StopRequested`."""
    stats = stats if stats is not None else BatchStats()
    t0 = time.perf_counter()
    results: list[GameResult | None] = [None] * len(specs)
    samples: dict[str, list[SampleSet]] = {}
    queue = list(range(len(specs)))[::-1]
    active: dict[int, _Game] = {}
    parallel = max(1, int(parallel))

    def finish(gi: int, g: _Game, result: str, term: str) -> None:
        moves = [m.uci() for m in g.board.move_stack] if record_moves else []
        res = GameResult(g.spec, result, term, g.board.ply(), moves, g.opening_plies)
        results[gi] = res
        stats.games += 1
        winner = res.winner
        for name, rec in g.rec.items():
            if not rec.chosen:
                continue
            outcome = np.asarray(
                [0.0 if winner is None else (1.0 if c == winner else -1.0) for c in rec.colors], dtype=np.float32
            )
            width = max(len(ix) for ix in rec.legal_idx)
            legal = np.full((len(rec.legal_idx), width), -1, dtype=np.int64)
            targets = np.zeros((len(rec.legal_idx), width), dtype=np.float32) if rec.targets else None
            for k, ix in enumerate(rec.legal_idx):
                legal[k, : len(ix)] = ix
                if targets is not None:
                    targets[k, : len(ix)] = rec.targets[k]
            samples.setdefault(name, []).append(SampleSet(
                planes=np.stack(rec.planes), ctx=np.stack(rec.ctx), styles=np.asarray(rec.styles, dtype=np.int64),
                legal_idx=legal, chosen_pos=np.asarray(rec.chosen, dtype=np.int64), outcome=outcome,
                behaviour_logp=np.asarray(rec.blogp, dtype=np.float32), values=np.asarray(rec.values, dtype=np.float32),
                targets=targets,
            ))
        if on_game_end is not None:
            on_game_end(res)

    def start(gi: int) -> None:
        spec = specs[gi]
        board = apply_line(chess.Board(), list(spec.opening))
        legal = list(board.legal_moves)
        g = _Game(spec, board, legal, board.ply())
        term = _terminal(board, legal, max_plies)
        if term is not None:
            finish(gi, g, *term)
        else:
            active[gi] = g

    step = 0
    try:
        while queue or active:
            while queue and len(active) < parallel:
                start(queue.pop())
            if not active:
                continue
            if control is not None and step % control_every == 0:
                control()
            step += 1
            # group games by the agent to move
            groups: dict[int, tuple[Agent, list[int]]] = {}
            for gi, g in active.items():
                agent = g.spec.white if g.board.turn == chess.WHITE else g.spec.black
                groups.setdefault(id(agent), (agent, []))[1].append(gi)
            for agent, gis in groups.values():
                boards = [active[gi].board for gi in gis]
                legal = [active[gi].legal for gi in gis]
                rec_flags = [
                    (active[gi].spec.record_white if active[gi].board.turn == chess.WHITE else active[gi].spec.record_black)
                    for gi in gis
                ]
                want = any(rec_flags)
                dec: Decision = agent.select(boards, legal, rng, record=want)
                if agent.kind == "neural":
                    stats.neural_positions += len(gis)
                for j, gi in enumerate(gis):
                    g = active[gi]
                    mv = dec.moves[j]
                    if mv not in g.legal:  # never trust an agent: fall back to a legal move
                        stats.illegal_fallbacks += 1
                        mv = g.legal[int(rng.integers(len(g.legal)))]
                    elif rec_flags[j] and dec.planes is not None:
                        rec = g.rec.setdefault(agent.name, _Rec())
                        rec.planes.append(dec.planes[j])
                        rec.ctx.append(dec.ctx[j])
                        rec.styles.append(int(dec.styles[j]))
                        rec.legal_idx.append(dec.legal_idx[j])
                        rec.chosen.append(int(dec.chosen_pos[j]))
                        rec.blogp.append(float(dec.behaviour_logp[j]))
                        rec.values.append(float(dec.values[j]))
                        rec.colors.append(g.board.turn)
                        if dec.targets is not None:
                            rec.targets.append(dec.targets[j])
                    g.board.push(mv)
                    stats.plies += 1
                    g.legal = list(g.board.legal_moves)
                    term = _terminal(g.board, g.legal, max_plies)
                    if term is not None:
                        del active[gi]
                        finish(gi, g, *term)
            stats.steps += 1
    finally:
        stats.seconds += time.perf_counter() - t0

    merged = {name: SampleSet.concat(parts) for name, parts in samples.items()}
    return [r for r in results if r is not None], {k: v for k, v in merged.items() if v is not None}
