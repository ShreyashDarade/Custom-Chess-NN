"""Tactical accuracy on Lichess CC0 puzzles (sequence-aware).

Puzzle format: {id, fen, moves_uci: "a b c ...", rating, themes}. Lichess convention: moves[0] is
the opponent's setup move played on `fen`; the solver must then find moves[1], moves[3], ...
while moves[2], moves[4], ... are the opponent's forced replies. A puzzle is solved only if every
solver move matches (on the final move any checkmating move is accepted, as on Lichess).

Split hygiene: a puzzle belongs to the `fitness` split or the `heldout` split by a stable hash of
its id (sha1, independent of file order and Python's hash seed). Evolution fitness uses only
`fitness`; `heldout` is reserved for final reporting.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np


@dataclass(frozen=True)
class Puzzle:
    id: str
    fen: str
    moves: tuple[str, ...]
    rating: int = 0
    themes: str = ""


@dataclass
class PuzzleScore:
    puzzle_accuracy: float      # fraction of puzzles fully solved
    move_accuracy: float        # fraction of solver moves found (following the forced line)
    n_puzzles: int
    n_moves: int


def puzzle_split(puzzle_id: str) -> str:
    h = hashlib.sha1(puzzle_id.encode("utf-8")).digest()
    return "fitness" if h[0] % 2 == 0 else "heldout"


def load_puzzles(path: str | Path, split: str | None = None, max_puzzles: int | None = None) -> list[Puzzle]:
    p = Path(path)
    if not p.is_file():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    out: list[Puzzle] = []
    for r in raw:
        moves = tuple(str(r.get("moves_uci", "")).split())
        if len(moves) < 2:
            continue
        pid = str(r.get("id", ""))
        if split is not None and puzzle_split(pid) != split:
            continue
        out.append(Puzzle(pid, r["fen"], moves, int(r.get("rating", 0) or 0), str(r.get("themes", ""))))
    out.sort(key=lambda z: z.id)  # deterministic order
    if max_puzzles is not None and len(out) > max_puzzles:
        out = out[:max_puzzles]
    return out


def evaluate_puzzles(agent, puzzles: Sequence[Puzzle]) -> PuzzleScore:
    """`agent` is a `selfplay.agents.NeuralAgent`; moves are its arg-max choices, batched across
    all puzzles that are still alive at each solver step."""
    states: list[tuple[int, chess.Board, int]] = []   # (puzzle idx, board, next solver move index)
    solved = np.ones(len(puzzles), dtype=bool)
    n_moves = hits = 0
    for i, pz in enumerate(puzzles):
        b = chess.Board(pz.fen)
        try:
            b.push_uci(pz.moves[0])
        except ValueError:
            solved[i] = False
            continue
        states.append((i, b, 1))
    while states:
        boards = [b for _, b, _ in states]
        legal = [list(b.legal_moves) for b in boards]
        keep = [k for k, ms in enumerate(legal) if ms]
        nxt: list[tuple[int, chess.Board, int]] = []
        if keep:
            _, _, _, _, logits, _ = agent.evaluate([boards[k] for k in keep], [legal[k] for k in keep])
            for j, k in enumerate(keep):
                i, b, mi = states[k]
                pz = puzzles[i]
                choice = legal[k][int(np.argmax(logits[j]))]
                sol = chess.Move.from_uci(pz.moves[mi])
                last = mi == len(pz.moves) - 1
                ok = choice == sol
                if not ok and last:
                    b.push(choice)
                    ok = b.is_checkmate()
                    b.pop()
                n_moves += 1
                hits += ok
                if not ok:
                    solved[i] = False
                    continue
                b.push(sol)
                if mi + 1 < len(pz.moves):
                    try:
                        b.push_uci(pz.moves[mi + 1])
                    except ValueError:
                        continue
                    if mi + 2 < len(pz.moves):
                        nxt.append((i, b, mi + 2))
        for k, ms in enumerate(legal):
            if not ms:
                solved[states[k][0]] = False
        states = nxt
    return PuzzleScore(
        puzzle_accuracy=float(solved.mean()) if len(puzzles) else 0.0,
        move_accuracy=hits / max(1, n_moves),
        n_puzzles=len(puzzles),
        n_moves=n_moves,
    )
