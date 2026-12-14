"""Fast move <-> policy-index mapping for the self-play hot path.

`core.move_encoding.move_to_index` is exact but does Python geometry per move. Here every
(turn, from, to) pair is precomputed once into a lookup table, so mapping all legal moves of a
position is a handful of list lookups. Underpromotions (rare) fall back to the exact codec.
Tests assert equality with `move_to_index` on many positions.
"""

from __future__ import annotations

from collections.abc import Sequence

import chess
import numpy as np

from chess_ml.core.move_encoding import move_to_index


def _build_table() -> tuple[list[int], list[int]]:
    tables = []
    for turn in (chess.BLACK, chess.WHITE):
        t = [-1] * 4096
        for f in range(64):
            for to in range(64):
                if f == to:
                    continue
                try:
                    t[f * 64 + to] = move_to_index(chess.Move(f, to), turn)
                except (ValueError, KeyError):
                    pass
        tables.append(t)
    return tables[0], tables[1]


_TABLE_BLACK, _TABLE_WHITE = _build_table()


def legal_indices(board: chess.Board, moves: Sequence[chess.Move]) -> np.ndarray:
    """Policy indices (int64) of `moves` (legal in `board`) in the side-to-move frame."""
    table = _TABLE_WHITE if board.turn else _TABLE_BLACK
    turn = board.turn
    out = [
        table[m.from_square * 64 + m.to_square]
        if (m.promotion is None or m.promotion == chess.QUEEN)
        else move_to_index(m, turn)
        for m in moves
    ]
    return np.asarray(out, dtype=np.int64)


def index_of(board: chess.Board, move: chess.Move) -> int:
    if move.promotion is None or move.promotion == chess.QUEEN:
        return (_TABLE_WHITE if board.turn else _TABLE_BLACK)[move.from_square * 64 + move.to_square]
    return move_to_index(move, board.turn)
