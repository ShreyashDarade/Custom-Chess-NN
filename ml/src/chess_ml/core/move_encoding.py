"""Canonical AlphaZero 4672 move codec with side-to-move perspective mirroring.

Every legal chess move maps bijectively into [0, 4671] = 64 * 73 when oriented from
the side-to-move's perspective (ranks vertically mirrored when Black is to move).
"""

from __future__ import annotations

import chess
import numpy as np

NUM_SQUARES = 64
NUM_MOVE_PLANES = 73
POLICY_SIZE = NUM_SQUARES * NUM_MOVE_PLANES  # 4672

# 8 queen-style ray directions as (delta_file, delta_rank)
RAY_DIRECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),    # N
    (1, 1),    # NE
    (1, 0),    # E
    (1, -1),   # SE
    (0, -1),   # S
    (-1, -1),  # SW
    (-1, 0),   # W
    (-1, 1),   # NW
)
_RAY_TO_DIR = {d: i for i, d in enumerate(RAY_DIRECTIONS)}

# 8 knight hops as (delta_file, delta_rank)
KNIGHT_DELTAS: tuple[tuple[int, int], ...] = (
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
)
_KNIGHT_TO_IDX = {d: i for i, d in enumerate(KNIGHT_DELTAS)}

# 3 underpromotion piece types (Queen promotions use ray-slide plane)
UNDERPROMO_PIECES: tuple[chess.PieceType, ...] = (
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
)
_UNDERPROMO_TO_IDX = {p: i for i, p in enumerate(UNDERPROMO_PIECES)}


def orient_square(sq: int, turn: chess.Color) -> int:
    """Mirror square vertically when Black is to move so side-to-move always plays bottom->top."""
    return sq if turn == chess.WHITE else chess.square_mirror(sq)


def unorient_square(sq: int, turn: chess.Color) -> int:
    """Inverse of orient_square (square_mirror is an involution)."""
    return sq if turn == chess.WHITE else chess.square_mirror(sq)


def move_to_index(move: chess.Move, turn: chess.Color) -> int:
    """Convert a chess.Move in actual board coordinates into [0, 4671] in side-to-move frame."""
    from_sq = orient_square(move.from_square, turn)
    to_sq = orient_square(move.to_square, turn)

    df = chess.square_file(to_sq) - chess.square_file(from_sq)
    dr = chess.square_rank(to_sq) - chess.square_rank(from_sq)

    if move.promotion is not None and move.promotion != chess.QUEEN:
        if dr != 1 or df not in (-1, 0, 1):
            raise ValueError(f"Invalid underpromotion geometry: {move.uci()} for turn={turn}")
        piece_idx = _UNDERPROMO_TO_IDX[move.promotion]
        plane = 64 + (df + 1) * 3 + piece_idx
    elif (df, dr) in _KNIGHT_TO_IDX:
        plane = 56 + _KNIGHT_TO_IDX[(df, dr)]
    else:
        dist = max(abs(df), abs(dr))
        if dist == 0 or not (
            df == 0 or dr == 0 or abs(df) == abs(dr)
        ):
            raise ValueError(f"Move {move.uci()} does not match ray or knight geometry")
        step = (df // dist, dr // dist)
        dir_idx = _RAY_TO_DIR[step]
        plane = dir_idx * 7 + (dist - 1)

    return from_sq * NUM_MOVE_PLANES + plane


def index_to_move(index: int, board: chess.Board) -> chess.Move:
    """Decode action index [0, 4671] back into a chess.Move on `board`."""
    if not (0 <= index < POLICY_SIZE):
        raise ValueError(f"Policy index out of bounds: {index}")

    turn = board.turn
    oriented_from = index // NUM_MOVE_PLANES
    plane = index % NUM_MOVE_PLANES

    from_file = chess.square_file(oriented_from)
    from_rank = chess.square_rank(oriented_from)
    promotion: chess.PieceType | None = None

    if plane < 56:
        dir_idx = plane // 7
        dist = (plane % 7) + 1
        df, dr = RAY_DIRECTIONS[dir_idx]
        to_file = from_file + df * dist
        to_rank = from_rank + dr * dist
    elif plane < 64:
        df, dr = KNIGHT_DELTAS[plane - 56]
        to_file = from_file + df
        to_rank = from_rank + dr
    else:
        sub = plane - 64
        df = (sub // 3) - 1
        piece_idx = sub % 3
        to_file = from_file + df
        to_rank = from_rank + 1
        promotion = UNDERPROMO_PIECES[piece_idx]

    if not (0 <= to_file < 8 and 0 <= to_rank < 8):
        raise ValueError(f"Decoded destination off board for index {index}")

    oriented_to = chess.square(to_file, to_rank)
    actual_from = unorient_square(oriented_from, turn)
    actual_to = unorient_square(oriented_to, turn)

    # Queen promotions use plane < 56, so detect pawn reaching back rank
    if promotion is None:
        piece = board.piece_at(actual_from)
        if piece is not None and piece.piece_type == chess.PAWN and to_rank == 7:
            promotion = chess.QUEEN

    return chess.Move(actual_from, actual_to, promotion=promotion)


def legal_move_mask(board: chess.Board) -> tuple[np.ndarray, list[chess.Move], list[int]]:
    """Return boolean legal mask (4672,), ordered legal moves, and their action indices."""
    mask = np.zeros(POLICY_SIZE, dtype=np.bool_)
    moves: list[chess.Move] = []
    indices: list[int] = []
    turn = board.turn
    for move in board.legal_moves:
        idx = move_to_index(move, turn)
        mask[idx] = True
        moves.append(move)
        indices.append(idx)
    return mask, moves, indices
