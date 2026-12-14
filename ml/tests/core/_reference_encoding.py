"""FROZEN reference copy of the ORIGINAL (slow, per-square) encoder.

Used only by tests to prove the optimised `chess_ml.core.board_encoding` is bit-identical. Do not edit."""

from __future__ import annotations

import math
from dataclasses import dataclass

import chess
import numpy as np

from chess_ml.core.profiles import (  # re-exported for convenience
    NUM_PERSONALITIES,
    NUM_SKILL_TIERS,
    PERSONALITIES,
    PERSONALITY_TO_ID,
    SKILL_TIERS,
    elo_to_tier_idx,
)

NUM_BOARD_CHANNELS = 22
__all__ = [
    "CONTEXT_DIM", "NUM_BOARD_CHANNELS", "NUM_PERSONALITIES", "NUM_SKILL_TIERS", "PERSONALITIES",
    "PERSONALITY_TO_ID", "SKILL_TIERS", "PositionContext", "build_context_from_board",
    "compute_game_phase", "elo_to_tier_idx", "encode_board", "encode_context_vector",
]

CONTEXT_DIM = 24  # Elo, RBF skill basis, opponent diff, time control, clock, complexity, phase

def compute_game_phase(board: chess.Board) -> float:
    """Return game phase in [0.0 (endgame), 1.0 (opening)]."""
    phase_weights = {
        chess.KNIGHT: 1,
        chess.BISHOP: 1,
        chess.ROOK: 2,
        chess.QUEEN: 4,
    }
    total = 0
    for pt, w in phase_weights.items():
        total += w * (len(board.pieces(pt, chess.WHITE)) + len(board.pieces(pt, chess.BLACK)))
    return min(1.0, total / 24.0)


def _fill_bitboard(plane: np.ndarray, bb: chess.Bitboard, flip: bool) -> None:
    for sq in chess.SquareSet(bb):
        r = chess.square_rank(sq)
        f = chess.square_file(sq)
        if flip:
            r = 7 - r
        plane[r, f] = 1.0


def encode_board(board: chess.Board) -> np.ndarray:
    """Encode board state as float32 tensor of shape (22, 8, 8) oriented to side-to-move."""
    planes = np.zeros((NUM_BOARD_CHANNELS, 8, 8), dtype=np.float32)
    us = board.turn
    them = not us
    flip = us == chess.BLACK

    piece_order = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
    for idx, pt in enumerate(piece_order):
        _fill_bitboard(planes[idx], board.pieces(pt, us), flip)
        _fill_bitboard(planes[6 + idx], board.pieces(pt, them), flip)

    # Channel 12: repetition flag
    if board.is_repetition(2):
        planes[12].fill(1.0)

    # Channels 13..16: castling rights oriented to us / them
    if board.has_kingside_castling_rights(us):
        planes[13].fill(1.0)
    if board.has_queenside_castling_rights(us):
        planes[14].fill(1.0)
    if board.has_kingside_castling_rights(them):
        planes[15].fill(1.0)
    if board.has_queenside_castling_rights(them):
        planes[16].fill(1.0)

    # Channel 17: en passant square
    if board.ep_square is not None:
        r = chess.square_rank(board.ep_square)
        f = chess.square_file(board.ep_square)
        if flip:
            r = 7 - r
        planes[17, r, f] = 1.0

    # Channel 18: halfmove clock normalized
    planes[18].fill(min(1.0, board.halfmove_clock / 100.0))

    # Channel 19: material phase (1 = opening, 0 = endgame)
    planes[19].fill(compute_game_phase(board))

    # Channels 20 & 21: normalized attacker density maps (tactical tension)
    for sq in chess.SQUARES:
        r = chess.square_rank(sq)
        f = chess.square_file(sq)
        if flip:
            r = 7 - r
        us_att = len(board.attackers(us, sq))
        them_att = len(board.attackers(them, sq))
        if us_att:
            planes[20, r, f] = min(1.0, us_att / 4.0)
        if them_att:
            planes[21, r, f] = min(1.0, them_att / 4.0)

    return planes


@dataclass(frozen=True)
class PositionContext:
    target_elo: float = 1400.0
    opponent_elo: float = 1400.0
    personality_id: int = 7  # balanced_tournament
    time_control_base_sec: float = 300.0
    time_control_inc_sec: float = 3.0
    remaining_clock_sec: float = 300.0
    ply: int = 0
    num_legal_moves: int = 20
    num_captures: int = 0
    num_checks: int = 0
    is_in_check: bool = False
    phase: float = 1.0


def build_context_from_board(
    board: chess.Board,
    target_elo: float = 1400.0,
    opponent_elo: float | None = None,
    personality: str | int = "balanced_tournament",
    time_control_base_sec: float = 300.0,
    time_control_inc_sec: float = 3.0,
    remaining_clock_sec: float | None = None,
) -> PositionContext:
    """Compute structural + timing context features directly from a chess.Board."""
    if isinstance(personality, str):
        p_id = PERSONALITY_TO_ID.get(personality, 7)
    else:
        p_id = int(personality) % NUM_PERSONALITIES

    legal = list(board.legal_moves)
    captures = sum(1 for m in legal if board.is_capture(m))
    checks = sum(1 for m in legal if board.gives_check(m))
    opp_elo = float(target_elo if opponent_elo is None else opponent_elo)
    rem_sec = float(time_control_base_sec if remaining_clock_sec is None else remaining_clock_sec)

    return PositionContext(
        target_elo=float(target_elo),
        opponent_elo=opp_elo,
        personality_id=p_id,
        time_control_base_sec=float(max(10.0, time_control_base_sec)),
        time_control_inc_sec=float(max(0.0, time_control_inc_sec)),
        remaining_clock_sec=float(max(0.0, rem_sec)),
        ply=board.ply(),
        num_legal_moves=len(legal),
        num_captures=captures,
        num_checks=checks,
        is_in_check=board.is_check(),
        phase=compute_game_phase(board),
    )


def encode_context_vector(ctx: PositionContext) -> np.ndarray:
    """Encode PositionContext into float32 vector of shape (24,) for neural conditioning."""
    vec = np.zeros(CONTEXT_DIM, dtype=np.float32)

    elo_norm = np.clip((ctx.target_elo - 400.0) / 2000.0, 0.0, 1.2)
    opp_norm = np.clip((ctx.opponent_elo - 400.0) / 2000.0, 0.0, 1.2)
    elo_diff = np.clip((ctx.target_elo - ctx.opponent_elo) / 800.0, -1.0, 1.0)

    vec[0] = elo_norm
    vec[1] = opp_norm
    vec[2] = elo_diff

    # 8 RBF basis functions spanning 500..2300 Elo (smooth skill representation)
    centers = (600.0, 850.0, 1100.0, 1350.0, 1600.0, 1850.0, 2100.0, 2350.0)
    for i, c in enumerate(centers):
        vec[3 + i] = math.exp(-((ctx.target_elo - c) ** 2) / (2.0 * 220.0**2))

    # Time control & clock urgency
    vec[11] = min(1.5, math.log1p(ctx.time_control_base_sec) / math.log1p(1800.0))
    vec[12] = min(1.5, ctx.time_control_inc_sec / 30.0)
    vec[13] = np.clip(ctx.remaining_clock_sec / max(1.0, ctx.time_control_base_sec), 0.0, 1.5)
    vec[14] = 1.0 if ctx.remaining_clock_sec < 30.0 else 0.0

    # Tactical / positional complexity signals
    vec[15] = min(1.5, ctx.ply / 80.0)
    vec[16] = min(1.5, ctx.num_legal_moves / 45.0)
    vec[17] = min(1.5, ctx.num_captures / 12.0)
    vec[18] = min(1.5, ctx.num_checks / 6.0)
    vec[19] = 1.0 if ctx.is_in_check else 0.0
    vec[20] = ctx.phase
    vec[21] = 1.0 if ctx.ply < 16 else 0.0  # opening region indicator
    vec[22] = 1.0 if (16 <= ctx.ply < 56 and ctx.phase > 0.35) else 0.0  # middlegame
    vec[23] = 1.0 if ctx.phase <= 0.35 else 0.0  # endgame

    return vec
