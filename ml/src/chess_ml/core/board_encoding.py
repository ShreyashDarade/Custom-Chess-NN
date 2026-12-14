"""Board tensor (22x8x8) and conditioning context vector (24) encoders, side-to-move oriented.

Performance notes
-----------------
The encoders are on the hot path of self-play, tournaments and serving. They are implemented with
bitboard arithmetic (python-chess integer masks) plus one vectorised ``numpy.unpackbits`` per call,
instead of per-square ``board.attackers`` queries. Outputs are bit-identical to the original
per-square implementation (``ml/tests/core/test_board_encoding_equivalence.py`` checks this on
thousands of random-game positions). ``encode_boards`` amortises the numpy overhead over a batch.

Plane layout (all oriented so the side to move plays "up"; ranks mirrored when Black is to move):
  0-5   our P,N,B,R,Q,K            6-11  their P,N,B,R,Q,K
  12    repetition (position occurred before)
  13-16 castling rights: our K-side, our Q-side, their K-side, their Q-side
  17    en-passant square           18    halfmove clock / 100 (capped at 1)
  19    material phase (1 opening .. 0 endgame)
  20/21 attacker density for us / them: min(1, attackers / 4)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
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
    "compute_game_phase", "elo_to_tier_idx", "encode_board", "encode_boards", "encode_context_vector",
    "move_counts", "dynamic_context_fields",
]

CONTEXT_DIM = 24  # Elo, RBF skill basis, opponent diff, time control, clock, complexity, phase

_PIECE_ORDER = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
_BB_SQUARES = chess.BB_SQUARES
_BB_PAWN_ATTACKS = chess.BB_PAWN_ATTACKS
_BB_KNIGHT_ATTACKS = chess.BB_KNIGHT_ATTACKS
_BB_KING_ATTACKS = chess.BB_KING_ATTACKS
_BB_DIAG_ATTACKS = chess.BB_DIAG_ATTACKS
_BB_DIAG_MASKS = chess.BB_DIAG_MASKS
_BB_RANK_ATTACKS = chess.BB_RANK_ATTACKS
_BB_RANK_MASKS = chess.BB_RANK_MASKS
_BB_FILE_ATTACKS = chess.BB_FILE_ATTACKS
_BB_FILE_MASKS = chess.BB_FILE_MASKS
_popcount = chess.popcount
_between = chess.between
_BB_RAYS = chess.BB_RAYS


def compute_game_phase(board: chess.Board) -> float:
    """Return game phase in [0.0 (endgame), 1.0 (opening)]."""
    # N=1, B=1, R=2, Q=4 summed over both colours, normalised by the starting total (24).
    total = (
        _popcount(board.knights)
        + _popcount(board.bishops)
        + 2 * _popcount(board.rooks)
        + 4 * _popcount(board.queens)
    )
    return min(1.0, total / 24.0)


def _scan(mask: int):
    """Yield set-bit square indices of a bitboard (LSB first)."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


_NOT_FILE_A = chess.BB_ALL & ~chess.BB_FILE_A
_NOT_FILE_H = chess.BB_ALL & ~chess.BB_FILE_H
_BB_ALL = chess.BB_ALL


def _attack_count_masks(board: chess.Board, color: chess.Color) -> tuple[int, int, int]:
    """Bit-sliced per-square attacker counts of `color` as three bitboards (bit0, bit1, >=4 flag).

    Each attack set is added with a ripple-carry adder on whole bitboards (a few integer operations
    per piece). Pawn attacks are added per capture direction: within one direction no two pawns hit
    the same square, so two shifted bitboards replace a per-pawn loop."""
    occ = board.occupied
    co = board.occupied_co[color]
    pawns = board.pawns & co
    if color:  # white pawns capture "up"
        a1 = (pawns << 7) & _NOT_FILE_H
        a2 = (pawns << 9) & _NOT_FILE_A & _BB_ALL
    else:
        a1 = (pawns >> 9) & _NOT_FILE_H
        a2 = (pawns >> 7) & _NOT_FILE_A
    a1 &= _BB_ALL
    # counter state after adding a1 and a2: bit0 = a1 ^ a2, bit1 = a1 & a2
    c0 = a1 ^ a2
    c1 = a1 & a2
    c2 = 0
    attacks: list[int] = []
    for sq in _scan(board.knights & co):
        attacks.append(_BB_KNIGHT_ATTACKS[sq])
    for sq in _scan(board.kings & co):
        attacks.append(_BB_KING_ATTACKS[sq])
    diag = (board.bishops | board.queens) & co
    ortho = (board.rooks | board.queens) & co
    for sq in _scan(diag | ortho):
        a = 0
        bb = _BB_SQUARES[sq]
        if bb & diag:
            a = _BB_DIAG_ATTACKS[sq][_BB_DIAG_MASKS[sq] & occ]
        if bb & ortho:
            a |= _BB_RANK_ATTACKS[sq][_BB_RANK_MASKS[sq] & occ] | _BB_FILE_ATTACKS[sq][_BB_FILE_MASKS[sq] & occ]
        attacks.append(a)
    for a in attacks:
        carry0 = c0 & a
        c0 ^= a
        c2 |= c1 & carry0
        c1 ^= carry0
    return c0, c1, c2


def _is_repetition2(board: chess.Board) -> bool:
    """Exactly ``board.is_repetition(2)``, with a cheap pre-filter.

    A repetition can only be found among the positions before the last `halfmove_clock` moves
    (python-chess stops replaying at the first irreversible move and every zeroing move is
    irreversible), and a repeated position has the same occupancy. Only when such a candidate
    exists do we call the exact python-chess routine."""
    h = board.halfmove_clock
    if h <= 0:
        return False
    stack = board._stack  # noqa: SLF001 - read-only access to python-chess board states
    occ = board.occupied
    n = len(stack)
    for i in range(n - 1, max(-1, n - 1 - h), -1):
        if stack[i].occupied == occ:
            return board.is_repetition(2)
    return False


# masks per board: 12 piece planes, 5 flag planes (repetition, castling x4), en passant,
# then 3 attack-count bit planes for us and 3 for them
_MASKS_PER_BOARD = 24
_ATTACK_WEIGHTS = np.array([0.25, 0.5, 0.25], dtype=np.float32)[None, None, :, None]


def encode_boards(boards: Sequence[chess.Board]) -> np.ndarray:
    """Vectorised batch encoder: float32 (N, 22, 8, 8), identical to stacking `encode_board`."""
    n = len(boards)
    if n == 0:
        return np.zeros((0, NUM_BOARD_CHANNELS, 8, 8), dtype=np.float32)

    masks: list[int] = []
    floats: list[tuple[float, float]] = []
    black: list[int] = []
    full = _BB_ALL
    for i, board in enumerate(boards):
        us = board.turn
        co_us = board.occupied_co[us]
        co_them = board.occupied_co[not us]
        p, nn, b, r, q, k = board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings
        ck_us = board.has_kingside_castling_rights(us)
        cq_us = board.has_queenside_castling_rights(us)
        ck_them = board.has_kingside_castling_rights(not us)
        cq_them = board.has_queenside_castling_rights(not us)
        ep = board.ep_square
        u0, u1, u2 = _attack_count_masks(board, us)
        t0, t1, t2 = _attack_count_masks(board, not us)
        masks += (
            p & co_us, nn & co_us, b & co_us, r & co_us, q & co_us, k & co_us,
            p & co_them, nn & co_them, b & co_them, r & co_them, q & co_them, k & co_them,
            full if _is_repetition2(board) else 0,
            full if ck_us else 0, full if cq_us else 0, full if ck_them else 0, full if cq_them else 0,
            0 if ep is None else _BB_SQUARES[ep],
            # saturating encoding: value = 0.25*(c0|c2) + 0.5*(c1|c2) + 0.25*c2 == min(count, 4) / 4
            u0 | u2, u1 | u2, u2, t0 | t2, t1 | t2, t2,
        )
        floats.append((min(1.0, board.halfmove_clock / 100.0), compute_game_phase(board)))
        if not us:
            black.append(i)

    arr = np.array(masks, dtype=np.uint64).reshape(n, _MASKS_PER_BOARD)
    if black:
        arr[black] = arr[black].byteswap()  # byte order == rank order: byteswap mirrors the ranks
    bits = np.unpackbits(arr.view(np.uint8), bitorder="little").reshape(n, _MASKS_PER_BOARD, 64)
    planes = np.empty((n, NUM_BOARD_CHANNELS, 64), dtype=np.float32)
    planes[:, :18] = bits[:, :18]
    planes[:, 18:20] = np.asarray(floats, dtype=np.float64).astype(np.float32)[:, :, None]
    att = bits[:, 18:24].reshape(n, 2, 3, 64).astype(np.float32)
    planes[:, 20:22] = (att * _ATTACK_WEIGHTS).sum(axis=2)
    return planes.reshape(n, NUM_BOARD_CHANNELS, 8, 8)


def encode_board(board: chess.Board) -> np.ndarray:
    """Encode board state as float32 tensor of shape (22, 8, 8) oriented to side-to-move."""
    return encode_boards((board,))[0]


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


def move_counts(board: chess.Board, legal_moves: Sequence[chess.Move] | None = None) -> tuple[int, int, int]:
    """(num_legal, num_captures, num_checks) for the side to move; pass `legal_moves` to reuse them.

    Checks are counted without push/pop: a normal move gives check iff the moved piece attacks the
    enemy king from its destination ("check squares", computed once per position) or it vacates a
    line between one of our sliders and the enemy king (discovered check). Promotions, castling and
    en passant use python-chess `gives_check` (exact, rare)."""
    legal = list(board.legal_moves) if legal_moves is None else legal_moves
    us = board.turn
    them = not us
    them_occ = board.occupied_co[them]
    us_occ = board.occupied_co[us]
    occ = board.occupied
    ep = board.ep_square
    pawns = board.pawns
    king_sq = board.king(them)
    if king_sq is None:  # malformed position: exact slow path
        captures = sum(1 for m in legal if board.is_capture(m))
        return len(legal), captures, sum(1 for m in legal if board.gives_check(m))

    diag_att = _BB_DIAG_ATTACKS[king_sq][_BB_DIAG_MASKS[king_sq] & occ]
    ortho_att = _BB_RANK_ATTACKS[king_sq][_BB_RANK_MASKS[king_sq] & occ] | _BB_FILE_ATTACKS[king_sq][_BB_FILE_MASKS[king_sq] & occ]
    check_sq = {
        chess.PAWN: _BB_PAWN_ATTACKS[them][king_sq],
        chess.KNIGHT: _BB_KNIGHT_ATTACKS[king_sq],
        chess.BISHOP: diag_att,
        chess.ROOK: ortho_att,
        chess.QUEEN: diag_att | ortho_att,
        chess.KING: 0,
    }
    # discovered-check blockers: our piece alone between the enemy king and one of our sliders
    snipers = ((_BB_RANK_ATTACKS[king_sq][0] | _BB_FILE_ATTACKS[king_sq][0]) & (board.rooks | board.queens) & us_occ) | (
        _BB_DIAG_ATTACKS[king_sq][0] & (board.bishops | board.queens) & us_occ)
    disc_lines: dict[int, list[int]] = {}
    for sniper in _scan(snipers):
        between = _between(king_sq, sniper) & occ
        if between and between & (between - 1) == 0 and between & us_occ:
            disc_lines.setdefault(between.bit_length() - 1, []).append(_BB_RAYS[king_sq][sniper])

    captures = 0
    checks = 0
    piece_type_at = board.piece_type_at
    for m in legal:
        f, t = m.from_square, m.to_square
        to_bb = _BB_SQUARES[t]
        from_bb = _BB_SQUARES[f]
        is_ep = t == ep and pawns & from_bb and (f & 7) != (t & 7)
        if to_bb & them_occ or is_ep:
            captures += 1
        pt = piece_type_at(f)
        if m.promotion is not None or is_ep or (pt == chess.KING and board.is_castling(m)):
            if board.gives_check(m):
                checks += 1
            continue
        if check_sq[pt] & to_bb:
            checks += 1
            continue
        lines = disc_lines.get(f)
        if lines is not None and any(not (line & to_bb) for line in lines):
            checks += 1
    return len(legal), captures, checks


def build_context_from_board(
    board: chess.Board,
    target_elo: float = 1400.0,
    opponent_elo: float | None = None,
    personality: str | int = "balanced_tournament",
    time_control_base_sec: float = 300.0,
    time_control_inc_sec: float = 3.0,
    remaining_clock_sec: float | None = None,
    legal_moves: Sequence[chess.Move] | None = None,
) -> PositionContext:
    """Compute structural + timing context features directly from a chess.Board.

    `legal_moves` (optional) lets callers that already generated the legal moves skip regeneration.
    """
    if isinstance(personality, str):
        p_id = PERSONALITY_TO_ID.get(personality, 7)
    else:
        p_id = int(personality) % NUM_PERSONALITIES

    n_legal, captures, checks = move_counts(board, legal_moves)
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
        num_legal_moves=n_legal,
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

    vec[15:24] = dynamic_context_fields(
        ctx.ply, ctx.num_legal_moves, ctx.num_captures, ctx.num_checks, ctx.is_in_check, ctx.phase
    )
    return vec


def dynamic_context_fields(ply: int, n_legal: int, captures: int, checks: int, in_check: bool, phase: float) -> list[float]:
    """Context entries 15..23 (the board-dependent part); entries 0..14 depend only on conditioning."""
    return [
        min(1.5, ply / 80.0),                                    # 15 game progress
        min(1.5, n_legal / 45.0),                                # 16 mobility
        min(1.5, captures / 12.0),                               # 17 capture options
        min(1.5, checks / 6.0),                                  # 18 checking options
        1.0 if in_check else 0.0,                                # 19 in check
        phase,                                                   # 20 material phase
        1.0 if ply < 16 else 0.0,                                # 21 opening region indicator
        1.0 if (16 <= ply < 56 and phase > 0.35) else 0.0,       # 22 middlegame
        1.0 if phase <= 0.35 else 0.0,                           # 23 endgame
    ]
