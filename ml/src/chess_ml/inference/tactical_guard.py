"""Tactical safety check: a model of the human "blunder check" before a move is played.

The human-imitation policy learns *which* moves people like, but a small network trained on a few hundred
thousand positions does not reliably notice loose pieces or one-move mates. Real players at a given level
catch most of those by looking at captures and checks before moving. This module does that look-ahead with
a small material-only capture search (no engine, no evaluation beyond material and mate):

* every legal move is scored by the material balance after the best capture sequence that follows it
  (quiescence search), from the mover's point of view;
* allowing mate in one scores as a loss of ``MATE``; giving mate scores as ``+MATE``;
* a move is *unsafe* when it scores ``margin`` pawns or more below the best move.

The selector applies the check with a tier-dependent probability (a beginner often skips it, a master
almost never does) and then lets the network choose among the safe moves. The network still decides the
move; the check only removes moves that lose material outright, as an attentive player would.
"""

from __future__ import annotations

import chess

MATE = 1000.0
PIECE_VALUE = {chess.PAWN: 1.0, chess.KNIGHT: 3.0, chess.BISHOP: 3.0, chess.ROOK: 5.0, chess.QUEEN: 9.0,
               chess.KING: 0.0}
DEFAULT_MARGIN = 1.5
QSEARCH_DEPTH = 6


def material(board: chess.Board) -> float:
    """Material balance from the side to move's point of view, in pawns."""
    total = 0.0
    for piece_type, value in PIECE_VALUE.items():
        if value:
            total += value * (len(board.pieces(piece_type, board.turn)) - len(board.pieces(piece_type, not board.turn)))
    return total


def _capture_order(board: chess.Board, move: chess.Move) -> float:
    victim = board.piece_type_at(move.to_square)
    if victim is None and board.is_en_passant(move):
        victim = chess.PAWN
    attacker = board.piece_type_at(move.from_square)
    gain = PIECE_VALUE.get(victim, 0.0) if victim else 0.0
    if move.promotion:
        gain += PIECE_VALUE[move.promotion] - 1.0
    return gain * 10.0 - (PIECE_VALUE.get(attacker, 0.0) if attacker else 0.0)


def qsearch(board: chess.Board, alpha: float, beta: float, depth: int) -> float:
    """Negamax over captures and promotions (all evasions when in check), material evaluation."""
    if board.is_checkmate():
        return -MATE
    in_check = board.is_check()
    if not in_check:
        stand = material(board)
        if stand >= beta or depth <= 0:
            return stand
        alpha = max(alpha, stand)
        moves = [m for m in board.legal_moves if board.is_capture(m) or m.promotion]
        moves.sort(key=lambda m: _capture_order(board, m), reverse=True)
    else:
        if depth <= 0:
            return material(board)
        moves = list(board.legal_moves)
    for m in moves:
        board.push(m)
        score = -qsearch(board, -beta, -alpha, depth - 1)
        board.pop()
        if score >= beta:
            return score
        alpha = max(alpha, score)
    return alpha


def _allows_mate_in_one(board: chess.Board) -> bool:
    """``board`` has the opponent to move: can they mate immediately?"""
    for reply in board.legal_moves:
        board.push(reply)
        mate = board.is_checkmate()
        board.pop()
        if mate:
            return True
    return False


def move_safety_scores(board: chess.Board, moves: list[chess.Move], depth: int = QSEARCH_DEPTH) -> list[float]:
    """Material outcome (mover's POV, pawns) of each move after the forced capture sequence that follows."""
    b = board.copy(stack=False)
    scores: list[float] = []
    for m in moves:
        b.push(m)
        if b.is_checkmate():
            s = MATE
        elif b.is_stalemate() or b.is_insufficient_material():
            s = 0.0  # a draw is worth "equal material" on this scale
        elif _allows_mate_in_one(b):
            s = -MATE
        else:
            s = -qsearch(b, -MATE - 1.0, MATE + 1.0, depth)
        b.pop()
        scores.append(s)
    return scores


def unsafe_mask(scores: list[float], margin: float = DEFAULT_MARGIN) -> list[bool]:
    best = max(scores)
    return [s < best - margin for s in scores]
