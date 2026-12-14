"""Per-agent behavioural ("style") statistics and policy-similarity measures.

Style statistics are computed from the agent's own moves in finished games:
  capture_rate      fraction of the agent's moves that capture
  check_rate        fraction of moves that give check
  avg_game_length   mean plies per game
  draw_rate         fraction of games drawn
  trade_rate        fraction of the agent's captures that recapture on the square of the
                    opponent's previous capture (piece trades)
  pawn_advance_rate fraction of moves that are pawn pushes (non-captures)
  king_safety       mean number of opponent attackers on the agent's king zone (king square plus
                    neighbours) after its moves; lower = safer
`js_divergence` / `policy_similarity` compare two move distributions over a position set.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import chess
import numpy as np


@dataclass
class StyleStats:
    games: int = 0
    moves: int = 0
    capture_rate: float = 0.0
    check_rate: float = 0.0
    avg_game_length: float = 0.0
    draw_rate: float = 0.0
    trade_rate: float = 0.0
    pawn_advance_rate: float = 0.0
    king_safety: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


def style_stats(games: Sequence[tuple[Sequence[str], chess.Color | None, str]]) -> StyleStats:
    """games: (uci_moves, agent_colour or None for both sides, result string)."""
    n_moves = caps = checks = trades = pawn_pushes = 0
    king_att = 0.0
    lengths: list[int] = []
    draws = 0
    for moves, color, result in games:
        lengths.append(len(moves))
        draws += result == "1/2-1/2"
        b = chess.Board()
        last_capture_sq: int | None = None
        for u in moves:
            m = chess.Move.from_uci(u)
            mover = b.turn
            mine = color is None or mover == color
            is_cap = b.is_capture(m)
            if mine:
                n_moves += 1
                caps += is_cap
                checks += b.gives_check(m)
                if is_cap and last_capture_sq is not None and m.to_square == last_capture_sq:
                    trades += 1
                pt = b.piece_type_at(m.from_square)
                pawn_pushes += pt == chess.PAWN and not is_cap
            b.push(m)
            if mine:
                k = b.king(mover)
                if k is not None:
                    zone = chess.BB_KING_ATTACKS[k] | chess.BB_SQUARES[k]
                    king_att += sum(len(b.attackers(not mover, sq)) for sq in chess.scan_forward(zone))
            last_capture_sq = m.to_square if is_cap else None
    nm = max(1, n_moves)
    return StyleStats(
        games=len(lengths), moves=n_moves, capture_rate=caps / nm, check_rate=checks / nm,
        avg_game_length=float(np.mean(lengths)) if lengths else 0.0,
        draw_rate=draws / max(1, len(lengths)), trade_rate=trades / max(1, caps),
        pawn_advance_rate=pawn_pushes / nm, king_safety=king_att / nm,
    )


def js_divergence(p: np.ndarray, q: np.ndarray, axis: int = -1) -> np.ndarray:
    """Jensen-Shannon divergence (base 2, in [0, 1]) between distributions along `axis`."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(a > 0, a * (np.log2(np.where(a > 0, a, 1.0)) - np.log2(np.where(b > 0, b, 1.0))), 0.0)
        return t.sum(axis=axis)

    return np.clip(0.5 * kl(p, m) + 0.5 * kl(q, m), 0.0, 1.0)


def masked_softmax_np(logits: np.ndarray, legal_idx: np.ndarray) -> np.ndarray:
    """(N,4672) logits + (N,L) legal indices (-1 padded) -> (N,L) distributions over legal moves."""
    mask = legal_idx >= 0
    g = np.take_along_axis(logits, np.where(mask, legal_idx, 0), axis=1).astype(np.float64)
    g = np.where(mask, g, -np.inf)
    g -= g.max(axis=1, keepdims=True)
    e = np.where(mask, np.exp(g), 0.0)
    return e / e.sum(axis=1, keepdims=True)


def policy_similarity(p: np.ndarray, q: np.ndarray) -> float:
    """1 - mean JS divergence between two (N,L) policy arrays (1 = identical behaviour)."""
    return float(1.0 - js_divergence(p, q, axis=1).mean())
