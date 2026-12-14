"""Batched, legal-move-masked network evaluation shared by serving, search, self-play and tournaments.

`NetworkEvaluator.evaluate(boards, conds)` is the single primitive every consumer uses to turn
python-chess positions into a probability distribution over *legal* moves plus a WDL value.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import chess
import numpy as np
import torch

from chess_ml.core.board_encoding import build_context_from_board, encode_board, encode_context_vector
from chess_ml.core.move_encoding import move_to_index
from chess_ml.core.profiles import personality_id
from chess_ml.nn.architectures import BaseChessNet


@dataclass(frozen=True)
class Conditioning:
    """Who the network should play like. Hashable so it can be part of cache keys."""

    elo: float = 1500.0
    opponent_elo: float | None = None
    personality: str = "balanced_tournament"
    clock_base_sec: float = 300.0
    clock_increment_sec: float = 3.0
    remaining_sec: float | None = None


@dataclass
class PositionEval:
    moves: list[chess.Move]       # legal moves, aligned with `priors` / `logits`
    priors: np.ndarray            # float32 softmax over legal moves (sums to 1); empty if no legal moves
    logits: np.ndarray            # float32 raw logits over legal moves
    wdl: np.ndarray               # float32 (3,) win/draw/loss for side to move
    think_time_sec: float         # predicted human decision time (median of log-normal)
    elo_pred: float               # auxiliary skill-estimation head (Elo units)

    @property
    def value(self) -> float:
        """Scalar value in [-1, 1] from the side to move (W - L)."""
        return float(self.wdl[0] - self.wdl[2])

    @property
    def expected_score(self) -> float:
        return float(self.wdl[0] + 0.5 * self.wdl[1])

    def prior_of(self, move: chess.Move) -> float:
        for m, p in zip(self.moves, self.priors):
            if m == move:
                return float(p)
        return 0.0


def encode_batch(boards: Sequence[chess.Board], conds: Sequence[Conditioning]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode positions into (boards[N,22,8,8], contexts[N,24], style_ids[N]) numpy arrays."""
    n = len(boards)
    planes = np.empty((n, 22, 8, 8), dtype=np.float32)
    ctx = np.empty((n, 24), dtype=np.float32)
    styles = np.empty((n,), dtype=np.int64)
    for i, (b, c) in enumerate(zip(boards, conds)):
        planes[i] = encode_board(b)
        pc = build_context_from_board(
            b,
            target_elo=c.elo,
            opponent_elo=c.opponent_elo,
            personality=c.personality,
            time_control_base_sec=c.clock_base_sec,
            time_control_inc_sec=c.clock_increment_sec,
            remaining_clock_sec=c.remaining_sec,
        )
        ctx[i] = encode_context_vector(pc)
        styles[i] = personality_id(c.personality)
    return planes, ctx, styles


class NetworkEvaluator:
    """Runs a BaseChessNet on batches of boards. Thread-compatible (no internal mutable state)."""

    def __init__(self, model: BaseChessNet, device: torch.device | str = "cpu", max_batch: int = 256):
        self.model = model
        self.device = torch.device(device)
        self.max_batch = max_batch
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def forward_raw(self, planes: np.ndarray, ctx: np.ndarray, styles: np.ndarray) -> dict[str, np.ndarray]:
        outs: dict[str, list[np.ndarray]] = {}
        for s in range(0, len(planes), self.max_batch):
            e = s + self.max_batch
            res = self.model.forward_dict(
                torch.from_numpy(planes[s:e]).to(self.device),
                torch.from_numpy(ctx[s:e]).to(self.device),
                torch.from_numpy(styles[s:e]).to(self.device),
            )
            for k in ("policy_logits", "value_logits", "elo_pred", "time_mu", "time_log_sigma"):
                outs.setdefault(k, []).append(res[k].float().cpu().numpy())
        return {k: np.concatenate(v, axis=0) for k, v in outs.items()}

    def evaluate(self, boards: Sequence[chess.Board], conds: Sequence[Conditioning] | Conditioning) -> list[PositionEval]:
        if not boards:
            return []
        if isinstance(conds, Conditioning):
            conds = [conds] * len(boards)
        planes, ctx, styles = encode_batch(boards, conds)
        raw = self.forward_raw(planes, ctx, styles)
        results: list[PositionEval] = []
        for i, b in enumerate(boards):
            moves = list(b.legal_moves)
            wdl_logits = raw["value_logits"][i]
            wdl = np.exp(wdl_logits - wdl_logits.max())
            wdl = (wdl / wdl.sum()).astype(np.float32)
            if moves:
                idx = np.fromiter((move_to_index(m, b.turn) for m in moves), dtype=np.int64, count=len(moves))
                logits = raw["policy_logits"][i][idx].astype(np.float32)
                p = np.exp(logits - logits.max())
                priors = (p / p.sum()).astype(np.float32)
            else:
                logits = np.zeros(0, dtype=np.float32)
                priors = np.zeros(0, dtype=np.float32)
            # time targets are log1p(seconds) (see data pipeline) -> invert with expm1
            think = float(math.expm1(float(np.clip(raw["time_mu"][i], 0.0, 6.0))))
            elo = float(raw["elo_pred"][i]) * 2000.0 + 400.0  # inverse of (elo-400)/2000 normalisation
            results.append(PositionEval(moves, priors, logits, wdl, think, elo))
        return results

    def evaluate_one(self, board: chess.Board, cond: Conditioning) -> PositionEval:
        return self.evaluate([board], [cond])[0]
