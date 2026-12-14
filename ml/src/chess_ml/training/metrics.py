"""Track A evaluation metrics.

Legal-move masks are reconstructed from the 22 input planes (pieces, castling rights, en-passant square;
the planes are side-to-move oriented, so the reconstructed board always has White to move and its move
indices equal the original ones), which gives *legal-masked* top-k / NLL in addition to the raw
4672-way numbers.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import chess
import numpy as np
import torch
import torch.nn.functional as F

from chess_ml.core.move_encoding import POLICY_SIZE, move_to_index
from chess_ml.core.profiles import SKILL_TIERS, elo_to_tier_idx

_PIECES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
TIER_NAMES = tuple(t["id"] for t in SKILL_TIERS)


def board_from_planes(planes: np.ndarray) -> chess.Board:
    """Rebuild the side-to-move-oriented position (White to move) encoded in a (22, 8, 8) tensor."""
    board = chess.Board(None)
    for color, base in ((chess.WHITE, 0), (chess.BLACK, 6)):
        for i, pt in enumerate(_PIECES):
            ranks, files = np.nonzero(planes[base + i] > 0.5)
            for r, f in zip(ranks.tolist(), files.tolist()):
                board.set_piece_at(chess.square(f, r), chess.Piece(pt, color))
    board.turn = chess.WHITE
    rights = 0
    if planes[13, 0, 0] > 0.5:
        rights |= chess.BB_H1
    if planes[14, 0, 0] > 0.5:
        rights |= chess.BB_A1
    if planes[15, 0, 0] > 0.5:
        rights |= chess.BB_H8
    if planes[16, 0, 0] > 0.5:
        rights |= chess.BB_A8
    board.castling_rights = rights
    ep = np.argwhere(planes[17] > 0.5)
    board.ep_square = chess.square(int(ep[0][1]), int(ep[0][0])) if len(ep) else None
    return board


def legal_indices_from_planes(planes: np.ndarray) -> np.ndarray:
    board = board_from_planes(planes)
    return np.fromiter((move_to_index(m, chess.WHITE) for m in board.legal_moves), dtype=np.int64)


def legal_mask_batch(boards: np.ndarray, policy_targets: np.ndarray | None = None) -> torch.Tensor:
    """Boolean (B, 4672) legal mask. The target move is always included (guards against odd encodings)."""
    mask = torch.zeros((len(boards), POLICY_SIZE), dtype=torch.bool)
    for i in range(len(boards)):
        idx = legal_indices_from_planes(boards[i])
        if len(idx):
            mask[i, torch.from_numpy(idx)] = True
        if policy_targets is not None:
            mask[i, int(policy_targets[i])] = True
    return mask


def tier_name(elo: float) -> str:
    return TIER_NAMES[elo_to_tier_idx(float(elo))]


def recondition_contexts(ctx: np.ndarray, elo: float) -> np.ndarray:
    """Replace the target-Elo features (cols 0, 2, 3..10) of context vectors with a fixed Elo."""
    out = ctx.copy()
    opp = ctx[:, 1].astype(np.float64) * 2000.0 + 400.0
    out[:, 0] = np.clip((elo - 400.0) / 2000.0, 0.0, 1.2)
    out[:, 2] = np.clip((elo - opp) / 800.0, -1.0, 1.0)
    centers = (600.0, 850.0, 1100.0, 1350.0, 1600.0, 1850.0, 2100.0, 2350.0)
    for i, c in enumerate(centers):
        out[:, 3 + i] = math.exp(-((elo - c) ** 2) / (2.0 * 220.0**2))
    return out


@dataclass
class MetricAccumulator:
    """Streaming accumulation of every Track A metric."""

    n: int = 0
    sums: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    buckets: dict[str, dict[str, float]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(float)))

    @torch.no_grad()
    def update(self, out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], legal_mask: torch.Tensor | None = None,
               loss_parts: dict[str, float] | None = None) -> None:
        logits = out["policy_logits"].float().cpu()
        y = batch["policy_targets"].cpu()
        b = len(y)
        self.n += b
        s = self.sums
        logp = F.log_softmax(logits, dim=-1)
        s["policy_nll"] += float(-logp.gather(1, y[:, None]).sum())
        top5 = logits.topk(5, dim=-1).indices
        hit = top5 == y[:, None]
        s["top1"] += float(hit[:, :1].any(1).sum())
        s["top3"] += float(hit[:, :3].any(1).sum())
        s["top5"] += float(hit.any(1).sum())
        masked_top1 = None
        if legal_mask is not None:
            ml = logits.masked_fill(~legal_mask, -1e9)
            mlogp = F.log_softmax(ml, dim=-1)
            s["masked_policy_nll"] += float(-mlogp.gather(1, y[:, None]).sum())
            mtop5 = ml.topk(5, dim=-1).indices
            mhit = mtop5 == y[:, None]
            masked_top1 = mhit[:, :1].any(1)
            s["masked_top1"] += float(masked_top1.sum())
            s["masked_top3"] += float(mhit[:, :3].any(1).sum())
            s["masked_top5"] += float(mhit.any(1).sum())
            s["masked_count"] += b
            p = mlogp.exp()
            s["policy_entropy"] += float(-(p * mlogp.clamp_min(-30)).sum())
        v = out["value_logits"].float().cpu()
        vt = batch["value_targets"].cpu()
        s["value_ce"] += float(F.cross_entropy(v, vt, reduction="sum"))
        s["wdl_acc"] += float((v.argmax(-1) == vt).sum())
        elo_pred = out["elo_pred"].float().cpu() * 2000.0 + 400.0
        s["elo_mae"] += float((elo_pred - batch["elo_targets"].cpu()).abs().sum())
        t_pred = torch.expm1(out["time_mu"].float().cpu().clamp(0, 8))
        t_true = torch.expm1(batch["time_targets"].cpu())
        s["time_mae_sec"] += float((t_pred - t_true).abs().sum())
        if "style_logits" in out:
            s["style_acc"] += float((out["style_logits"].float().cpu().argmax(-1) == batch["style_targets"].cpu()).sum())
        if loss_parts:
            for k, val in loss_parts.items():
                s[f"loss_{k}"] += float(val) * b
        top1 = hit[:, 0]
        for i, e in enumerate(batch["elo_targets"].cpu().tolist()):
            bk = self.buckets[tier_name(e)]
            bk["n"] += 1
            bk["top1"] += float(top1[i])
            if masked_top1 is not None:
                bk["masked_top1"] += float(masked_top1[i])

    def result(self) -> dict[str, float]:
        n = max(1, self.n)
        s = self.sums
        res = {"samples": float(self.n)}
        for k in ("policy_nll", "top1", "top3", "top5", "value_ce", "wdl_acc", "elo_mae", "time_mae_sec", "style_acc"):
            res[k] = s[k] / n
        mc = s.get("masked_count", 0.0)
        if mc:
            for k in ("masked_policy_nll", "masked_top1", "masked_top3", "masked_top5", "policy_entropy"):
                res[k] = s[k] / mc
        for k, v in s.items():
            if k.startswith("loss_"):
                res[k] = v / n
        for name, bk in self.buckets.items():
            res[f"top1_{name}"] = bk["top1"] / max(1.0, bk["n"])
            if mc:
                res[f"masked_top1_{name}"] = bk["masked_top1"] / max(1.0, bk["n"])
            res[f"n_{name}"] = bk["n"]
        return {k: round(float(v), 6) for k, v in res.items()}
