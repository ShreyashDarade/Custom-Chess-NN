"""Track B gradient step for one population member.

    L = L_selfplay_policy + w_v * L_value(outcomes)
        + w_h  * L_human(train.npz policy + value)
        + w_kl * KL(pi_member || pi_frozen_human_reference)   (on the self-play positions)

* Self-play policy loss, pure-policy play: outcome-weighted policy gradient with a value
  baseline, -(z - v(s)) * log pi(a|s), with the softmax taken over the LEGAL moves only.
* Self-play policy loss, search play: cross-entropy to the MCTS visit distribution (AlphaZero).
* Value loss: WDL cross-entropy against the game result from the mover's point of view.
* Human loss: cross-entropy to the human move and the human game result (train split only).
* KL anchor: keeps the member's move distribution close to the frozen human reference policy,
  which is what preserves human-likeness while the policy is optimised for results.

AdamW with the member's learning rate / weight decay, gradient-norm clipping, one pass over the
member's fresh self-play samples (a new optimizer each generation; optimizer state is not part of
the genome).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from chess_ml.nn.architectures import BaseChessNet
from chess_ml.selfplay.game_batch import SampleSet
from chess_ml.selfplay.human_data import HumanTrainSet


@dataclass
class TrainHyperparams:
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    human_loss_weight: float = 0.5
    kl_anchor_weight: float = 0.2
    value_loss_weight: float = 1.0
    batch_size: int = 256
    grad_clip: float = 1.0
    epochs: float = 1.0
    max_steps: int = 0            # 0 = derived from samples / batch size
    min_steps: int = 4
    advantage_clip: float = 2.0


def masked_log_softmax(policy_logits: torch.Tensor, legal_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """log-softmax over each row's legal moves. Returns (logp[B,L] with -inf at padding, mask[B,L])."""
    mask = legal_idx >= 0
    gathered = policy_logits.gather(1, legal_idx.clamp(min=0))
    gathered = gathered.masked_fill(~mask, float("-inf"))
    return torch.log_softmax(gathered, dim=1), mask


def kl_divergence(logp: torch.Tensor, logq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-row KL(p || q) over masked entries (both given as log-probs with -inf padding)."""
    p = logp.exp()
    diff = torch.where(mask, logp - logq, torch.zeros_like(logp))
    return (p * diff).sum(dim=1)


def _outcome_class(z: torch.Tensor) -> torch.Tensor:
    # value head classes: 0 = win, 1 = draw, 2 = loss for the side to move
    return torch.where(z > 0.5, 0, torch.where(z < -0.5, 2, 1)).long()


def train_member(
    model: BaseChessNet,
    reference: BaseChessNet | None,
    data: SampleSet | None,
    human: HumanTrainSet | None,
    hp: TrainHyperparams,
    rng: np.random.Generator,
    device: torch.device | str = "cpu",
    control=None,
) -> dict[str, float]:
    """Run the member's gradient steps in place. Returns averaged loss components."""
    device = torch.device(device)
    model.to(device).train()
    if reference is not None:
        reference.to(device).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=hp.learning_rate, weight_decay=hp.weight_decay)
    n = len(data) if data is not None else 0
    bs = max(8, int(hp.batch_size))
    steps = int(math.ceil(hp.epochs * n / bs)) if n else 0
    steps = max(steps, hp.min_steps)
    if hp.max_steps:
        steps = min(steps, hp.max_steps)
    order = rng.permutation(n) if n else np.zeros(0, dtype=np.int64)
    sums: dict[str, float] = {}
    t0 = time.perf_counter()

    def to_t(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a)).to(device)

    for step in range(steps):
        if control is not None and step % 4 == 0:
            control()
        terms: dict[str, torch.Tensor] = {}
        total = torch.zeros((), device=device)
        if n:
            sl = order[(step * bs) % n: (step * bs) % n + bs]
            if len(sl) < bs // 2:  # wrap around for a full-ish batch
                sl = np.concatenate([sl, order[: bs - len(sl)]])
            planes, ctx, styles = to_t(data.planes[sl]), to_t(data.ctx[sl]), to_t(data.styles[sl])
            legal = to_t(data.legal_idx[sl])
            z = to_t(data.outcome[sl])
            out = model.forward_dict(planes, ctx, styles)
            logp, mask = masked_log_softmax(out["policy_logits"], legal)
            if data.targets is not None:
                tgt = to_t(data.targets[sl])
                pol = -(tgt * torch.where(mask, logp, torch.zeros_like(logp))).sum(1).mean()
            else:
                chosen = to_t(data.chosen_pos[sl])
                lp_a = logp.gather(1, chosen[:, None]).squeeze(1)
                with torch.no_grad():
                    wdl = torch.softmax(out["value_logits"], dim=1)
                    baseline = wdl[:, 0] - wdl[:, 2]
                    adv = (z - baseline).clamp(-hp.advantage_clip, hp.advantage_clip)
                pol = -(adv * lp_a).mean()
            val = F.cross_entropy(out["value_logits"], _outcome_class(z))
            terms["selfplay_policy"] = pol
            terms["selfplay_value"] = val
            total = total + pol + hp.value_loss_weight * val
            if reference is not None and hp.kl_anchor_weight > 0:
                with torch.no_grad():
                    ref_out = reference.forward_dict(planes, ctx, styles)
                    ref_logp, _ = masked_log_softmax(ref_out["policy_logits"], legal)
                kl = kl_divergence(logp, ref_logp, mask).mean()
                terms["kl_anchor"] = kl
                total = total + hp.kl_anchor_weight * kl
        if human is not None and len(human) and hp.human_loss_weight > 0:
            hb, hc, hs, hpol, hval = human.sample(rng, max(8, bs // 2))
            hout = model.forward_dict(to_t(hb), to_t(hc), to_t(hs))
            h_pol = F.cross_entropy(hout["policy_logits"], to_t(hpol))
            h_val = F.cross_entropy(hout["value_logits"], to_t(hval))
            h_loss = h_pol + hp.value_loss_weight * 0.5 * h_val
            with torch.no_grad():
                terms["human_top1"] = (hout["policy_logits"].argmax(1) == to_t(hpol)).float().mean()
            terms["human_policy"] = h_pol
            terms["human_value"] = h_val
            total = total + hp.human_loss_weight * h_loss
        if not total.requires_grad:
            break
        opt.zero_grad(set_to_none=True)
        total.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), hp.grad_clip)
        opt.step()
        terms["total"] = total.detach()
        terms["grad_norm"] = gnorm.detach() if torch.is_tensor(gnorm) else torch.tensor(float(gnorm))
        for k, v in terms.items():
            sums[k] = sums.get(k, 0.0) + float(v.detach().cpu())
    model.eval()
    done = max(1, steps)
    metrics = {k: v / done for k, v in sums.items()}
    metrics["steps"] = float(steps)
    metrics["samples"] = float(n)
    metrics["seconds"] = time.perf_counter() - t0
    return metrics
