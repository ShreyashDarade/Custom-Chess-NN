"""Track A supervised trainer: imitate human moves (plus value, Elo, style and decision-time heads).

* AdamW with linear warm-up then cosine decay to ``min_lr_ratio * lr`` (per optimiser step).
* Multi-task loss (configurable weights):
    policy CE with label smoothing  +  value (WDL) CE  +  Elo smooth-L1 on (elo-400)/2000
    +  style CE  +  decision-time Gaussian NLL on log1p(seconds) (i.e. a log-normal on think time).
* MPS / CUDA / CPU via ``core.device.resolve_device``.
* Resumable: ``trainer_state.pt`` holds model + optimiser + scheduler + epoch/step + history + best score;
  it is written atomically every ``checkpoint_every_steps`` and at the end of every epoch.
* Early stopping on validation (legal-masked) policy NLL.
* Final evaluation on the held-out TEST split, including per-skill-tier top-1 and a conditioning
  ablation (same positions, Elo features fixed at 1500) that verifies the network uses its skill input.
* Registers the best checkpoint in the model registry (source ``human_supervised``).
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chess_ml.config import Settings, get_settings
from chess_ml.core.device import configure_torch_threads, resolve_device
from chess_ml.data.datasets import ShardedDataset, find_shards, to_tensors
from chess_ml.nn.architectures import BaseChessNet, count_parameters
from chess_ml.nn.checkpoint import ModelSpec, load_checkpoint, save_checkpoint
from chess_ml.training.metrics import MetricAccumulator, legal_mask_batch, recondition_contexts

log = logging.getLogger(__name__)

ProgressFn = Callable[[dict[str, Any]], None]


@dataclass
class TrainConfig:
    architecture: str = "transformer"
    compact: bool = True
    data_dir: str = ""                  # "" = settings.processed_dir (auto-picks processed/v2 if present)
    epochs: int = 3
    batch_size: int = 512
    learning_rate: float = 1e-3
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    warmup_steps: int = 200
    label_smoothing: float = 0.05
    w_policy: float = 1.0
    w_value: float = 0.5
    w_elo: float = 0.2
    w_style: float = 0.05
    w_time: float = 0.1
    grad_clip: float = 1.0
    max_positions: int = 0              # 0 = full train split
    val_max_positions: int = 8000
    test_max_positions: int = 0         # 0 = full test split
    eval_batch_size: int = 1024
    device: str = "auto"
    num_threads: int = 0
    init_model_id: str = ""             # "" = from scratch
    init_checkpoint: str = ""
    disable_dropout: bool = True        # CPU: attention-dropout RNG dominated step time (~1/3)
    patience: int = 2                   # evaluations without val-NLL improvement before stopping
    eval_every_steps: int = 0           # 0 = once per epoch
    checkpoint_every_steps: int = 200
    log_every_steps: int = 25
    max_train_seconds: float = 0.0      # 0 = no wall-clock budget
    seed: int = 0
    run_name: str = ""
    output_dir: str = ""                # "" = artifacts/training/<run_name>
    register: bool = True
    model_id: str = ""
    display_name: str = ""
    make_default: str = "never"         # never | always | if_better (vs compare_model_id on the same test set)
    compare_model_id: str = ""
    conditioning_ablation: bool = True


@dataclass
class TrainResult:
    run_dir: str
    best_checkpoint: str
    epochs_completed: int
    history: list[dict[str, Any]]
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    baseline_test_metrics: dict[str, float] = field(default_factory=dict)
    model_id: str = ""
    made_default: bool = False
    train_seconds: float = 0.0
    stopped_early: bool = False


def resolve_data_dir(cfg_dir: str, settings: Settings) -> Path:
    if cfg_dir:
        return Path(cfg_dir)
    v2 = settings.processed_dir / "v2"
    try:
        find_shards(v2, "train")
        return v2
    except FileNotFoundError:
        return settings.processed_dir


def multitask_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], cfg: TrainConfig
                   ) -> tuple[torch.Tensor, dict[str, float]]:
    policy = F.cross_entropy(out["policy_logits"], batch["policy_targets"], label_smoothing=cfg.label_smoothing)
    value = F.cross_entropy(out["value_logits"], batch["value_targets"])
    elo_t = (batch["elo_targets"] - 400.0) / 2000.0
    elo = F.smooth_l1_loss(out["elo_pred"], elo_t, beta=0.1)
    style = F.cross_entropy(out["style_logits"], batch["style_targets"])
    mu, log_sigma = out["time_mu"], out["time_log_sigma"]
    z = (batch["time_targets"] - mu) * torch.exp(-log_sigma)
    time_nll = (log_sigma + 0.5 * z * z).mean()
    total = (cfg.w_policy * policy + cfg.w_value * value + cfg.w_elo * elo + cfg.w_style * style + cfg.w_time * time_nll)
    parts = {"policy": float(policy.detach()), "value": float(value.detach()), "elo": float(elo.detach()),
             "style": float(style.detach()), "time": float(time_nll.detach()), "total": float(total.detach())}
    return total, parts


def lr_lambda_factory(total_steps: int, warmup: int, min_ratio: float) -> Callable[[int], float]:
    def fn(step: int) -> float:
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return fn


def disable_dropout(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
        if isinstance(m, nn.MultiheadAttention):
            m.dropout = 0.0


@torch.inference_mode()
def evaluate_model(model: BaseChessNet, dataset: ShardedDataset, device: torch.device, batch_size: int = 1024,
                   legal_masks: list[torch.Tensor] | None = None, recondition_elo: float | None = None,
                   cfg: TrainConfig | None = None) -> tuple[dict[str, float], list[torch.Tensor]]:
    """Evaluate on a dataset. Returns metrics and the (possibly newly built) per-batch legal masks."""
    model.eval()
    acc = MetricAccumulator()
    masks_out: list[torch.Tensor] = []
    for bi, start in enumerate(range(0, len(dataset), batch_size)):
        raw = dataset.gather(np.arange(start, min(len(dataset), start + batch_size)))
        if legal_masks is not None and bi < len(legal_masks):
            mask = legal_masks[bi]
        else:
            mask = legal_mask_batch(raw["boards"], raw["policy_targets"])
        masks_out.append(mask)
        if recondition_elo is not None:
            raw = dict(raw)
            raw["contexts"] = recondition_contexts(raw["contexts"], recondition_elo)
        batch = to_tensors(raw, device)
        out = model.forward_dict(batch["boards"], batch["contexts"], batch["style_targets"])
        parts = multitask_loss(out, batch, cfg)[1] if cfg else None
        acc.update(out, batch, mask, parts)
    return acc.result(), masks_out


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


class Trainer:
    def __init__(self, config: TrainConfig, settings: Settings | None = None, registry=None,
                 progress: ProgressFn | None = None, stop_event: threading.Event | None = None):
        self.cfg = config
        self.settings = settings or get_settings()
        self.registry = registry
        self.progress = progress or (lambda _ev: None)
        self.stop_event = stop_event or threading.Event()
        self.run_name = config.run_name or f"{config.architecture}-{time.strftime('%Y%m%d-%H%M%S')}"
        self.run_dir = Path(config.output_dir) if config.output_dir else self.settings.artifacts_dir / "training" / self.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / "trainer_state.pt"
        self.best_path = self.run_dir / "best.pt"
        self.device = resolve_device(config.device)
        configure_torch_threads(config.num_threads)

    # ── model construction ─────────────────────────────────────────────────
    def _init_model(self) -> tuple[BaseChessNet, ModelSpec, list[str]]:
        cfg = self.cfg
        parents: list[str] = []
        if cfg.init_checkpoint or cfg.init_model_id:
            if cfg.init_checkpoint:
                loaded = load_checkpoint(cfg.init_checkpoint, device="cpu", eval_mode=False)
            else:
                if self.registry is None:
                    raise ValueError("init_model_id requires a model registry")
                loaded = self.registry.load_model(cfg.init_model_id, device="cpu")
                parents = [self.registry.get(cfg.init_model_id).model_id]
            model, spec = loaded.model, loaded.spec
        else:
            spec = ModelSpec(architecture=cfg.architecture, compact=cfg.compact)
            torch.manual_seed(cfg.seed)
            model = spec.build()
        model.to(self.device)
        if cfg.disable_dropout:
            disable_dropout(model)
        return model, spec, parents

    def _emit(self, **ev: Any) -> None:
        try:
            self.progress(ev)
        except Exception:  # progress reporting must never kill training
            log.exception("progress callback failed")

    def _save_state(self, model, opt, sched, epoch: int, batch_in_epoch: int, global_step: int, best: float,
                    bad_evals: int, history: list, spec: ModelSpec, parents: list[str], elapsed: float) -> None:
        _atomic_torch_save({
            "config": asdict(self.cfg), "spec": asdict(spec), "parents": parents,
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
            "epoch": epoch, "batch_in_epoch": batch_in_epoch, "global_step": global_step,
            "best_val_nll": best, "bad_evals": bad_evals, "history": history, "elapsed": elapsed,
            "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()},
        }, self.state_path)

    # ── main loop ───────────────────────────────────────────────────────────
    def run(self) -> TrainResult:
        cfg = self.cfg
        data_dir = resolve_data_dir(cfg.data_dir, self.settings)
        self._emit(stage="loading", message=f"loading data from {data_dir}", progress=0.0)
        train = ShardedDataset.from_dir(data_dir, "train", max_positions=cfg.max_positions, seed=cfg.seed)
        val = ShardedDataset.from_dir(data_dir, "val", max_positions=cfg.val_max_positions, seed=cfg.seed + 1)
        steps_per_epoch = train.num_batches(cfg.batch_size, drop_last=True) or 1
        total_steps = steps_per_epoch * cfg.epochs

        model, spec, parents = self._init_model()
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            (no_decay if p.ndim <= 1 or name.endswith("pos_embed_2d") or "embedding" in name or name.endswith("cls_token")
             else decay).append(p)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=cfg.learning_rate, betas=(0.9, 0.98))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(total_steps, cfg.warmup_steps, cfg.min_lr_ratio))

        start_epoch, start_batch, global_step = 0, 0, 0
        best, bad_evals, history, elapsed_prev = float("inf"), 0, [], 0.0
        if self.state_path.exists():
            st = torch.load(self.state_path, map_location="cpu", weights_only=False)
            model.load_state_dict(st["model"])
            if cfg.disable_dropout:
                disable_dropout(model)
            opt.load_state_dict(st["optimizer"])
            sched.load_state_dict(st["scheduler"])
            start_epoch, start_batch, global_step = st["epoch"], st["batch_in_epoch"], st["global_step"]
            best, bad_evals, history = st["best_val_nll"], st["bad_evals"], st["history"]
            parents = st.get("parents", parents)
            elapsed_prev = st.get("elapsed", 0.0)
            torch.set_rng_state(st["rng"]["torch"])
            np.random.set_state(st["rng"]["numpy"])
            random.setstate(st["rng"]["python"])
            log.info("resumed from %s at epoch %d batch %d", self.state_path, start_epoch, start_batch)
            self._emit(stage="resumed", epoch=start_epoch, step=global_step, message=f"resumed at epoch {start_epoch}")

        params = count_parameters(model)
        log.info("training %s (%d params) on %s: %d positions, %d steps/epoch, device=%s", spec.architecture, params,
                 data_dir, len(train), steps_per_epoch, self.device)
        val_masks: list[torch.Tensor] | None = None
        t_start = time.time()
        stopped_early = False
        epoch = start_epoch

        def do_eval(epoch_f: float) -> bool:
            """Validate; returns True when early stopping triggers."""
            nonlocal best, bad_evals, val_masks
            vm, val_masks = evaluate_model(model, val, self.device, cfg.eval_batch_size, val_masks, cfg=cfg)
            score = vm.get("masked_policy_nll", vm["policy_nll"])
            improved = score < best - 1e-4
            if improved:
                best, bad_evals = score, 0
                save_checkpoint(self.best_path, model, spec, {
                    "source": "human_supervised", "epoch": epoch_f, "val_metrics": vm, "parents": parents,
                    "train_config": asdict(cfg)})
            else:
                bad_evals += 1
            rec = {"epoch": round(epoch_f, 3), "step": global_step, "lr": opt.param_groups[0]["lr"],
                   **{f"train_{k}": v for k, v in running_avg().items()}, **{f"val_{k}": v for k, v in vm.items()
                                                                            if not k.startswith(("n_", "loss_"))},
                   "improved": improved, "elapsed_sec": round(elapsed_prev + time.time() - t_start, 1)}
            history.append(rec)
            self._emit(stage="eval", epoch=epoch_f, step=global_step, total_steps=total_steps,
                       progress=min(1.0, global_step / max(1, total_steps)), metrics=rec)
            model.train()
            return bad_evals >= cfg.patience

        run_sums: dict[str, float] = {}
        run_n = [0]

        def running_avg() -> dict[str, float]:
            return {k: round(v / max(1, run_n[0]), 5) for k, v in run_sums.items()}

        model.train()
        try:
            for epoch in range(start_epoch, cfg.epochs):
                run_sums.clear()
                run_n[0] = 0
                first_batch = start_batch if epoch == start_epoch else 0
                it = train.iter_batches(cfg.batch_size, shuffle=True, seed=cfg.seed * 1000 + epoch, drop_last=True,
                                        device=self.device, start_batch=first_batch)
                for bi, batch in enumerate(it, start=first_batch):
                    out = model.forward_dict(batch["boards"], batch["contexts"], batch["style_targets"])
                    loss, parts = multitask_loss(out, batch, cfg)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if cfg.grad_clip > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    opt.step()
                    sched.step()
                    global_step += 1
                    for k, v in parts.items():
                        run_sums[k] = run_sums.get(k, 0.0) + v
                    run_n[0] += 1
                    if global_step % cfg.log_every_steps == 0:
                        rate = (global_step - (start_epoch * steps_per_epoch + start_batch)) * cfg.batch_size / max(1e-6, time.time() - t_start)
                        self._emit(stage="train", epoch=epoch + bi / steps_per_epoch, step=global_step,
                                   total_steps=total_steps, progress=global_step / total_steps,
                                   metrics={**running_avg(), "lr": opt.param_groups[0]["lr"], "positions_per_sec": rate})
                    if cfg.checkpoint_every_steps and global_step % cfg.checkpoint_every_steps == 0:
                        self._save_state(model, opt, sched, epoch, bi + 1, global_step, best, bad_evals, history, spec,
                                         parents, elapsed_prev + time.time() - t_start)
                    if cfg.eval_every_steps and global_step % cfg.eval_every_steps == 0 and bi + 1 < steps_per_epoch:
                        if do_eval(epoch + (bi + 1) / steps_per_epoch):
                            stopped_early = True
                            break
                    over_budget = cfg.max_train_seconds and (elapsed_prev + time.time() - t_start) > cfg.max_train_seconds
                    if self.stop_event.is_set() or over_budget:
                        self._save_state(model, opt, sched, epoch, bi + 1, global_step, best, bad_evals, history, spec,
                                         parents, elapsed_prev + time.time() - t_start)
                        if over_budget:
                            do_eval(epoch + (bi + 1) / steps_per_epoch)
                            stopped_early = True
                            break
                        raise InterruptedError("training stopped by request")
                if stopped_early:
                    break
                stop = do_eval(epoch + 1.0)
                self._save_state(model, opt, sched, epoch + 1, 0, global_step, best, bad_evals, history, spec, parents,
                                 elapsed_prev + time.time() - t_start)
                if stop:
                    stopped_early = True
                    break
        finally:
            train_seconds = elapsed_prev + time.time() - t_start
        epochs_completed = min(cfg.epochs, epoch + (0 if stopped_early else 1))

        # ── final evaluation on the held-out test split ──────────────────────
        if not self.best_path.exists():
            save_checkpoint(self.best_path, model, spec, {"source": "human_supervised", "parents": parents})
        best_model = load_checkpoint(self.best_path, device=self.device).model
        self._emit(stage="test", message="evaluating on held-out test split", progress=0.97)
        test = ShardedDataset.from_dir(data_dir, "test", max_positions=cfg.test_max_positions, seed=cfg.seed + 2)
        test_metrics, test_masks = evaluate_model(best_model, test, self.device, cfg.eval_batch_size, cfg=cfg)
        if cfg.conditioning_ablation:
            abl, _ = evaluate_model(best_model, test, self.device, cfg.eval_batch_size, test_masks, recondition_elo=1500.0)
            test_metrics["ablation_fixed1500_masked_top1"] = abl.get("masked_top1", 0.0)
            test_metrics["ablation_fixed1500_masked_nll"] = abl.get("masked_policy_nll", 0.0)
            for k, v in abl.items():
                if k.startswith("masked_top1_"):
                    test_metrics[f"ablation_{k}"] = v
        val_metrics = history[-1] if history else {}
        baseline: dict[str, float] = {}
        if cfg.compare_model_id and self.registry is not None:
            try:
                bm = self.registry.load_model(cfg.compare_model_id, device=self.device).model
                baseline, _ = evaluate_model(bm, test, self.device, cfg.eval_batch_size, test_masks)
            except KeyError:
                log.warning("compare model %s not found", cfg.compare_model_id)

        result = TrainResult(run_dir=str(self.run_dir), best_checkpoint=str(self.best_path),
                             epochs_completed=epochs_completed, history=history, val_metrics=val_metrics,
                             test_metrics=test_metrics, baseline_test_metrics=baseline, train_seconds=train_seconds,
                             stopped_early=stopped_early)
        # persist metrics into the checkpoint metadata so `evaluate`/registry consumers can read them
        save_checkpoint(self.best_path, best_model, spec, {
            "source": "human_supervised", "parents": parents, "test_metrics": test_metrics,
            "train_config": asdict(cfg), "data_dir": str(data_dir), "train_seconds": train_seconds})

        if cfg.register and self.registry is not None:
            make_default = cfg.make_default == "always"
            if cfg.make_default == "if_better" and baseline:
                make_default = test_metrics.get("masked_top1", test_metrics["top1"]) >= baseline.get(
                    "masked_top1", baseline["top1"]) and test_metrics["top1"] >= baseline["top1"]
            display = cfg.display_name or f"Human {spec.architecture.title()} ({self.run_name})"
            metrics = {k: float(v) for k, v in test_metrics.items() if isinstance(v, (int, float))}
            metrics.update({"train_seconds": float(train_seconds), "train_positions": float(len(train))})
            if cfg.model_id:
                try:
                    self.registry.get(cfg.model_id)
                    raise ValueError(f"model_id {cfg.model_id} already registered")
                except KeyError:
                    pass
            rec = self.registry.register(
                self.best_path, display_name=display, source="human_supervised",
                human_top1=float(test_metrics.get("masked_top1", test_metrics["top1"])), parent_ids=parents,
                metrics=metrics, copy=True, model_id=cfg.model_id or None, make_default=make_default)
            result.model_id = rec.model_id
            result.made_default = make_default
            if baseline and cfg.compare_model_id:
                self.registry.update_metrics(cfg.compare_model_id, human_top1=float(baseline.get("masked_top1", 0.0)),
                                             **{f"test_{k}": float(v) for k, v in baseline.items()
                                                if k in ("top1", "masked_top1", "policy_nll", "masked_policy_nll")})
        (self.run_dir / "result.json").write_text(json.dumps(asdict(result), indent=2, default=float), encoding="utf-8")
        self._emit(stage="done", progress=1.0, model_id=result.model_id, metrics=test_metrics)
        return result
