"""Track A trainer: learning, resume (epoch and mid-epoch), schedule, loss, metrics, registration."""

from __future__ import annotations

import math
import threading

import numpy as np
import pytest
import torch

from chess_ml.data.datasets import ShardedDataset, to_tensors
from chess_ml.inference.model_registry import ModelRegistry
from chess_ml.nn.checkpoint import ModelSpec
from chess_ml.training.metrics import board_from_planes, legal_indices_from_planes, recondition_contexts
from chess_ml.training.trainer import TrainConfig, Trainer, evaluate_model, lr_lambda_factory, multitask_loss


def _cfg(tmp_path, **kw) -> TrainConfig:
    base = dict(architecture="transformer", compact=True, epochs=1, batch_size=64, learning_rate=2e-3, warmup_steps=4,
                val_max_positions=192, test_max_positions=192, eval_batch_size=192, log_every_steps=2,
                checkpoint_every_steps=5, register=False, output_dir=str(tmp_path / "run"), seed=0, patience=5,
                conditioning_ablation=False)
    base.update(kw)
    return TrainConfig(**base)


@pytest.mark.slow
def test_training_reduces_heldout_val_loss(tmp_settings, tmp_path):
    cfg = _cfg(tmp_path, epochs=3)
    val = ShardedDataset.from_dir(tmp_settings.processed_dir, "val", max_positions=cfg.val_max_positions, seed=cfg.seed + 1)
    torch.manual_seed(cfg.seed)
    init = ModelSpec("transformer", True).build()
    before, _ = evaluate_model(init, val, torch.device("cpu"), 192, cfg=cfg)
    res = Trainer(cfg, tmp_settings).run()
    after = res.history[-1]
    assert after["val_policy_nll"] < before["policy_nll"] - 1.0, (before["policy_nll"], after["val_policy_nll"])
    assert after["val_top1"] > before["top1"]
    assert res.epochs_completed == 3
    assert set(res.test_metrics) >= {"top1", "top3", "top5", "policy_nll", "masked_top1", "masked_policy_nll", "wdl_acc",
                                     "elo_mae", "time_mae_sec", "style_acc"}
    assert any(k.startswith("top1_") for k in res.test_metrics)  # per-tier buckets


def test_resume_continues_from_saved_epoch(tmp_settings, tmp_path):
    events = []
    r1 = Trainer(_cfg(tmp_path, epochs=1, max_positions=256), tmp_settings, progress=events.append).run()
    st = torch.load(tmp_path / "run" / "trainer_state.pt", weights_only=False)
    assert st["epoch"] == 1 and st["batch_in_epoch"] == 0
    steps = st["global_step"]
    assert steps == 256 // 64
    events2 = []
    r2 = Trainer(_cfg(tmp_path, epochs=2, max_positions=256), tmp_settings, progress=events2.append).run()
    resumed = [e for e in events2 if e.get("stage") == "resumed"]
    assert resumed and resumed[0]["epoch"] == 1 and resumed[0]["step"] == steps
    assert [h["epoch"] for h in r2.history] == [1.0, 2.0]
    assert r2.history[0] == r1.history[0]  # history carried over
    st2 = torch.load(tmp_path / "run" / "trainer_state.pt", weights_only=False)
    assert st2["epoch"] == 2 and st2["global_step"] == 2 * steps


def test_resume_mid_epoch_after_stop(tmp_settings, tmp_path):
    stop = threading.Event()

    def progress(ev):
        if ev.get("stage") == "train" and ev.get("step", 0) >= 6:
            stop.set()

    cfg = _cfg(tmp_path, epochs=1, max_positions=640, log_every_steps=1)
    with pytest.raises(InterruptedError):
        Trainer(cfg, tmp_settings, progress=progress, stop_event=stop).run()
    st = torch.load(tmp_path / "run" / "trainer_state.pt", weights_only=False)
    assert st["epoch"] == 0 and st["batch_in_epoch"] == 6 and st["global_step"] == 6
    events = []
    res = Trainer(cfg, tmp_settings, progress=events.append).run()
    assert any(e.get("stage") == "resumed" and e["step"] == 6 for e in events)
    st = torch.load(tmp_path / "run" / "trainer_state.pt", weights_only=False)
    assert st["global_step"] == 10 and res.epochs_completed == 1


def test_lr_schedule_warmup_cosine():
    f = lr_lambda_factory(total_steps=100, warmup=10, min_ratio=0.1)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(10) == pytest.approx(1.0)
    assert f(55) == pytest.approx(0.1 + 0.9 * 0.5, abs=1e-6)
    assert f(100) == pytest.approx(0.1) and f(500) == pytest.approx(0.1)
    vals = [f(s) for s in range(10, 101)]
    assert all(a >= b - 1e-12 for a, b in zip(vals, vals[1:]))


def test_multitask_loss_parts(small_data_dir):
    ds = ShardedDataset.from_dir(small_data_dir, "train", max_positions=32)
    batch = to_tensors(ds.gather(np.arange(32)))
    torch.manual_seed(0)
    model = ModelSpec("transformer", True).build()
    out = model.forward_dict(batch["boards"], batch["contexts"], batch["style_targets"])
    cfg = TrainConfig()
    loss, parts = multitask_loss(out, batch, cfg)
    assert torch.isfinite(loss)
    expected = (cfg.w_policy * parts["policy"] + cfg.w_value * parts["value"] + cfg.w_elo * parts["elo"]
                + cfg.w_style * parts["style"] + cfg.w_time * parts["time"])
    assert parts["total"] == pytest.approx(expected, rel=1e-5)
    assert parts["policy"] > math.log(100)  # untrained: near-uniform over 4672 outputs
    loss.backward()
    assert all(p.grad is not None for p in model.policy_network.parameters())


def test_legal_masks_rebuilt_from_planes(small_data_dir):
    ds = ShardedDataset.from_dir(small_data_dir, "val", max_positions=300)
    b = ds.gather(np.arange(len(ds)))
    for i in range(len(ds)):
        idx = legal_indices_from_planes(b["boards"][i])
        assert int(b["policy_targets"][i]) in set(idx.tolist())
        assert board_from_planes(b["boards"][i]).turn  # always White (side-to-move orientation)


def test_recondition_contexts_matches_encoder():
    import chess

    from chess_ml.core.board_encoding import build_context_from_board, encode_context_vector

    board = chess.Board()
    a = encode_context_vector(build_context_from_board(board, target_elo=1100, opponent_elo=1700))
    b = encode_context_vector(build_context_from_board(board, target_elo=1900, opponent_elo=1700))
    out = recondition_contexts(a[None, :], 1900.0)[0]
    np.testing.assert_allclose(out, b, atol=1e-5)


def test_trainer_registers_model(tmp_settings, tmp_path):
    reg = ModelRegistry(tmp_settings.models_dir)
    cfg = _cfg(tmp_path, epochs=1, max_positions=128, register=True, model_id="unit-test-model", make_default="always",
               display_name="Unit Test")
    res = Trainer(cfg, tmp_settings, reg).run()
    assert res.model_id == "unit-test-model" and res.made_default
    rec = reg.get("unit-test-model")
    assert rec.source == "human_supervised" and rec.human_top1 > 0 and reg.default_id() == "unit-test-model"
    assert "masked_top1" in rec.metrics
    loaded = reg.load_model("unit-test-model")
    assert loaded.spec == ModelSpec("transformer", True)
