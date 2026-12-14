"""JobManager: background human-training jobs with JobStatus + history (thread and process modes)."""

from __future__ import annotations

import pytest

from chess_ml.inference.model_registry import ModelRegistry
from chess_ml.rpc.generated import ml_service_pb2 as pb
from chess_ml.training.jobs import JobManager

FAST = {"val_max_positions": 96, "test_max_positions": 96, "eval_batch_size": 96, "log_every_steps": 1,
        "conditioning_ablation": False}


def _cfg(**kw):
    base = dict(architecture="transformer", compact=True, epochs=1, batch_size=32, max_positions=128,
                device="cpu", display_name="Job Test")
    base.update(kw)
    return pb.HumanTrainingConfig(**base)


def test_job_lifecycle_thread_mode(tmp_settings):
    reg = ModelRegistry(tmp_settings.models_dir)
    jm = JobManager(tmp_settings, reg, mode="thread")
    st = jm.start(_cfg(), overrides=FAST)
    assert st.state in ("pending", "running") and st.kind == "human_training" and st.job_id
    with pytest.raises(RuntimeError):  # one training job at a time
        jm.start(_cfg(), overrides=FAST)
    final = jm.wait(st.job_id, timeout=300)
    assert final.state == "completed", final.message
    assert final.progress == 1.0 and final.result_model_id
    assert reg.get(final.result_model_id).source == "human_supervised"
    assert len(final.history) > 0 and "test_masked_top1" in final.metrics
    assert final.started_at_ms <= final.updated_at_ms
    listed = jm.list().jobs
    assert listed[0].job_id == st.job_id
    with pytest.raises(KeyError):
        jm.get("nope")
    jm.shutdown()


def test_invalid_configs_rejected(tmp_settings):
    jm = JobManager(tmp_settings, ModelRegistry(tmp_settings.models_dir), mode="thread")
    with pytest.raises(ValueError):
        jm.start(_cfg(architecture="lstm"))
    with pytest.raises(ValueError):
        jm.start(_cfg(batch_size=1))
    with pytest.raises(KeyError):
        jm.start(_cfg(init_model_id="does-not-exist"))


def test_interrupted_job_marked_failed_on_restart(tmp_settings):
    import json

    d = tmp_settings.jobs_dir / "job-stale"
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"job_id": "job-stale", "state": "running", "pid": 999999,
                                               "started_at_ms": 1}), encoding="utf-8")
    jm = JobManager(tmp_settings, ModelRegistry(tmp_settings.models_dir), mode="thread")
    st = jm.get("job-stale")
    assert st.state == "failed" and "interrupted" in st.message


@pytest.mark.slow
def test_job_process_mode(tmp_settings):
    """The server default: the trainer runs in a child process (`chess-ml train-human --job-dir`)."""
    reg = ModelRegistry(tmp_settings.models_dir)
    jm = JobManager(tmp_settings, reg, mode="process")
    st = jm.start(_cfg(max_positions=64), overrides=FAST)
    final = jm.wait(st.job_id, timeout=600)
    assert final.state == "completed", final.message
    assert reg.get(final.result_model_id)
