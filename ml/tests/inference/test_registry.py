"""ModelRegistry: bootstrap, queries, default, registration, metrics, multi-process consistency."""

from __future__ import annotations

import json
import shutil

import pytest

from chess_ml.config import get_settings
from chess_ml.inference.model_registry import ModelRegistry


@pytest.fixture
def legacy_dir(tmp_path):
    src = get_settings().models_dir / "legacy" / "transformer_best.pt"
    if not src.exists():
        pytest.skip("legacy checkpoint missing")
    d = tmp_path / "models"
    (d / "legacy").mkdir(parents=True)
    shutil.copy(src, d / "legacy" / "transformer_best.pt")
    return d


def test_bootstrap_and_queries(legacy_dir):
    reg = ModelRegistry(legacy_dir)
    ids = [r.model_id for r in reg.list()]
    assert ids == ["human-transformer-v0"] and reg.default_id() == "human-transformer-v0"
    rec = reg.get(None)
    assert rec.architecture == "transformer" and rec.compact and rec.parameters > 100_000
    assert reg.resolve_path(rec).exists()
    with pytest.raises(KeyError):
        reg.get("missing")
    with pytest.raises(KeyError):
        reg.set_default("missing")
    loaded = reg.load_model("human-transformer-v0")
    assert loaded.parameters == rec.parameters


def test_register_copy_default_metrics_and_reload(legacy_dir, tmp_path):
    reg = ModelRegistry(legacy_dir)
    src = legacy_dir / "legacy" / "transformer_best.pt"
    rec = reg.register(src, display_name="My Champ", source="evolution_champion", run_id="run1", generation=3,
                       elo=1234.5, parent_ids=["a", "b"], metrics={"x": 1.0})
    assert rec.model_id.startswith("my-champ-") and (legacy_dir / f"{rec.model_id}.pt").exists()
    assert reg.default_id() == "human-transformer-v0"  # register does not steal default
    reg.set_default(rec.model_id)
    reg.update_metrics(rec.model_id, human_top1=0.31, test_nll=2.5)
    again = ModelRegistry(legacy_dir)  # persisted
    r2 = again.get(rec.model_id)
    assert again.default_id() == rec.model_id and r2.human_top1 == pytest.approx(0.31)
    assert r2.metrics["test_nll"] == 2.5 and r2.parent_ids == ["a", "b"] and r2.generation == 3
    # unknown keys written by a newer version are ignored, not fatal
    raw = json.loads((legacy_dir / "registry.json").read_text())
    raw["models"][0]["future_field"] = 1
    (legacy_dir / "registry.json").write_text(json.dumps(raw))
    assert ModelRegistry(legacy_dir).get("human-transformer-v0")


def test_two_instances_do_not_lose_updates(legacy_dir):
    a, b = ModelRegistry(legacy_dir), ModelRegistry(legacy_dir)
    src = legacy_dir / "legacy" / "transformer_best.pt"
    a.register(src, "A", copy=False, model_id="model-a")
    b.register(src, "B", copy=False, model_id="model-b")  # b had a stale view
    a.set_default("model-b")                               # a sees b's record after refresh
    fresh = ModelRegistry(legacy_dir)
    assert {"model-a", "model-b", "human-transformer-v0"} <= {r.model_id for r in fresh.list()}
    assert fresh.default_id() == "model-b" and b.default_id() == "model-b"
