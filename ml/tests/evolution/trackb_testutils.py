"""Shared helpers/fixtures for the Track B tests (imported by the conftest.py of each Track B test dir)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
import torch

from chess_ml.config import REPO_ROOT, Settings

torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))

REAL_MODELS = REPO_ROOT / "artifacts" / "models"
DATA_DIR = REPO_ROOT / "data"


def _have_seed() -> bool:
    return (REAL_MODELS / "registry.json").is_file()


requires_seed = pytest.mark.skipif(not _have_seed(), reason="no model registry / seed checkpoint")
requires_data = pytest.mark.skipif(not (DATA_DIR / "processed" / "train.npz").is_file(), reason="no processed data")


@pytest.fixture(scope="session")
def seed_model():
    from chess_ml.inference.model_registry import ModelRegistry

    if not _have_seed():
        pytest.skip("no seed model")
    reg = ModelRegistry(REAL_MODELS)
    return reg.load_model(None)


@pytest.fixture()
def isolated_settings(tmp_path: Path) -> Settings:
    """Settings with a private artifacts dir (copy of the model registry), real data, no Stockfish."""
    if not _have_seed():
        pytest.skip("no seed model")
    art = tmp_path / "artifacts"
    (art / "models").mkdir(parents=True)
    reg = __import__("json").loads((REAL_MODELS / "registry.json").read_text(encoding="utf-8"))
    rec = next(r for r in reg["models"] if r["model_id"] == reg["default_model_id"])
    src = Path(rec["checkpoint_path"])
    src = src if src.is_absolute() else REAL_MODELS / src
    dst = art / "models" / "seed.pt"
    shutil.copyfile(src, dst)
    rec = dict(rec, checkpoint_path="seed.pt")
    (art / "models" / "registry.json").write_text(
        __import__("json").dumps({"default_model_id": rec["model_id"], "models": [rec]}), encoding="utf-8")
    return Settings(artifacts_dir=art, data_dir=DATA_DIR, torch_threads=1, stockfish_path=None)
