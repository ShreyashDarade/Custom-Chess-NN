from __future__ import annotations

import pytest
import torch

from chess_ml.config import Settings, get_settings
from chess_ml.data.datasets import write_subset

torch.set_num_threads(2)


@pytest.fixture(scope="session")
def small_data_dir(tmp_path_factory):
    """Tiny real-data subset (player-disjoint splits inherited from data/processed)."""
    src = get_settings().processed_dir
    try:
        out = tmp_path_factory.mktemp("data") / "processed"
        write_subset(src, out, {"train": 1536, "val": 384, "test": 384}, seed=0)
    except FileNotFoundError:
        pytest.skip("processed data not present")
    return out


@pytest.fixture
def tmp_settings(tmp_path, small_data_dir):
    s = Settings(artifacts_dir=tmp_path / "artifacts", data_dir=small_data_dir.parent, device="cpu")
    for d in (s.models_dir, s.jobs_dir, s.runs_dir, s.calibration_path.parent):
        d.mkdir(parents=True, exist_ok=True)
    return s
