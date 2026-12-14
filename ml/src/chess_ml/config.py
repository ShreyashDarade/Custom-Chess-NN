"""Service-wide settings. Every path is overridable with a CHESS_ML_* environment variable."""

from __future__ import annotations

import os
import shutil
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# ml/src/chess_ml/config.py -> repository root
REPO_ROOT = Path(__file__).resolve().parents[3]


def _find_stockfish() -> str | None:
    env = os.environ.get("STOCKFISH_PATH")
    if env and Path(env).is_file():
        return env
    bundled = REPO_ROOT / "bin" / "stockfish"
    if bundled.exists():
        for candidate in sorted(bundled.rglob("stockfish*")):
            if candidate.is_file() and candidate.suffix.lower() in {".exe", ""}:
                return str(candidate)
    for name in ("stockfish", "stockfish.exe"):
        found = shutil.which(name)
        if found:
            return found
    for p in ("/opt/homebrew/bin/stockfish", "/usr/local/bin/stockfish", "/usr/games/stockfish"):
        if Path(p).is_file():
            return p
    return None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHESS_ML_", env_file=".env", extra="ignore")

    data_dir: Path = Field(default_factory=lambda: REPO_ROOT / "data")
    artifacts_dir: Path = Field(default_factory=lambda: REPO_ROOT / "artifacts")
    grpc_host: str = "127.0.0.1"
    grpc_port: int = 50051
    device: str = "auto"                      # auto | cpu | mps | cuda
    torch_threads: int = 0                    # 0 = let torch decide
    quantize_cpu_inference: bool = False      # dynamic INT8 for Linear layers on CPU
    inference_cache_size: int = 16384         # LRU entries (position+conditioning -> outputs)
    max_batch_size: int = 64                  # dynamic micro-batching ceiling
    batch_window_ms: float = 2.0              # how long the batcher waits to fill a batch
    stockfish_path: str | None = Field(default_factory=_find_stockfish)

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def runs_dir(self) -> Path:
        return self.artifacts_dir / "runs"

    @property
    def jobs_dir(self) -> Path:
        return self.artifacts_dir / "jobs"

    @property
    def calibration_path(self) -> Path:
        return self.artifacts_dir / "calibration" / "skill_calibration.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    for d in (s.artifacts_dir, s.models_dir, s.runs_dir, s.jobs_dir, s.calibration_path.parent):
        d.mkdir(parents=True, exist_ok=True)
    return s
