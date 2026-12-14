"""Versioned checkpoint format for every network in the system.

Format v2 (written by `save_checkpoint`):
    {"format_version": 2, "spec": ModelSpec-as-dict, "state_dict": ..., "metadata": {...}}
Legacy v1 files ({"architecture", "compact", "model_state_dict", ...}) are read transparently.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from chess_ml.nn.architectures import BaseChessNet, build_chess_model, count_parameters

FORMAT_VERSION = 2


@dataclass(frozen=True)
class ModelSpec:
    """Everything needed to rebuild an architecture. Two models with equal specs have aligned
    parameter tensors, which is the precondition for weight crossover."""

    architecture: str = "transformer"
    compact: bool = True

    def build(self) -> BaseChessNet:
        return build_chess_model(self.architecture, compact=self.compact)


@dataclass
class LoadedCheckpoint:
    model: BaseChessNet
    spec: ModelSpec
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def parameters(self) -> int:
        return count_parameters(self.model)


def save_checkpoint(path: str | Path, model: BaseChessNet, spec: ModelSpec, metadata: dict[str, Any] | None = None) -> Path:
    """Atomically write a checkpoint (temp file + rename) so a crash never leaves a torn file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {"format_version": FORMAT_VERSION, "spec": asdict(spec), "state_dict": state, "metadata": metadata or {}}
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def read_checkpoint_payload(path: str | Path) -> tuple[ModelSpec, dict[str, torch.Tensor], dict[str, Any]]:
    raw = torch.load(Path(path), map_location="cpu", weights_only=False)
    if raw.get("format_version") == FORMAT_VERSION:
        return ModelSpec(**raw["spec"]), raw["state_dict"], dict(raw.get("metadata", {}))
    if "model_state_dict" in raw:  # legacy v1
        spec = ModelSpec(architecture=raw["architecture"], compact=bool(raw.get("compact", False)))
        meta = {k: v for k, v in raw.items() if k not in {"model_state_dict", "optimizer_state", "architecture", "compact"}}
        return spec, raw["model_state_dict"], meta
    raise ValueError(f"Unrecognised checkpoint format: {path}")


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu", eval_mode: bool = True) -> LoadedCheckpoint:
    spec, state, meta = read_checkpoint_payload(path)
    model = spec.build()
    model.load_state_dict(state, strict=True)
    model.to(device)
    if eval_mode:
        model.eval()
    return LoadedCheckpoint(model=model, spec=spec, metadata=meta)
