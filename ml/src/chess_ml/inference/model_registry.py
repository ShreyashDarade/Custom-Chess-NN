"""File-backed registry of playable models (artifacts/models/registry.json).

Every network the product can play with (human-trained Track A models, evolution champions,
imported checkpoints) is registered here with its lineage and headline metrics. Thread-safe;
writes are atomic.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from chess_ml.nn.checkpoint import LoadedCheckpoint, ModelSpec, load_checkpoint, read_checkpoint_payload

import torch


@dataclass
class ModelRecord:
    model_id: str
    display_name: str
    architecture: str
    compact: bool
    checkpoint_path: str            # relative to the models dir when stored inside it, else absolute
    source: str = "human_supervised"  # human_supervised | evolution_champion | evolution_member | imported
    run_id: str = ""
    generation: int = 0
    elo: float = 0.0
    human_top1: float = 0.0
    parameters: int = 0
    parent_ids: list[str] = field(default_factory=list)
    created_at_ms: int = 0
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(architecture=self.architecture, compact=self.compact)


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s or "model"


class ModelRegistry:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.models_dir / "registry.json"
        self._lock = threading.RLock()
        self.lock_path = self.models_dir / "registry.lock"
        self._records: dict[str, ModelRecord] = {}
        self._default_id = ""
        self._mtime_ns = -1
        with self._lock, self._file_lock():
            self._load()
            if not self._records:
                self._bootstrap_legacy()

    # Several processes (gRPC server, trainer jobs, evolution runs) share registry.json. Every mutation is
    # a read-modify-write under an inter-process lock file, and reads refresh when the file changed.
    @contextlib.contextmanager
    def _file_lock(self, timeout: float = 30.0):
        if getattr(self, "_flock_depth", 0) > 0:  # re-entrant within this instance (callers hold self._lock)
            self._flock_depth += 1
            try:
                yield
            finally:
                self._flock_depth -= 1
            return
        deadline = time.time() + timeout
        fd = None
        while fd is None:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:  # break locks left behind by a crashed process
                    if time.time() - self.lock_path.stat().st_mtime > 60:
                        self.lock_path.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                if time.time() > deadline:
                    raise TimeoutError(f"registry lock busy: {self.lock_path}")
                time.sleep(0.01)
        self._flock_depth = 1
        try:
            yield
        finally:
            self._flock_depth = 0
            os.close(fd)
            with contextlib.suppress(FileNotFoundError):
                os.remove(self.lock_path)

    def _refresh(self) -> None:
        try:
            mtime = self.index_path.stat().st_mtime_ns
        except FileNotFoundError:
            return
        if mtime != self._mtime_ns:
            self._load()

    # ── persistence ──────────────────────────────────────────────────────────
    def _load(self) -> None:
        if not self.index_path.exists():
            return
        for attempt in range(5):
            try:
                mtime = self.index_path.stat().st_mtime_ns
                raw = json.loads(self.index_path.read_text(encoding="utf-8"))
                break
            except (json.JSONDecodeError, PermissionError):  # mid-replace on Windows
                if attempt == 4:
                    raise
                time.sleep(0.02)
        known = set(ModelRecord.__dataclass_fields__)
        self._records = {r["model_id"]: ModelRecord(**{k: v for k, v in r.items() if k in known})
                         for r in raw.get("models", [])}
        self._default_id = raw.get("default_model_id", "")
        self._mtime_ns = mtime

    def _save(self) -> None:
        payload = {"default_model_id": self._default_id, "models": [asdict(r) for r in self._records.values()]}
        fd, tmp = tempfile.mkstemp(dir=self.models_dir, suffix=".json.tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        for attempt in range(10):
            try:
                os.replace(tmp, self.index_path)
                break
            except PermissionError:  # Windows: a reader has the file open
                if attempt == 9:
                    raise
                time.sleep(0.02)
        self._mtime_ns = self.index_path.stat().st_mtime_ns

    def _bootstrap_legacy(self) -> None:
        """Register checkpoints shipped from the previous version (artifacts/models/legacy/*_best.pt)."""
        legacy = self.models_dir / "legacy"
        preferred = None
        for path in sorted(legacy.glob("*_best.pt")) if legacy.exists() else []:
            arch = path.stem.replace("_best", "")
            rec = self.register(path, display_name=f"Human {arch.title()} v0", source="human_supervised", copy=False,
                                model_id=f"human-{arch}-v0")
            if arch == "transformer":
                preferred = rec.model_id
        if preferred:
            self.set_default(preferred)

    # ── queries ──────────────────────────────────────────────────────────────
    def list(self) -> list[ModelRecord]:
        with self._lock:
            self._refresh()
            return sorted(self._records.values(), key=lambda r: r.created_at_ms)

    def get(self, model_id: str | None) -> ModelRecord:
        with self._lock:
            self._refresh()
            mid = model_id or self._default_id
            if mid not in self._records:
                raise KeyError(f"unknown model_id: {model_id!r}")
            return self._records[mid]

    def default_id(self) -> str:
        with self._lock:
            self._refresh()
            return self._default_id

    def resolve_path(self, record: ModelRecord) -> Path:
        p = Path(record.checkpoint_path)
        return p if p.is_absolute() else self.models_dir / p

    def load_model(self, model_id: str | None, device: torch.device | str = "cpu") -> LoadedCheckpoint:
        """Load a fresh (uncached) copy of the model. Use the inference engine for cached serving."""
        return load_checkpoint(self.resolve_path(self.get(model_id)), device=device)

    # ── mutations ────────────────────────────────────────────────────────────
    def set_default(self, model_id: str) -> None:
        with self._lock, self._file_lock():
            self._load()
            if model_id not in self._records:
                raise KeyError(f"unknown model_id: {model_id!r}")
            self._default_id = model_id
            self._save()

    def register(
        self,
        checkpoint_path: str | Path,
        display_name: str,
        source: str = "human_supervised",
        run_id: str = "",
        generation: int = 0,
        elo: float = 0.0,
        human_top1: float = 0.0,
        parent_ids: list[str] | tuple[str, ...] = (),
        metrics: dict[str, float] | None = None,
        copy: bool = True,
        model_id: str | None = None,
        make_default: bool = False,
    ) -> ModelRecord:
        """Register a checkpoint. With copy=True it is copied into the models dir (immutable snapshot)."""
        src = Path(checkpoint_path)
        spec, state, _meta = read_checkpoint_payload(src)
        params = int(sum(t.numel() for t in state.values() if t.dtype.is_floating_point))
        with self._lock, self._file_lock():
            self._load()
            mid = model_id or f"{_slug(display_name)}-{int(time.time() * 1000) % 10**8:08d}"
            if copy:
                dest = self.models_dir / f"{mid}.pt"
                shutil.copy2(src, dest)
                stored = dest.name
            else:
                try:
                    stored = src.resolve().relative_to(self.models_dir.resolve()).as_posix()
                except ValueError:
                    stored = src.resolve().as_posix()
            rec = ModelRecord(
                model_id=mid, display_name=display_name, architecture=spec.architecture, compact=spec.compact,
                checkpoint_path=stored, source=source, run_id=run_id, generation=generation, elo=elo,
                human_top1=human_top1, parameters=params, parent_ids=list(parent_ids),
                created_at_ms=int(time.time() * 1000), metrics=dict(metrics or {}),
            )
            self._records[mid] = rec
            if make_default or not self._default_id:
                self._default_id = mid
            self._save()
            return rec

    def update_metrics(self, model_id: str, **fields: float) -> ModelRecord:
        with self._lock, self._file_lock():
            self._load()
            rec = self.get(model_id)
            for k, v in fields.items():
                if hasattr(rec, k) and k not in {"model_id", "checkpoint_path"}:
                    setattr(rec, k, v)
                else:
                    rec.metrics[k] = float(v)
            self._save()
            return rec
