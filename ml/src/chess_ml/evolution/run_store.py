"""On-disk layout and durability for one evolution run.

artifacts/runs/<run_id>/
  state.json        full resumable run state (members, lineage, history, phase markers); atomic
  status.json       small, frequently updated live status (pb.RunStatus + throughput + pid); atomic
  events.jsonl      append-only pb.RunEvent stream (JSON lines)
  control.json      commands from the manager: pause / stop / save (written by the parent only)
  seed.pt           frozen copy of the seed network (human reference + benchmark opponent)
  members/<id>.pt   member checkpoints (nn.checkpoint format, atomic)
  champions/<id>.pt every promoted champion (never deleted)
  registry_sync.json champion member_id -> registered model_id (written by whoever registers)

Writers: while a run's child process is alive it is the only writer of state/status/events; the
manager only writes control.json (and status.json after the child has exited).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from google.protobuf.json_format import MessageToDict, ParseDict

from chess_ml.rpc.generated import ml_service_pb2 as pb

ACTIVE_STATES = {"pending", "running", "paused", "stopping"}
TERMINAL_STATES = {"stopped", "completed", "failed", "interrupted"}


def now_ms() -> int:
    return int(time.time() * 1000)


def write_json_atomic(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp", prefix=path.name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, default=float)
        for attempt in range(20):  # Windows: a reader may briefly hold the target open
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def read_json(path: Path, default: Any = None) -> Any:
    for attempt in range(20):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return default
        except (PermissionError, json.JSONDecodeError):
            if attempt == 19:
                return default
            time.sleep(0.05)
    return default


def msg_to_dict(msg) -> dict:
    return MessageToDict(msg, preserving_proto_field_name=True, always_print_fields_with_no_presence=True)


def dict_to_msg(d: dict, msg):
    return ParseDict(d or {}, msg, ignore_unknown_fields=True)


class RunStore:
    def __init__(self, run_dir: str | Path):
        self.dir = Path(run_dir)
        self.run_id = self.dir.name
        self._event_lock = threading.Lock()

    # ── paths ────────────────────────────────────────────────────────────────
    @property
    def state_path(self) -> Path:
        return self.dir / "state.json"

    @property
    def status_path(self) -> Path:
        return self.dir / "status.json"

    @property
    def events_path(self) -> Path:
        return self.dir / "events.jsonl"

    @property
    def control_path(self) -> Path:
        return self.dir / "control.json"

    @property
    def seed_path(self) -> Path:
        return self.dir / "seed.pt"

    @property
    def sync_path(self) -> Path:
        return self.dir / "registry_sync.json"

    def member_path(self, member_id: str) -> Path:
        return self.dir / "members" / f"{member_id}.pt"

    def champion_path(self, member_id: str) -> Path:
        return self.dir / "champions" / f"{member_id}.pt"

    def rel(self, path: Path) -> str:
        return Path(path).resolve().relative_to(self.dir.resolve()).as_posix()

    def abs(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.dir / p

    def exists(self) -> bool:
        return self.state_path.exists() or self.status_path.exists()

    # ── state / status ───────────────────────────────────────────────────────
    def read_state(self) -> dict | None:
        return read_json(self.state_path)

    def write_state(self, state: dict) -> None:
        write_json_atomic(self.state_path, state)

    def read_status_raw(self) -> dict:
        return read_json(self.status_path, {}) or {}

    def read_status(self) -> pb.RunStatus:
        raw = self.read_status_raw()
        return dict_to_msg(raw.get("status", {}), pb.RunStatus())

    def write_status(self, status: pb.RunStatus, **extra: Any) -> None:
        raw = {"status": msg_to_dict(status), **extra}
        write_json_atomic(self.status_path, raw)

    # ── events ───────────────────────────────────────────────────────────────
    def append_event(self, event: pb.RunEvent) -> None:
        line = json.dumps(msg_to_dict(event), separators=(",", ":"))
        with self._event_lock:
            with open(self.events_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()

    def events_size(self) -> int:
        try:
            return self.events_path.stat().st_size
        except FileNotFoundError:
            return 0

    def read_events(self, offset: int = 0) -> tuple[list[pb.RunEvent], int]:
        """Complete event lines after byte `offset`; returns (events, new offset)."""
        try:
            with open(self.events_path, "rb") as f:
                f.seek(offset)
                data = f.read()
        except FileNotFoundError:
            return [], offset
        end = data.rfind(b"\n")
        if end < 0:
            return [], offset
        out: list[pb.RunEvent] = []
        for line in data[: end + 1].splitlines():
            if not line.strip():
                continue
            try:
                out.append(dict_to_msg(json.loads(line), pb.RunEvent()))
            except (json.JSONDecodeError, Exception):  # noqa: BLE001 - skip a corrupt line
                continue
        return out, offset + end + 1

    # ── control ──────────────────────────────────────────────────────────────
    def read_control(self) -> dict:
        return read_json(self.control_path, {}) or {}

    def write_control(self, **updates: Any) -> dict:
        ctl = self.read_control()
        ctl.update(updates)
        write_json_atomic(self.control_path, ctl)
        return ctl

    def clear_control(self) -> None:
        write_json_atomic(self.control_path, {"pause": False, "stop": False, "save_seq": self.read_control().get("save_seq", 0)})

    # ── registry sync ────────────────────────────────────────────────────────
    def read_sync(self) -> dict[str, str]:
        return read_json(self.sync_path, {}) or {}

    def write_sync(self, mapping: dict[str, str]) -> None:
        write_json_atomic(self.sync_path, mapping)

    # ── checkpoints ──────────────────────────────────────────────────────────
    def copy_checkpoint(self, src: Path, dst: Path) -> Path:
        """Byte-identical copy (temp + rename)."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=dst.parent, suffix=".tmp")
        os.close(fd)
        try:
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return dst

    def apply_retention(self, keep_member_ids: set[str]) -> list[str]:
        """Delete member checkpoints not in `keep_member_ids` (champions/ is never touched)."""
        removed: list[str] = []
        mdir = self.dir / "members"
        if not mdir.exists():
            return removed
        for p in mdir.glob("*.pt"):
            if p.stem not in keep_member_ids:
                try:
                    p.unlink()
                    removed.append(p.stem)
                except OSError:
                    pass
        return removed
