"""Background Track A training jobs served through ``StartHumanTraining / GetJob / ListJobs``.

Each job lives in ``artifacts/jobs/<job_id>/`` (``config.json``, ``status.json``, ``train.log``, ``run/``).
In ``process`` mode (the server default) the trainer runs in a child process
(``python -m chess_ml.cli train-human --job-dir ...``) so a long CPU-bound training never starves the
gRPC inference threads and a crash cannot take the server down; ``thread`` mode runs in-process (tests).
Status is a JSON file written atomically by the job itself, so it survives server restarts; a job found
``running`` whose process no longer exists is reported ``failed`` (interrupted).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import psutil

from chess_ml.config import Settings
from chess_ml.rpc.generated import ml_service_pb2 as pb

log = logging.getLogger(__name__)

ARCHITECTURES = ("resnet", "transformer", "hybrid")
MAX_HISTORY = 400


def _now_ms() -> int:
    return int(time.time() * 1000)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: reader holds the file
            time.sleep(0.02)
    os.replace(tmp, path)


def _read_json(path: Path) -> dict:
    for _ in range(5):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, PermissionError):
            time.sleep(0.02)
    return json.loads(path.read_text(encoding="utf-8"))


def config_to_dict(cfg: pb.HumanTrainingConfig) -> dict[str, Any]:
    return {"architecture": cfg.architecture, "compact": cfg.compact, "epochs": cfg.epochs, "batch_size": cfg.batch_size,
            "learning_rate": cfg.learning_rate, "max_positions": cfg.max_positions, "device": cfg.device,
            "init_model_id": cfg.init_model_id, "display_name": cfg.display_name}


def validate_config(cfg: pb.HumanTrainingConfig, registry=None) -> None:
    arch = (cfg.architecture or "transformer").lower()
    if arch not in ARCHITECTURES:
        raise ValueError(f"architecture must be one of {ARCHITECTURES}")
    if cfg.epochs > 200:
        raise ValueError("epochs must be <= 200")
    if cfg.batch_size and not (8 <= cfg.batch_size <= 8192):
        raise ValueError("batch_size must be in [8, 8192]")
    if cfg.learning_rate and not (0 < cfg.learning_rate <= 1.0):
        raise ValueError("learning_rate must be in (0, 1]")
    if (cfg.device or "auto") not in ("auto", "cpu", "mps", "cuda"):
        raise ValueError("device must be auto|cpu|mps|cuda")
    if cfg.init_model_id and registry is not None:
        rec = registry.get(cfg.init_model_id)  # KeyError -> NOT_FOUND
        if cfg.architecture and rec.architecture != arch:
            raise ValueError(f"init model {rec.model_id} is a {rec.architecture}, not {arch}")


def train_config_from_job(job_dir: Path, cfg: dict[str, Any]):
    from chess_ml.training.trainer import TrainConfig

    arch = (cfg.get("architecture") or "transformer").lower()
    tc = TrainConfig(
        architecture=arch, compact=bool(cfg.get("compact", True)) if cfg.get("architecture") else True,
        epochs=int(cfg.get("epochs") or 3), batch_size=int(cfg.get("batch_size") or 512),
        learning_rate=float(cfg.get("learning_rate") or (4e-4 if cfg.get("init_model_id") else 1e-3)),
        max_positions=int(cfg.get("max_positions") or 0), device=cfg.get("device") or "auto",
        init_model_id=cfg.get("init_model_id") or "", display_name=cfg.get("display_name") or "",
        run_name=job_dir.name, output_dir=str(job_dir / "run"), register=True, make_default="never",
    )
    for k, v in (cfg.get("overrides") or {}).items():  # test / CLI hooks (e.g. data_dir, val_max_positions)
        setattr(tc, k, v)
    return tc


class JobStatusWriter:
    """Progress callback that maintains status.json for one job (throttled)."""

    def __init__(self, job_dir: Path):
        self.path = job_dir / "status.json"
        self.status = _read_json(self.path) if self.path.exists() else {}
        self._last_write = 0.0

    def update(self, force: bool = False, **fields: Any) -> None:
        self.status.update(fields)
        self.status["updated_at_ms"] = _now_ms()
        if force or time.time() - self._last_write > 1.0:
            _atomic_write_json(self.path, self.status)
            self._last_write = time.time()

    def __call__(self, ev: dict[str, Any]) -> None:
        stage = ev.get("stage", "")
        fields: dict[str, Any] = {"state": "running"}
        if "progress" in ev:
            fields["progress"] = float(min(0.99, max(0.0, ev["progress"]))) if stage != "done" else 1.0
        if ev.get("message"):
            fields["message"] = str(ev["message"])
        else:
            fields["message"] = f"{stage} epoch={ev.get('epoch', 0):.2f}" if "epoch" in ev else stage
        metrics = {k: float(v) for k, v in (ev.get("metrics") or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if metrics:
            merged = dict(self.status.get("metrics", {}))
            merged.update(metrics)
            fields["metrics"] = merged
            if stage in ("train", "eval"):
                hist = self.status.setdefault("history", [])
                hist.append({"step": int(ev.get("step") or 0), "values": metrics})
                if len(hist) > MAX_HISTORY:
                    del hist[: len(hist) - MAX_HISTORY]
        self.update(force=stage in ("eval", "test", "done", "resumed"), **fields)


def run_job(job_dir: str | Path, settings: Settings | None = None, registry=None, stop_event=None) -> dict:
    """Execute a job synchronously (child process or thread). Returns the final status dict."""
    from chess_ml.config import get_settings
    from chess_ml.inference.model_registry import ModelRegistry
    from chess_ml.training.trainer import Trainer

    job_dir = Path(job_dir)
    settings = settings or get_settings()
    registry = registry or ModelRegistry(settings.models_dir)
    cfg = _read_json(job_dir / "config.json")
    writer = JobStatusWriter(job_dir)
    writer.update(force=True, state="running", pid=os.getpid(), message="starting")
    try:
        tc = train_config_from_job(job_dir, cfg)
        result = Trainer(tc, settings, registry, progress=writer, stop_event=stop_event).run()
        final = {k: float(v) for k, v in result.test_metrics.items() if isinstance(v, (int, float))}
        final.update({"train_seconds": float(result.train_seconds), "epochs_completed": float(result.epochs_completed)})
        merged = dict(writer.status.get("metrics", {}))
        merged.update({f"test_{k}": v for k, v in final.items()})
        writer.update(force=True, state="completed", progress=1.0, result_model_id=result.model_id, metrics=merged,
                      message=f"registered {result.model_id}: test top-1 {final.get('masked_top1', final.get('top1', 0)):.4f}")
    except BaseException as exc:  # noqa: BLE001 - every failure must be visible in the job status
        log.exception("job %s failed", job_dir.name)
        writer.update(force=True, state="failed", message=f"{type(exc).__name__}: {exc}"[:500])
        if not isinstance(exc, Exception):
            raise
    return writer.status


def status_to_pb(d: dict) -> pb.JobStatus:
    js = pb.JobStatus(job_id=d.get("job_id", ""), kind=d.get("kind", "human_training"), state=d.get("state", "pending"),
                      progress=float(d.get("progress", 0.0)), message=d.get("message", ""),
                      started_at_ms=int(d.get("started_at_ms", 0)), updated_at_ms=int(d.get("updated_at_ms", 0)),
                      result_model_id=d.get("result_model_id", ""))
    for k, v in (d.get("metrics") or {}).items():
        js.metrics[k] = float(v)
    for h in d.get("history") or []:
        mp = js.history.add(step=int(h.get("step", 0)))
        for k, v in (h.get("values") or {}).items():
            mp.values[k] = float(v)
    return js


class JobManager:
    def __init__(self, settings: Settings, registry, mode: str = "process"):
        if mode not in ("process", "thread"):
            raise ValueError("mode must be process|thread")
        self.settings = settings
        self.registry = registry
        self.mode = mode
        self.jobs_dir = settings.jobs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen] = {}
        self._threads: dict[str, tuple[threading.Thread, threading.Event]] = {}
        self._recover()

    def _recover(self) -> None:
        for d in self.jobs_dir.iterdir() if self.jobs_dir.exists() else []:
            sp = d / "status.json"
            if not sp.exists():
                continue
            st = _read_json(sp)
            if st.get("state") in ("pending", "running"):
                pid = st.get("pid")
                alive = bool(pid) and psutil.pid_exists(int(pid)) and pid != os.getpid()
                if not alive:
                    st.update(state="failed", message="interrupted (service restarted)", updated_at_ms=_now_ms())
                    _atomic_write_json(sp, st)

    def _active_job(self) -> str | None:
        for jid, p in self._procs.items():
            if p.poll() is None:
                return jid
        for jid, (t, _) in self._threads.items():
            if t.is_alive():
                return jid
        return None

    def start(self, cfg: pb.HumanTrainingConfig, overrides: dict[str, Any] | None = None) -> pb.JobStatus:
        validate_config(cfg, self.registry)
        with self._lock:
            active = self._active_job()
            if active:
                raise RuntimeError(f"training job {active} is still running")
            job_id = f"job-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
            job_dir = self.jobs_dir / job_id
            job_dir.mkdir(parents=True)
            conf = config_to_dict(cfg)
            if overrides:
                conf["overrides"] = overrides
            _atomic_write_json(job_dir / "config.json", conf)
            status = {"job_id": job_id, "kind": "human_training", "state": "pending", "progress": 0.0,
                      "message": "queued", "metrics": {}, "history": [], "started_at_ms": _now_ms(),
                      "updated_at_ms": _now_ms(), "result_model_id": ""}
            _atomic_write_json(job_dir / "status.json", status)
            if self.mode == "process":
                logf = (job_dir / "train.log").open("w", encoding="utf-8")
                env = dict(os.environ)
                env["CHESS_ML_ARTIFACTS_DIR"] = str(self.settings.artifacts_dir)
                env["CHESS_ML_DATA_DIR"] = str(self.settings.data_dir)
                proc = subprocess.Popen([sys.executable, "-m", "chess_ml.cli", "train-human", "--job-dir", str(job_dir)],
                                        stdout=logf, stderr=subprocess.STDOUT, env=env)
                status["pid"] = proc.pid
                _atomic_write_json(job_dir / "status.json", status)
                self._procs[job_id] = proc
                threading.Thread(target=self._watch, args=(job_id, proc, logf), daemon=True).start()
            else:
                stop = threading.Event()
                t = threading.Thread(target=run_job, args=(job_dir, self.settings, self.registry, stop),
                                     name=f"job-{job_id}", daemon=True)
                self._threads[job_id] = (t, stop)
                t.start()
        return status_to_pb(status)

    def _watch(self, job_id: str, proc: subprocess.Popen, logf) -> None:
        code = proc.wait()
        logf.close()
        sp = self.jobs_dir / job_id / "status.json"
        st = _read_json(sp)
        if st.get("state") not in ("completed", "failed"):
            tail = ""
            try:
                tail = (self.jobs_dir / job_id / "train.log").read_text(encoding="utf-8", errors="replace")[-400:]
            except OSError:
                pass
            st.update(state="failed", message=f"trainer exited with code {code}: {tail}", updated_at_ms=_now_ms())
            _atomic_write_json(sp, st)

    def get(self, job_id: str) -> pb.JobStatus:
        sp = self.jobs_dir / job_id / "status.json"
        if not job_id or "/" in job_id or "\\" in job_id or ".." in job_id or not sp.exists():
            raise KeyError(f"unknown job {job_id!r}")
        return status_to_pb(_read_json(sp))

    def list(self) -> pb.ListJobsResponse:
        jobs = []
        for d in self.jobs_dir.iterdir() if self.jobs_dir.exists() else []:
            sp = d / "status.json"
            if sp.exists():
                try:
                    jobs.append(_read_json(sp))
                except (OSError, json.JSONDecodeError):
                    continue
        jobs.sort(key=lambda s: -int(s.get("started_at_ms", 0)))
        return pb.ListJobsResponse(jobs=[status_to_pb(j) for j in jobs])

    def wait(self, job_id: str, timeout: float | None = None) -> pb.JobStatus:
        deadline = time.time() + timeout if timeout else None
        while True:
            st = self.get(job_id)
            if st.state in ("completed", "failed"):
                return st
            if deadline and time.time() > deadline:
                return st
            time.sleep(0.2)

    def shutdown(self, timeout: float = 5.0) -> None:
        for jid, p in list(self._procs.items()):
            if p.poll() is None:
                log.info("terminating training job %s", jid)
                p.terminate()
                try:
                    p.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    p.kill()
        for _jid, (t, stop) in list(self._threads.items()):
            stop.set()
            t.join(timeout=timeout)
