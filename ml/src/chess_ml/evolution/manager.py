"""EvolutionManager: the TrainingService-facing API for evolution runs.

Each run executes in its own `multiprocessing` *spawn* child process (isolation from the gRPC
inference server: a crash, OOM or CPU-heavy phase cannot take serving down). Parent and child
communicate only through the run directory (state.json / status.json / events.jsonl written by the
child, control.json written by the parent), which is also what makes runs resumable after a
restart. One run is active at a time.

Champion registration happens in the parent (the process that owns the ModelRegistry instance):
a watcher thread follows events.jsonl and registers every `champion_changed` checkpoint with
lineage; `registry_sync.json` makes this idempotent and lets a restarted manager catch up.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import psutil
import torch

from chess_ml.config import Settings, get_settings
from chess_ml.core.device import accelerator_memory_mb, resolve_device
from chess_ml.evolution.config import RunOptions, default_config, normalize_config
from chess_ml.evolution.controller import EvolutionController, child_main, configure_process_threads, create_run
from chess_ml.evolution.population import Member
from chess_ml.evolution.run_store import ACTIVE_STATES, TERMINAL_STATES, RunStore, dict_to_msg, now_ms
from chess_ml.inference.model_registry import ModelRegistry
from chess_ml.rpc.generated import ml_service_pb2 as pb

log = logging.getLogger(__name__)


def _settings_kwargs(settings: Settings) -> dict:
    return {
        "data_dir": str(settings.data_dir), "artifacts_dir": str(settings.artifacts_dir), "device": settings.device,
        "torch_threads": settings.torch_threads, "stockfish_path": settings.stockfish_path,
    }


def _new_run_id() -> str:
    return time.strftime("run-%Y%m%d-%H%M%S-") + secrets.token_hex(2)


def _resolve_seed(registry: ModelRegistry, config: pb.EvolutionConfig) -> tuple[str, Path, str]:
    mid = config.seed_model_id or registry.default_id()
    try:
        rec = registry.get(mid)
    except KeyError as exc:
        raise ValueError(f"unknown seed_model_id {mid!r}") from exc
    return rec.model_id, registry.resolve_path(rec), rec.architecture


def register_champion(registry: ModelRegistry, store: RunStore, champion: dict, ckpt: Path, run_name: str) -> str | None:
    """Register a promoted champion (idempotent). Returns the model id."""
    mid = champion.get("member_id", "")
    if not mid or champion.get("is_seed"):
        return None
    sync = store.read_sync()
    if mid in sync:
        return sync[mid]
    model_id = f"evo-{store.run_id}-{mid}"
    try:
        registry.get(model_id)
    except KeyError:
        parents = list(champion.get("parent_ids", []))
        metrics = {"benchmark_score": float(champion.get("benchmark_score", 0.0)),
                   "tactical_accuracy": float(champion.get("tactical_accuracy", 0.0))}
        registry.register(ckpt, display_name=f"Evolved {run_name} g{champion.get('generation', 0)} {mid}",
                          source="evolution_champion", run_id=store.run_id, generation=int(champion.get("generation", 0)),
                          elo=float(champion.get("elo", 0.0)), human_top1=float(champion.get("human_top1", 0.0)),
                          parent_ids=parents, metrics=metrics, copy=True, model_id=model_id, make_default=False)
    sync[mid] = model_id
    store.write_sync(sync)
    return model_id


class EvolutionManager:
    def __init__(self, settings: Settings, registry: ModelRegistry, options: RunOptions | None = None):
        self.settings = settings
        self.registry = registry
        self.options = options  # internal knobs for new runs (None = RunOptions defaults)
        self.runs_dir = Path(settings.runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._active: dict[str, mp.process.BaseProcess] = {}
        self._watchers: dict[str, threading.Thread] = {}
        self._shutdown = threading.Event()
        self._ctx = mp.get_context("spawn")
        self._proc = psutil.Process()
        self._proc.cpu_percent(None)
        self._recover_orphans()

    # ── internals ────────────────────────────────────────────────────────────
    def _store(self, run_id: str) -> RunStore:
        if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
            raise KeyError(f"unknown run_id: {run_id!r}")
        store = RunStore(self.runs_dir / run_id)
        if not store.exists():
            raise KeyError(f"unknown run_id: {run_id!r}")
        return store

    def _pid_alive(self, raw: dict) -> bool:
        pid = int(raw.get("pid", 0) or 0)
        if pid <= 0 or pid == os.getpid():
            return False
        try:
            p = psutil.Process(pid)
            return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and "python" in p.name().lower()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False

    def _mark(self, store: RunStore, state: str, message: str) -> pb.RunStatus:
        status = store.read_status()
        status.state = state
        status.message = message
        status.phase = "idle"
        status.updated_at_ms = now_ms()
        store.write_status(status, pid=0)
        st = store.read_state()
        if st is not None:
            st["state"] = state
            store.write_state(st)
        store.append_event(pb.RunEvent(run_id=store.run_id, kind="status", ts_ms=now_ms(), message=message, status=status))
        return status

    def _recover_orphans(self) -> None:
        """Runs left `running`/`paused` by a dead process become `interrupted` (resumable)."""
        for d in sorted(self.runs_dir.iterdir()) if self.runs_dir.exists() else []:
            if not d.is_dir():
                continue
            store = RunStore(d)
            if not store.exists():
                continue
            raw = store.read_status_raw()
            state = raw.get("status", {}).get("state", "")
            if state in ACTIVE_STATES and not self._pid_alive(raw):
                self._mark(store, "interrupted", "interrupted: the run process was not running at service start")
            self._sync_champions(store)

    def _sync_champions(self, store: RunStore) -> None:
        st = store.read_state()
        if not st:
            return
        run_name = st.get("config", {}).get("run_name", store.run_id)
        champ = st.get("champion", {})
        if champ and not champ.get("is_seed") and champ.get("checkpoint"):
            try:
                register_champion(self.registry, store, champ, store.abs(champ["checkpoint"]), run_name)
            except Exception as exc:  # noqa: BLE001
                log.warning("champion registration for %s failed: %s", store.run_id, exc)

    def _active_run(self) -> str | None:
        with self._lock:
            for rid, p in list(self._active.items()):
                if p.is_alive():
                    return rid
            return None

    def _spawn(self, store: RunStore) -> None:
        proc = self._ctx.Process(target=child_main, args=(str(store.dir), _settings_kwargs(self.settings)),
                                 name=f"evolution-{store.run_id}", daemon=False)
        proc.start()
        with self._lock:
            self._active[store.run_id] = proc
        t = threading.Thread(target=self._watch, args=(store, proc), daemon=True, name=f"watch-{store.run_id}")
        self._watchers[store.run_id] = t
        t.start()

    def _watch(self, store: RunStore, proc: mp.process.BaseProcess) -> None:
        offset = store.events_size()
        while not self._shutdown.is_set():
            events, offset = store.read_events(offset)
            if any(e.kind == "champion_changed" for e in events):
                self._sync_champions(store)
            if not proc.is_alive():
                proc.join(timeout=1)
                events, offset = store.read_events(offset)
                self._sync_champions(store)
                raw = store.read_status_raw()
                state = raw.get("status", {}).get("state", "")
                if state in ACTIVE_STATES:
                    code = proc.exitcode
                    self._mark(store, "interrupted", f"interrupted: run process exited unexpectedly (exit code {code})")
                with self._lock:
                    if self._active.get(store.run_id) is proc:
                        del self._active[store.run_id]
                return
            time.sleep(0.5)

    def _status(self, store: RunStore) -> pb.RunStatus:
        status = store.read_status()
        if not status.HasField("config"):
            st = store.read_state() or {}
            if "config" in st:
                status.config.CopyFrom(dict_to_msg(st["config"], pb.EvolutionConfig()))
        return status

    # ── public API ───────────────────────────────────────────────────────────
    def default_config(self) -> pb.EvolutionConfig:
        cfg = default_config()
        try:
            cfg.seed_model_id = self.registry.default_id()
            cfg.architecture = self.registry.get(None).architecture
        except KeyError:
            pass
        return cfg

    def start(self, config: pb.EvolutionConfig) -> pb.RunStatus:
        with self._lock:
            active = self._active_run()
            if active:
                raise RuntimeError(f"run {active} is already active; stop or pause it first")
            seed_id, seed_path, arch = _resolve_seed(self.registry, config)
            cfg = normalize_config(config, arch, seed_id)
            store = create_run(self.settings, cfg, seed_path, _new_run_id(), self.options)
            self._spawn(store)
            return self._status(store)

    def pause(self, run_id: str) -> pb.RunStatus:
        store = self._store(run_id)
        with self._lock:
            proc = self._active.get(run_id)
            if proc is None or not proc.is_alive():
                return self._status(store)
            store.write_control(pause=True)
        return self._wait_state(store, {"paused"} | TERMINAL_STATES, timeout=3.0)

    def resume(self, run_id: str) -> pb.RunStatus:
        store = self._store(run_id)
        with self._lock:
            proc = self._active.get(run_id)
            if proc is not None and proc.is_alive():
                if self._status(store).state not in TERMINAL_STATES:
                    store.write_control(pause=False, stop=False)
                    return self._wait_state(store, {"running"} | TERMINAL_STATES, timeout=3.0)
                proc.join(timeout=60)  # a stopped child that is still exiting: let it finish first
                if proc.is_alive():
                    raise RuntimeError(f"run {run_id} is still shutting down; retry shortly")
            active = self._active_run()
            if active and active != run_id:
                raise RuntimeError(f"run {active} is already active; stop or pause it first")
            st = store.read_state() or {}
            if st.get("state") == "completed":
                raise ValueError(f"run {run_id} already completed")
            store.write_control(pause=False, stop=False)
            status = self._status(store)
            status.state = "pending"
            status.message = "resuming from the last checkpoint"
            store.write_status(status, pid=0)
            self._spawn(store)
            return self._status(store)

    def stop(self, run_id: str) -> pb.RunStatus:
        store = self._store(run_id)
        with self._lock:
            proc = self._active.get(run_id)
            if proc is None or not proc.is_alive():
                return self._status(store)
            store.write_control(stop=True)
            status = self._status(store)
            if status.state in ACTIVE_STATES:
                status.state = "stopping"
                status.message = "stop requested"
                # the child overwrites status.json; this is only a hint until it does
        return status

    def save(self, run_id: str) -> pb.RunStatus:
        store = self._store(run_id)
        with self._lock:
            proc = self._active.get(run_id)
            if proc is not None and proc.is_alive():
                seq = int(store.read_control().get("save_seq", 0)) + 1
                store.write_control(save_seq=seq)
        return self._status(store)

    def status(self, run_id: str) -> pb.RunStatus:
        return self._status(self._store(run_id))

    def detail(self, run_id: str) -> pb.RunDetail:
        store = self._store(run_id)
        st = store.read_state() or {}
        d = pb.RunDetail(status=self._status(store))
        prefix = str(store.dir.as_posix()) + "/"
        members = [Member.from_dict(v) for v in st.get("members", {}).values()]
        members.sort(key=lambda m: (m.generation, m.member_id))
        champ_id = st.get("champion", {}).get("member_id", "")
        for m in members:
            m.is_champion = m.member_id == champ_id or m.is_champion
            d.members.append(m.to_pb(prefix))
        for g in st.get("generations", []):
            d.generations.append(dict_to_msg(g, pb.GenerationSummary()))
        for ev in st.get("mutations", []):
            d.mutations.append(dict_to_msg(ev, pb.MutationEvent()))
        for pr in st.get("latest_pairings", []):
            d.latest_pairings.append(dict_to_msg(pr, pb.PairwiseResult()))
        for c in st.get("checkpoints", []):
            d.checkpoints.append(dict_to_msg(c, pb.CheckpointRecord()))
        d.champion_history.extend(st.get("champion_history", []))
        d.hardware.CopyFrom(self.hardware())
        return d

    def list_runs(self) -> pb.ListRunsResponse:
        out = pb.ListRunsResponse()
        stores = [RunStore(d) for d in self.runs_dir.iterdir() if d.is_dir()] if self.runs_dir.exists() else []
        statuses = [self._status(s) for s in stores if s.exists()]
        statuses.sort(key=lambda s: s.started_at_ms, reverse=True)
        out.runs.extend(statuses)
        return out

    def events(self, run_id: str, is_active: Callable[[], bool]) -> Iterator[pb.RunEvent]:
        store = self._store(run_id)
        offset = store.events_size()
        status = self._status(store)
        yield pb.RunEvent(run_id=run_id, kind="status", ts_ms=now_ms(), message=status.message, status=status)
        idle_terminal = 0
        while is_active() and not self._shutdown.is_set():
            events, offset = store.read_events(offset)
            for ev in events:
                yield ev
            st = store.read_status_raw().get("status", {}).get("state", "")
            proc = self._active.get(run_id)
            alive = proc is not None and proc.is_alive()
            if st in TERMINAL_STATES and not alive:
                idle_terminal += 1
                if idle_terminal >= 2:  # drain once more, then end the stream
                    events, offset = store.read_events(offset)
                    for ev in events:
                        yield ev
                    return
            time.sleep(0.25)

    def hardware(self) -> pb.HardwareStats:
        vm = psutil.virtual_memory()
        rss = self._proc.memory_info().rss
        pos = games = 0.0
        threads = torch.get_num_threads()
        device = str(resolve_device(self.settings.device))
        accel = accelerator_memory_mb(torch.device(device)) if device != "cpu" else 0.0
        active = self._active_run()
        if active:
            try:
                raw = self._store(active).read_status_raw()
                tp = raw.get("throughput", {})
                pos, games = float(tp.get("positions_per_sec", 0.0)), float(tp.get("games_per_sec", 0.0))
                threads = int(raw.get("torch_threads", threads))
                device = raw.get("device", device)
                pid = int(raw.get("pid", 0) or 0)
                if pid:
                    rss += psutil.Process(pid).memory_info().rss
            except (KeyError, psutil.Error, ValueError):
                pass
        return pb.HardwareStats(
            device=device, cpu_percent=psutil.cpu_percent(interval=None), memory_used_mb=(vm.total - vm.available) / 2**20,
            memory_total_mb=vm.total / 2**20, process_rss_mb=rss / 2**20, torch_threads=threads,
            accelerator_memory_mb=accel, positions_per_sec=pos, games_per_sec=games, cpu_count=os.cpu_count() or 0,
        )

    def _wait_state(self, store: RunStore, states: set[str], timeout: float) -> pb.RunStatus:
        end = time.time() + timeout
        while time.time() < end:
            s = self._status(store)
            if s.state in states:
                return s
            time.sleep(0.1)
        return self._status(store)

    def shutdown(self) -> None:
        """Stop active children at their next checkpoint boundary; they stay resumable."""
        self._shutdown.set()
        with self._lock:
            procs = dict(self._active)
        for rid, proc in procs.items():
            if proc.is_alive():
                try:
                    RunStore(self.runs_dir / rid).write_control(stop=True)
                except OSError:
                    pass
        deadline = time.time() + 20
        for rid, proc in procs.items():
            proc.join(timeout=max(0.1, deadline - time.time()))
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
                store = RunStore(self.runs_dir / rid)
                self._mark(store, "interrupted", "interrupted: service shutdown")
            else:
                self._sync_champions(RunStore(self.runs_dir / rid))
        with self._lock:
            self._active.clear()


def run_evolution_blocking(config: pb.EvolutionConfig, settings: Settings | None = None,
                           options: RunOptions | None = None, run_id: str | None = None,
                           resume: bool = False) -> pb.RunStatus:
    """Run (or resume, with `resume=True` and `run_id`) an evolution run in this process (CLI)."""
    settings = settings or get_settings()
    registry = ModelRegistry(settings.models_dir)
    if resume:
        if not run_id:
            raise ValueError("resume requires run_id")
        store = RunStore(settings.runs_dir / run_id)
        if not store.exists():
            raise KeyError(f"unknown run_id: {run_id!r}")
    else:
        seed_id, seed_path, arch = _resolve_seed(registry, config)
        cfg = normalize_config(config, arch, seed_id)
        store = create_run(settings, cfg, seed_path, run_id or _new_run_id(), options)
    state = store.read_state() or {}
    configure_process_threads(settings, RunOptions.from_dict(state.get("options")))
    store.write_control(pause=False, stop=False)
    run_name = state.get("config", {}).get("run_name", store.run_id)

    def on_champion(champion: dict, ckpt: Path) -> None:
        register_champion(registry, store, champion, ckpt, run_name)

    ctrl = EvolutionController(store, settings, on_champion=on_champion)
    return ctrl.run()
