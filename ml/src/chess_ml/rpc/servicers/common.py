"""Shared servicer plumbing: service context, exception -> gRPC status mapping, request helpers."""

from __future__ import annotations

import functools
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess
import grpc
import psutil
import torch

from chess_ml.config import Settings
from chess_ml.core.device import accelerator_memory_mb
from chess_ml.rpc.generated import ml_service_pb2 as pb

log = logging.getLogger("chess_ml.rpc")

# Python exception -> gRPC status code. ValueError: bad input; KeyError: unknown id; RuntimeError: valid
# request that conflicts with current state (e.g. a run is already active).
_STATUS = (
    (KeyError, grpc.StatusCode.NOT_FOUND),
    (ValueError, grpc.StatusCode.INVALID_ARGUMENT),
    (TimeoutError, grpc.StatusCode.DEADLINE_EXCEEDED),
    (NotImplementedError, grpc.StatusCode.UNIMPLEMENTED),
    (ImportError, grpc.StatusCode.UNAVAILABLE),
    (RuntimeError, grpc.StatusCode.FAILED_PRECONDITION),
)


class ServiceUnavailable(Exception):
    """A dependency of the RPC (e.g. the evolution module) is not available."""


def _message(exc: BaseException) -> str:
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])
    return str(exc) or type(exc).__name__


def map_exception(exc: BaseException) -> tuple[grpc.StatusCode, str]:
    if isinstance(exc, ServiceUnavailable):
        return grpc.StatusCode.UNAVAILABLE, _message(exc)
    for etype, code in _STATUS:
        if isinstance(exc, etype):
            return code, _message(exc)
    return grpc.StatusCode.INTERNAL, f"{type(exc).__name__}: {exc}"


def rpc_method(fn):
    """Unary RPC wrapper: logs, times, and converts exceptions to proper gRPC status codes."""

    @functools.wraps(fn)
    def wrapper(self, request, context):
        t0 = time.perf_counter()
        try:
            return fn(self, request, context)
        except Exception as exc:  # noqa: BLE001
            code, msg = map_exception(exc)
            if code == grpc.StatusCode.INTERNAL:
                log.exception("%s failed", fn.__name__)
            else:
                log.info("%s -> %s: %s", fn.__name__, code.name, msg)
            context.abort(code, msg)
        finally:
            dt = (time.perf_counter() - t0) * 1000
            if dt > 2000:
                log.warning("%s took %.0f ms", fn.__name__, dt)

    return wrapper


def stream_method(fn):
    """Server-streaming wrapper with the same status mapping (errors may surface on the first item)."""

    @functools.wraps(fn)
    def wrapper(self, request, context):
        try:
            yield from fn(self, request, context)
        except Exception as exc:  # noqa: BLE001
            code, msg = map_exception(exc)
            if code == grpc.StatusCode.INTERNAL:
                log.exception("%s failed", fn.__name__)
            context.abort(code, msg)

    return wrapper


def board_from_request(fen: str, start_fen: str = "", uci_history=()) -> chess.Board:
    """Build the position; with a consistent move history the board carries the stack (repetitions)."""
    if not fen:
        raise ValueError("fen is required")
    try:
        target = chess.Board(fen)
    except ValueError as exc:
        raise ValueError(f"invalid FEN: {exc}") from exc
    if not target.is_valid():
        raise ValueError(f"illegal position: {target.status()!r}")
    history = list(uci_history)
    if not history:
        return target
    try:
        board = chess.Board(start_fen) if start_fen else chess.Board()
        for uci in history:
            mv = chess.Move.from_uci(uci)
            if not board.is_legal(mv):
                raise ValueError(f"illegal move in uci_history: {uci}")
            board.push(mv)
    except ValueError as exc:
        log.warning("ignoring inconsistent uci_history (%s); using fen only", exc)
        return target
    if board.fen().split()[:4] != target.fen().split()[:4]:
        log.warning("uci_history does not lead to fen; using fen only")
        return target
    return board


def wdl_pb(wdl) -> pb.WdlEval:
    w, d, l = (float(x) for x in wdl)
    return pb.WdlEval(win=w, draw=d, loss=l, expected_score=w + 0.5 * d)


def local_hardware_stats(device: torch.device, positions_per_sec: float = 0.0) -> pb.HardwareStats:
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    return pb.HardwareStats(
        device=device.type, cpu_percent=float(psutil.cpu_percent(interval=None)),
        memory_used_mb=float(vm.used / 2**20), memory_total_mb=float(vm.total / 2**20),
        process_rss_mb=float(proc.memory_info().rss / 2**20), torch_threads=int(torch.get_num_threads()),
        accelerator_memory_mb=float(accelerator_memory_mb(device)), positions_per_sec=float(positions_per_sec),
        games_per_sec=0.0, cpu_count=int(psutil.cpu_count() or 0),
    )


@dataclass
class ServiceContext:
    settings: Settings
    registry: Any
    engine: Any
    selector: Any
    calibrator: Any
    jobs: Any
    evolution_factory: Any = None
    _evolution: Any = field(default=None, repr=False)
    _evo_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _evo_error: str = ""

    def evolution(self):
        """Lazily construct the EvolutionManager; raises ServiceUnavailable when it cannot be imported."""
        if self._evolution is not None:
            return self._evolution
        with self._evo_lock:
            if self._evolution is None:
                try:
                    if self.evolution_factory is not None:
                        self._evolution = self.evolution_factory(self.settings, self.registry)
                    else:
                        from chess_ml.evolution.manager import EvolutionManager

                        self._evolution = EvolutionManager(self.settings, self.registry)
                except ImportError as exc:
                    self._evo_error = str(exc)
                    raise ServiceUnavailable(f"evolution module unavailable: {exc}") from exc
        return self._evolution

    def stockfish_available(self) -> bool:
        p = self.settings.stockfish_path
        return bool(p) and Path(p).is_file()

    def shutdown(self) -> None:
        if self._evolution is not None:
            try:
                self._evolution.shutdown()
            except Exception:  # noqa: BLE001
                log.exception("evolution manager shutdown failed")
        if self.jobs is not None:
            self.jobs.shutdown()
        if self.engine is not None:
            self.engine.close()
