"""Thread-safe pool of Stockfish processes (python-chess `SimpleEngine`).

Stockfish is used for analysis metrics (ACPL, blunders) and as a fixed benchmark opponent. It is
never used to choose moves for the networks being trained. Every entry point degrades gracefully:
when the binary is missing or fails to start, `available` is False and callers skip the work.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

import chess.engine

log = logging.getLogger(__name__)
T = TypeVar("T")
R = TypeVar("R")


def stockfish_available(path: str | None) -> bool:
    return bool(path) and Path(path).is_file()


class EnginePool:
    def __init__(self, path: str | None, size: int = 2, options: dict[str, Any] | None = None,
                 threads_per_engine: int = 1, hash_mb: int = 16):
        self.path = path
        self.size = max(1, int(size))
        self.options = {"Threads": threads_per_engine, "Hash": hash_mb, **(options or {})}
        self._engines: list[chess.engine.SimpleEngine] = []
        self._free: queue.Queue[chess.engine.SimpleEngine] = queue.Queue()
        self._lock = threading.Lock()
        self._started = False
        self._failed = not stockfish_available(path)
        self._executor: ThreadPoolExecutor | None = None

    @property
    def available(self) -> bool:
        if self._failed:
            return False
        try:
            self._ensure_started()
        except Exception:  # noqa: BLE001 - any engine start failure means "not available"
            return False
        return not self._failed

    def _ensure_started(self) -> None:
        if self._started or self._failed:
            return
        with self._lock:
            if self._started or self._failed:
                return
            try:
                for _ in range(self.size):
                    eng = chess.engine.SimpleEngine.popen_uci(self.path)
                    supported = {k: v for k, v in self.options.items() if k in eng.options}
                    if supported:
                        eng.configure(supported)
                    self._engines.append(eng)
                    self._free.put(eng)
                self._executor = ThreadPoolExecutor(max_workers=self.size, thread_name_prefix="stockfish")
                self._started = True
            except Exception as exc:  # noqa: BLE001
                log.warning("Stockfish unavailable (%s): %s", self.path, exc)
                self._failed = True
                self._close_engines()

    @contextmanager
    def engine(self):
        self._ensure_started()
        if self._failed:
            raise RuntimeError("Stockfish is not available")
        eng = self._free.get()
        try:
            yield eng
        finally:
            self._free.put(eng)

    def map(self, fn: Callable[[chess.engine.SimpleEngine, T], R], items: Iterable[T]) -> list[R]:
        """Apply fn(engine, item) to all items in parallel across the pool (order preserved)."""
        items = list(items)
        if not items:
            return []
        self._ensure_started()
        if self._failed or self._executor is None:
            raise RuntimeError("Stockfish is not available")

        def run(item: T) -> R:
            with self.engine() as eng:
                return fn(eng, item)

        if len(items) == 1:
            return [run(items[0])]
        return list(self._executor.map(run, items))

    def _close_engines(self) -> None:
        for eng in self._engines:
            try:
                eng.quit()
            except Exception:  # noqa: BLE001
                try:
                    eng.close()
                except Exception:  # noqa: BLE001
                    pass
        self._engines.clear()
        self._free = queue.Queue()

    def close(self) -> None:
        with self._lock:
            self._close_engines()
            if self._executor is not None:
                self._executor.shutdown(wait=False)
                self._executor = None
            self._started = False

    def __enter__(self) -> "EnginePool":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:  # best effort
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
