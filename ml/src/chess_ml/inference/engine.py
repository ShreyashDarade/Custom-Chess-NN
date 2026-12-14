"""Cached, micro-batched inference engine shared by every gRPC request.

* **Model LRU** - up to ``max_models`` loaded networks keyed by model_id, on the resolved device
  (optionally dynamic-INT8-quantised on CPU: ``Settings.quantize_cpu_inference``).
* **Position cache** - LRU of ``(model_id, position key, Conditioning) -> PositionEval``. The position key
  is the full FEN (incl. halfmove clock and move number) plus the repetition flag: the encoder consumes
  the halfmove clock (plane 18), the ply (context features 15/21/22) and repetitions (plane 12), so
  dropping them would make cached answers differ from fresh ones and break seeded determinism.
* **Dynamic micro-batcher** - a background thread merges forward passes of concurrent requests
  (``batch_window_ms`` / ``max_batch_size``). Encoding and post-processing run in the calling threads;
  only the forward pass is serialised. When a single caller is active the window is skipped, so an
  idle server pays no batching latency.
* ``batch_eval_fn(model_id, cond)`` adapts the engine to ``search.mcts.BatchEvalFn``.
"""

from __future__ import annotations

import copy
import logging
import math
import queue
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field

import chess
import numpy as np
import torch
import torch.nn as nn

from chess_ml.config import Settings, get_settings
from chess_ml.core.device import resolve_device
from chess_ml.core.move_encoding import move_to_index
from chess_ml.inference.model_registry import ModelRecord, ModelRegistry
from chess_ml.nn.checkpoint import load_checkpoint
from chess_ml.nn.evaluator import Conditioning, NetworkEvaluator, PositionEval, encode_batch
from chess_ml.search.mcts import BatchEvalFn

log = logging.getLogger(__name__)

_RAW_KEYS = ("policy_logits", "value_logits", "elo_pred", "time_mu", "time_log_sigma")


@dataclass
class LoadedModel:
    model_id: str
    record: ModelRecord
    evaluator: NetworkEvaluator
    quantized: bool
    loaded_at: float = field(default_factory=time.time)


def quantize_dynamic_int8(model: nn.Module) -> nn.Module:
    """Dynamic INT8 quantisation of every nn.Linear (CPU only)."""
    q = copy.deepcopy(model).cpu().eval()
    return torch.ao.quantization.quantize_dynamic(q, {nn.Linear}, dtype=torch.qint8)


def raw_to_eval(board: chess.Board, raw: dict[str, np.ndarray], i: int) -> PositionEval:
    """Identical post-processing to ``NetworkEvaluator.evaluate`` for row ``i`` of a raw forward output."""
    moves = list(board.legal_moves)
    wdl_logits = raw["value_logits"][i]
    wdl = np.exp(wdl_logits - wdl_logits.max())
    wdl = (wdl / wdl.sum()).astype(np.float32)
    if moves:
        idx = np.fromiter((move_to_index(m, board.turn) for m in moves), dtype=np.int64, count=len(moves))
        logits = raw["policy_logits"][i][idx].astype(np.float32)
        p = np.exp(logits - logits.max())
        priors = (p / p.sum()).astype(np.float32)
    else:
        logits = np.zeros(0, dtype=np.float32)
        priors = np.zeros(0, dtype=np.float32)
    think = float(math.expm1(float(np.clip(raw["time_mu"][i], 0.0, 6.0))))
    elo = float(raw["elo_pred"][i]) * 2000.0 + 400.0
    return PositionEval(moves, priors, logits, wdl, think, elo)


def position_key(board: chess.Board) -> tuple[str, bool]:
    return board.fen(), board.is_repetition(2)


@dataclass
class _Request:
    model: LoadedModel
    planes: np.ndarray
    ctx: np.ndarray
    styles: np.ndarray
    future: Future


class MicroBatcher:
    """Merges concurrent forward requests into shared batches on one background thread."""

    def __init__(self, window_ms: float = 2.0, max_batch: int = 64, max_queue: int = 4096, on_forward=None):
        self.window = max(0.0, window_ms) / 1000.0
        self.max_batch = max(1, max_batch)
        self.q: queue.Queue[_Request] = queue.Queue(maxsize=max_queue)
        self.on_forward = on_forward or (lambda n, dt: None)
        self._stop = threading.Event()
        self._active_callers = 0
        self._callers_lock = threading.Lock()
        self.batches = 0
        self.items = 0
        self._thread = threading.Thread(target=self._loop, name="micro-batcher", daemon=True)
        self._thread.start()

    def caller_enter(self) -> None:
        with self._callers_lock:
            self._active_callers += 1

    def caller_exit(self) -> None:
        with self._callers_lock:
            self._active_callers -= 1

    def submit(self, model: LoadedModel, planes: np.ndarray, ctx: np.ndarray, styles: np.ndarray,
               timeout: float = 30.0) -> Future:
        fut: Future = Future()
        try:
            self.q.put(_Request(model, planes, ctx, styles, fut), timeout=timeout)
        except queue.Full as exc:
            raise RuntimeError("inference queue full (backpressure)") from exc
        return fut

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                first = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            items = [first]
            n = len(first.planes)
            if self._active_callers > 1 and self.window > 0:
                deadline = time.perf_counter() + self.window
                while n < self.max_batch:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    try:
                        it = self.q.get(timeout=remaining)
                    except queue.Empty:
                        break
                    items.append(it)
                    n += len(it.planes)
            # drain anything already queued without waiting (cheap extra batching)
            while n < self.max_batch:
                try:
                    it = self.q.get_nowait()
                except queue.Empty:
                    break
                items.append(it)
                n += len(it.planes)
            self._run(items)

    def _run(self, items: list[_Request]) -> None:
        groups: dict[int, list[_Request]] = {}
        for it in items:
            groups.setdefault(id(it.model), []).append(it)
        for reqs in groups.values():
            model = reqs[0].model
            try:
                planes = np.concatenate([r.planes for r in reqs]) if len(reqs) > 1 else reqs[0].planes
                ctx = np.concatenate([r.ctx for r in reqs]) if len(reqs) > 1 else reqs[0].ctx
                styles = np.concatenate([r.styles for r in reqs]) if len(reqs) > 1 else reqs[0].styles
                t0 = time.perf_counter()
                raw = model.evaluator.forward_raw(planes, ctx, styles)
                self.on_forward(len(planes), time.perf_counter() - t0)
                self.batches += 1
                self.items += len(planes)
                off = 0
                for r in reqs:
                    k = len(r.planes)
                    r.future.set_result({key: raw[key][off:off + k] for key in _RAW_KEYS})
                    off += k
            except Exception as exc:  # propagate to every waiting caller
                for r in reqs:
                    if not r.future.done():
                        r.future.set_exception(exc)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


class InferenceEngine:
    def __init__(self, settings: Settings | None = None, registry: ModelRegistry | None = None, max_models: int = 4,
                 quantize: bool | None = None, use_batcher: bool = True, cache_size: int | None = None,
                 device: str | None = None):
        self.settings = settings or get_settings()
        self.registry = registry or ModelRegistry(self.settings.models_dir)
        self.device = resolve_device(device or self.settings.device)
        self.quantize = (self.settings.quantize_cpu_inference if quantize is None else quantize) and self.device.type == "cpu"
        self.max_models = max_models
        self.cache_size = self.settings.inference_cache_size if cache_size is None else cache_size
        self._models: OrderedDict[str, LoadedModel] = OrderedDict()
        self._models_lock = threading.RLock()
        self._load_locks: dict[str, threading.Lock] = {}
        self._cache: OrderedDict[tuple, PositionEval] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._direct_lock = threading.Lock()
        self.cache_hits = 0
        self.cache_misses = 0
        self._throughput: deque[tuple[float, int]] = deque(maxlen=4096)
        self._tp_lock = threading.Lock()
        self.batcher = MicroBatcher(self.settings.batch_window_ms, self.settings.max_batch_size,
                                    on_forward=self._record_forward) if use_batcher else None

    # ── models ─────────────────────────────────────────────────────────────
    def resolve_model_id(self, model_id: str | None) -> str:
        return self.registry.get(model_id or None).model_id

    def get_model(self, model_id: str | None = None) -> LoadedModel:
        rec = self.registry.get(model_id or None)
        mid = rec.model_id
        with self._models_lock:
            lm = self._models.get(mid)
            if lm is not None:
                self._models.move_to_end(mid)
                return lm
            lock = self._load_locks.setdefault(mid, threading.Lock())
        with lock:  # load outside the global lock so other models keep serving
            with self._models_lock:
                if mid in self._models:
                    return self._models[mid]
            loaded = load_checkpoint(self.registry.resolve_path(rec), device="cpu" if self.quantize else self.device)
            model = loaded.model
            if self.quantize:
                model = quantize_dynamic_int8(model)
            dev = torch.device("cpu") if self.quantize else self.device
            lm = LoadedModel(mid, rec, NetworkEvaluator(model, dev, max_batch=256), self.quantize)
            with self._models_lock:
                self._models[mid] = lm
                while len(self._models) > self.max_models:
                    evicted, _ = self._models.popitem(last=False)
                    self._drop_cache_for(evicted)
            log.info("loaded model %s (%s, quantized=%s) on %s", mid, rec.architecture, self.quantize, dev)
            return lm

    def loaded_model_ids(self) -> list[str]:
        with self._models_lock:
            return list(self._models)

    def _drop_cache_for(self, model_id: str) -> None:
        with self._cache_lock:
            for k in [k for k in self._cache if k[0] == model_id]:
                del self._cache[k]

    # ── evaluation ─────────────────────────────────────────────────────────
    def _record_forward(self, n: int, dt: float) -> None:
        with self._tp_lock:
            self._throughput.append((time.time(), n))

    def forward(self, lm: LoadedModel, planes: np.ndarray, ctx: np.ndarray, styles: np.ndarray) -> dict[str, np.ndarray]:
        if self.batcher is not None:
            return self.batcher.submit(lm, planes, ctx, styles).result(timeout=120.0)
        with self._direct_lock:
            t0 = time.perf_counter()
            raw = lm.evaluator.forward_raw(planes, ctx, styles)
            self._record_forward(len(planes), time.perf_counter() - t0)
            return raw

    def evaluate(self, boards: Sequence[chess.Board], conds: Sequence[Conditioning] | Conditioning,
                 model_id: str | None = None, use_cache: bool = True) -> list[PositionEval]:
        if not boards:
            return []
        lm = self.get_model(model_id)
        if isinstance(conds, Conditioning):
            conds = [conds] * len(boards)
        results: list[PositionEval | None] = [None] * len(boards)
        keys: list[tuple | None] = [None] * len(boards)
        miss: list[int] = []
        if use_cache and self.cache_size > 0:
            with self._cache_lock:
                for i, (b, c) in enumerate(zip(boards, conds)):
                    k = (lm.model_id, position_key(b), c)
                    keys[i] = k
                    hit = self._cache.get(k)
                    if hit is not None:
                        self._cache.move_to_end(k)
                        results[i] = hit
                        self.cache_hits += 1
                    else:
                        miss.append(i)
                        self.cache_misses += 1
        else:
            miss = list(range(len(boards)))
        if miss:
            mb = [boards[i] for i in miss]
            planes, ctx, styles = encode_batch(mb, [conds[i] for i in miss])
            if self.batcher is not None:
                self.batcher.caller_enter()
            try:
                raw = self.forward(lm, planes, ctx, styles)
            finally:
                if self.batcher is not None:
                    self.batcher.caller_exit()
            fresh = [raw_to_eval(b, raw, j) for j, b in enumerate(mb)]
            for j, i in enumerate(miss):
                results[i] = fresh[j]
            if use_cache and self.cache_size > 0:
                with self._cache_lock:
                    for j, i in enumerate(miss):
                        self._cache[keys[i]] = fresh[j]
                    while len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
        return results  # type: ignore[return-value]

    def evaluate_one(self, board: chess.Board, cond: Conditioning, model_id: str | None = None) -> PositionEval:
        return self.evaluate([board], [cond], model_id)[0]

    def batch_eval_fn(self, model_id: str | None, cond: Conditioning) -> BatchEvalFn:
        mid = self.resolve_model_id(model_id)
        return lambda boards: self.evaluate(list(boards), cond, mid)

    # ── stats ──────────────────────────────────────────────────────────────
    def positions_per_sec(self, window_sec: float = 10.0) -> float:
        now = time.time()
        with self._tp_lock:
            pts = [(t, n) for t, n in self._throughput if now - t <= window_sec]
        if not pts:
            return 0.0
        span = max(1.0, now - pts[0][0]) if len(pts) > 1 else window_sec
        return sum(n for _, n in pts) / span

    def stats(self) -> dict[str, float]:
        total = self.cache_hits + self.cache_misses
        b = self.batcher
        return {
            "positions_per_sec": round(self.positions_per_sec(), 2),
            "cache_entries": len(self._cache),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": round(self.cache_hits / total, 4) if total else 0.0,
            "batches": b.batches if b else 0,
            "mean_batch_size": round(b.items / b.batches, 2) if b and b.batches else 0.0,
            "loaded_models": len(self._models),
        }

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()
        self.cache_hits = self.cache_misses = 0

    def close(self) -> None:
        if self.batcher is not None:
            self.batcher.close()
