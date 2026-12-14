"""Inference benchmarks: raw forward latency/throughput (fp32 vs dynamic INT8 on CPU, MPS/CUDA when present),
end-to-end evaluate cost, process memory, position-cache effect, micro-batcher throughput under concurrent
clients and per-tier SelectMove latency. Results -> ``artifacts/benchmarks/inference_<ts>.json`` and the
"Inference" section of ``docs/BENCHMARKS.md``."""

from __future__ import annotations

import gc
import json
import os
import platform
import statistics
import threading
import time
from pathlib import Path

import chess
import numpy as np
import psutil
import torch

from chess_ml.config import REPO_ROOT, get_settings
from chess_ml.core.device import mps_available
from chess_ml.nn.evaluator import Conditioning, NetworkEvaluator, encode_batch


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 2**20


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def sample_positions(n: int = 512, seed: int = 0) -> list[chess.Board]:
    """Real human positions (every 3rd ply of the CC0 sample games), with move stacks."""
    from chess_ml.data.pgn_pipeline import PipelineConfig, iter_games

    s = get_settings()
    path = s.raw_dir / "lichess_cc0_human_sample.pgn"
    boards: list[chess.Board] = []
    if path.exists():
        cfg = PipelineConfig(input_paths=[str(path)], output_dir="", max_games=max(20, n // 20))
        for rec in iter_games(cfg.input_paths, cfg):
            b = chess.Board()
            for i, u in enumerate(rec.ucis):
                b.push_uci(u)
                if i % 3 == 0 and not b.is_game_over():
                    boards.append(b.copy())
            if len(boards) >= n:
                break
    rng = np.random.default_rng(seed)
    while len(boards) < n:  # fallback: random playouts
        b = chess.Board()
        for _ in range(int(rng.integers(4, 60))):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(moves[int(rng.integers(len(moves)))])
        if not b.is_game_over():
            boards.append(b)
    return boards[:n]


def bench_forward(evaluator: NetworkEvaluator, planes, ctx, styles, batch: int, iters: int) -> dict:
    bp, bc, bs = planes[:batch], ctx[:batch], styles[:batch]
    for _ in range(2):
        evaluator.forward_raw(bp, bc, bs)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        evaluator.forward_raw(bp, bc, bs)
        times.append((time.perf_counter() - t0) * 1000)
    p50 = statistics.median(times)
    return {"batch": batch, "ms_p50": round(p50, 3), "ms_p95": round(_pct(times, 0.95), 3),
            "positions_per_sec": round(batch / (p50 / 1000), 1)}


def bench_concurrency(engine, boards, cond, clients: int, seconds: float) -> dict:
    stop = time.perf_counter() + seconds
    lat: list[float] = []
    counts = [0] * clients
    lock = threading.Lock()

    def worker(k: int) -> None:
        i = k
        local = []
        while time.perf_counter() < stop:
            b = boards[i % len(boards)]
            t0 = time.perf_counter()
            engine.evaluate([b], [cond], use_cache=False)
            local.append((time.perf_counter() - t0) * 1000)
            counts[k] += 1
            i += clients
        with lock:
            lat.extend(local)

    b0 = engine.batcher.batches if engine.batcher else 0
    i0 = engine.batcher.items if engine.batcher else 0
    threads = [threading.Thread(target=worker, args=(k,)) for k in range(clients)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    el = time.perf_counter() - t0
    res = {"clients": clients, "positions_per_sec": round(sum(counts) / el, 1), "latency_ms_p50": round(_pct(lat, 0.5), 2),
           "latency_ms_p95": round(_pct(lat, 0.95), 2), "requests": sum(counts)}
    if engine.batcher:
        nb = engine.batcher.batches - b0
        res["mean_batch_size"] = round((engine.batcher.items - i0) / max(1, nb), 2)
    return res


def run_benchmarks(model_id: str | None = None, quick: bool = False, update_docs: bool = True, clients: int = 16,
                   out_dir: Path | None = None, threads: int | None = None) -> dict:
    from chess_ml.inference.engine import InferenceEngine, quantize_dynamic_int8
    from chess_ml.inference.model_registry import ModelRegistry
    from chess_ml.inference.move_selector import DEFAULT_TIER_POLICIES, MoveSelector

    from chess_ml.rpc.server import serving_threads

    s = get_settings()
    torch.set_num_threads(threads or serving_threads(s))  # measure what `chess-ml serve` runs with
    reg = ModelRegistry(s.models_dir)
    rec = reg.get(model_id)
    iters = 8 if quick else 30
    boards = sample_positions(256 if quick else 512)
    cond = Conditioning(elo=1500)
    t0 = time.perf_counter()
    planes, ctx, styles = encode_batch(boards, [cond] * len(boards))
    encode_us = (time.perf_counter() - t0) / len(boards) * 1e6
    rss0 = _rss_mb()
    loaded = reg.load_model(rec.model_id, device="cpu")
    rss_model = _rss_mb()
    results: dict = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "model_id": rec.model_id, "architecture": rec.architecture,
        "parameters": rec.parameters, "torch": torch.__version__, "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
        "system_cpu_percent_at_start": psutil.cpu_percent(interval=0.5),
        "encode_us_per_position": round(encode_us, 1), "rss_mb_before_model": round(rss0, 1),
        "rss_mb_after_model": round(rss_model, 1), "forward": {},
    }
    batches = [1, 16, 64, 256]
    fp32 = NetworkEvaluator(loaded.model, "cpu", max_batch=256)
    results["forward"]["cpu_fp32"] = [bench_forward(fp32, planes, ctx, styles, b, iters if b < 256 else max(3, iters // 3))
                                      for b in batches]
    # intra-op thread sweep (small batches are latency-bound; oversubscription hurts)
    default_threads = torch.get_num_threads()
    sweep = []
    for th in sorted({1, 2, 4, default_threads, os.cpu_count() or 1}):
        torch.set_num_threads(th)
        r1 = bench_forward(fp32, planes, ctx, styles, 1, iters)
        r64 = bench_forward(fp32, planes, ctx, styles, 64, max(3, iters // 2))
        sweep.append({"threads": th, "b1_ms_p50": r1["ms_p50"], "b64_ms_p50": r64["ms_p50"],
                      "b64_positions_per_sec": r64["positions_per_sec"]})
    torch.set_num_threads(default_threads)
    results["thread_sweep"] = sweep
    q = quantize_dynamic_int8(loaded.model)
    int8 = NetworkEvaluator(q, "cpu", max_batch=256)
    results["forward"]["cpu_int8"] = [bench_forward(int8, planes, ctx, styles, b, iters if b < 256 else max(3, iters // 3))
                                      for b in batches]
    # accuracy cost of INT8: policy agreement on the sample
    with torch.inference_mode():
        a = fp32.forward_raw(planes, ctx, styles)["policy_logits"].argmax(-1)
        b = int8.forward_raw(planes, ctx, styles)["policy_logits"].argmax(-1)
    results["int8_top1_agreement_with_fp32"] = round(float((a == b).mean()), 4)
    if mps_available() or torch.cuda.is_available():
        dev = "mps" if mps_available() else "cuda"
        acc = NetworkEvaluator(reg.load_model(rec.model_id, device=dev).model, dev, max_batch=256)
        results["forward"][f"{dev}_fp32"] = [bench_forward(acc, planes, ctx, styles, bb, iters) for bb in batches]
    del q, int8
    gc.collect()

    # end-to-end engine paths
    engine = InferenceEngine(s, reg, use_batcher=True, quantize=False)
    engine.get_model(rec.model_id)
    results["rss_mb_engine_loaded"] = round(_rss_mb(), 1)
    sub = boards[:64]
    engine.clear_cache()
    t0 = time.perf_counter()
    for bb in sub:
        engine.evaluate([bb], [cond], rec.model_id)
    cold = (time.perf_counter() - t0) / len(sub) * 1000
    t0 = time.perf_counter()
    for bb in sub:
        engine.evaluate([bb], [cond], rec.model_id)
    warm = (time.perf_counter() - t0) / len(sub) * 1000
    t0 = time.perf_counter()
    engine.evaluate(boards[64:128], [cond] * 64, rec.model_id, use_cache=False)
    e2e64 = (time.perf_counter() - t0) * 1000
    results["engine"] = {"evaluate_b1_cold_ms": round(cold, 3), "evaluate_b1_cached_ms": round(warm, 4),
                         "cache_speedup": round(cold / max(1e-9, warm), 1), "evaluate_b64_e2e_ms": round(e2e64, 2),
                         "evaluate_b64_e2e_positions_per_sec": round(64 / (e2e64 / 1000), 1)}

    # micro-batcher under concurrency vs. a direct (lock-serialised) engine
    secs = 3.0 if quick else 6.0
    direct = InferenceEngine(s, reg, use_batcher=False, quantize=False)
    direct.get_model(rec.model_id)
    results["concurrency"] = {
        "batched": [bench_concurrency(engine, boards, cond, c, secs) for c in (1, 4, clients)],
        "direct": [bench_concurrency(direct, boards, cond, c, secs) for c in (1, 4, clients)],
        "batch_window_ms": s.batch_window_ms, "max_batch_size": s.max_batch_size,
    }

    # SelectMove latency per tier (no cache reuse: distinct positions)
    sel = MoveSelector(engine)
    tiers = {}
    n_sel = 6 if quick else 15
    for tid, pol in DEFAULT_TIER_POLICIES.items():
        engine.clear_cache()
        lat = []
        for i in range(n_sel):
            bb = boards[200 + i * 7 % 250]
            t0 = time.perf_counter()
            sel.select(bb, profile_id=tid, model_id=rec.model_id, seed=i + 1)
            lat.append((time.perf_counter() - t0) * 1000)
        tiers[tid] = {"simulations": pol.simulations, "ms_p50": round(_pct(lat, 0.5), 1), "ms_p95": round(_pct(lat, 0.95), 1)}
    results["select_move"] = tiers
    results["system_cpu_percent_at_end"] = psutil.cpu_percent(interval=0.5)
    engine.close()
    direct.close()

    f32 = {r["batch"]: r for r in results["forward"]["cpu_fp32"]}
    i8 = {r["batch"]: r for r in results["forward"]["cpu_int8"]}
    results["summary"] = {
        "model_id": rec.model_id,
        "cpu_fp32_b1_ms": f32[1]["ms_p50"], "cpu_int8_b1_ms": i8[1]["ms_p50"],
        "cpu_fp32_b256_pos_s": f32[256]["positions_per_sec"], "cpu_int8_b256_pos_s": i8[256]["positions_per_sec"],
        "int8_helps": bool(i8[1]["ms_p50"] < 0.9 * f32[1]["ms_p50"] and i8[64]["positions_per_sec"] > 1.1 * f32[64]["positions_per_sec"]),
        "cache_speedup": results["engine"]["cache_speedup"],
        "batched_pos_s_at_clients": results["concurrency"]["batched"][-1]["positions_per_sec"],
        "direct_pos_s_at_clients": results["concurrency"]["direct"][-1]["positions_per_sec"],
        "select_move_p50_ms": {k: v["ms_p50"] for k, v in tiers.items()},
    }
    out_dir = out_dir or (s.artifacts_dir / "benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"inference_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    results["path"] = str(path)
    if update_docs:
        update_benchmarks_doc("inference", render_inference_markdown(results))
    return results


def render_inference_markdown(r: dict) -> str:
    lines = [
        f"Measured {r['timestamp']} on `{r['platform']}`, {r['cpu_count']} logical CPUs, torch {r['torch']} "
        f"({r['torch_threads']} intra-op threads = the serving default `min(4, cpus/2)`, override `CHESS_ML_TORCH_THREADS`). Model `{r['model_id']}` ({r['architecture']}, {r['parameters']:,} params). "
        f"System CPU load from other processes at start: {r['system_cpu_percent_at_start']:.0f}% "
        "(numbers on a shared/loaded machine are pessimistic). Raw JSON: `" +
        Path(r.get("path", "")).relative_to(REPO_ROOT).as_posix() + "` (regenerate with `chess-ml benchmark`).",
        "",
        "**Forward pass (pre-encoded tensors), p50:**",
        "",
        "| backend | batch | ms / batch (p50) | ms (p95) | positions/s |",
        "|---|---:|---:|---:|---:|",
    ]
    for backend, rows in r["forward"].items():
        for x in rows:
            lines.append(f"| {backend} | {x['batch']} | {x['ms_p50']} | {x['ms_p95']} | {x['positions_per_sec']} |")
    s = r["summary"]
    lines += [
        "",
        f"* Board+context encoding: **{r['encode_us_per_position']} µs/position** (python-chess; runs in the caller threads).",
        f"* Dynamic INT8 (`quantize_dynamic` on `nn.Linear`): top-1 agreement with fp32 {r['int8_top1_agreement_with_fp32']:.3f}; "
        f"helps: **{'yes' if s['int8_helps'] else 'no'}** -> `quantize_cpu_inference` "
        f"{'may be enabled' if s['int8_helps'] else 'stays off (default)'}. The conv policy/value heads and attention "
        "matmuls are not quantised by dynamic quantisation, so the Linear-only gain is small for this net.",
        f"* Memory (RSS): {r['rss_mb_before_model']} MB before the model, {r['rss_mb_after_model']} MB after loading, "
        f"{r['rss_mb_engine_loaded']} MB with the serving engine.",
        f"* Engine `evaluate` batch 1: cold {r['engine']['evaluate_b1_cold_ms']} ms, cached {r['engine']['evaluate_b1_cached_ms']} ms "
        f"(**{r['engine']['cache_speedup']}x** from the position cache); batch 64 end-to-end {r['engine']['evaluate_b64_e2e_ms']} ms "
        f"({r['engine']['evaluate_b64_e2e_positions_per_sec']} positions/s incl. encoding).",
        "",
        f"**Micro-batcher under concurrent single-position clients** (window {r['concurrency']['batch_window_ms']} ms, "
        f"max batch {r['concurrency']['max_batch_size']}):",
        "",
        "| clients | batched pos/s | mean batch | p50 ms | p95 ms | direct (no batcher) pos/s | direct p50 ms |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b, d in zip(r["concurrency"]["batched"], r["concurrency"]["direct"]):
        lines.append(f"| {b['clients']} | {b['positions_per_sec']} | {b.get('mean_batch_size', '-')} | {b['latency_ms_p50']} | "
                     f"{b['latency_ms_p95']} | {d['positions_per_sec']} | {d['latency_ms_p50']} |")
    lines += ["", "**Intra-op thread sweep (fp32 forward, p50):**", "", "| threads | batch 1 ms | batch 64 ms | batch 64 pos/s |",
              "|---:|---:|---:|---:|"]
    for x in r.get("thread_sweep", []):
        lines.append(f"| {x['threads']} | {x['b1_ms_p50']} | {x['b64_ms_p50']} | {x['b64_positions_per_sec']} |")
    lines += ["", "**SelectMove latency by tier** (engine in-process, distinct positions, cold cache):", "",
              "| tier | simulations | p50 ms | p95 ms |", "|---|---:|---:|---:|"]
    for tid, x in r["select_move"].items():
        lines.append(f"| {tid} | {x['simulations']} | {x['ms_p50']} | {x['ms_p95']} |")
    lines += [
        "",
        "Notes: SelectMove here uses explicit seeds, so it always runs the full simulation budget. Unseeded requests "
        "(`seed = 0`, the normal live-game case) also get a latency guard (`MoveSelector.search_budget_ms`, 1.5 s): the "
        "simulation count is capped (floor 16) from a running ms-per-simulation estimate, so an overloaded host plays "
        "shallower search rather than missing the move-latency target. With one client the batcher adds no window "
        "(it only waits when more than one caller is in flight); with concurrent clients it merges their forward "
        "passes, which is where the throughput gain over a lock-serialised engine comes from. Small-batch latency "
        "is very sensitive to oversubscribed cores, which is why serving pins a few intra-op threads.",
    ]
    return "\n".join(lines)


def update_benchmarks_doc(section: str, body: str, path: Path | None = None) -> Path:
    """Replace the content between ``<!-- {section}:start -->`` / ``<!-- {section}:end -->`` markers."""
    path = path or (REPO_ROOT / "docs" / "BENCHMARKS.md")
    titles = {"track-a": "Track A: human-move imitation", "inference": "Inference"}
    start, end = f"<!-- {section}:start -->", f"<!-- {section}:end -->"
    text = path.read_text(encoding="utf-8") if path.exists() else "# Benchmarks\n"
    block = f"{start}\n{body.rstrip()}\n{end}"
    if start in text and end in text:
        pre, rest = text.split(start, 1)
        _, post = rest.split(end, 1)
        text = pre + block + post
    else:
        text = text.rstrip() + f"\n\n## {titles.get(section, section)}\n\n{block}\n"
    path.write_text(text, encoding="utf-8")
    return path
