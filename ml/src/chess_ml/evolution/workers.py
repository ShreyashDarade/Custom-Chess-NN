"""Self-contained jobs for the expensive phases, runnable in-process or in a worker pool.

Every phase except fitness/selection is embarrassingly parallel: members train independently,
tournament pairings / benchmark candidates are independent groups of games, and per-member
metrics are independent. On CPU, single-threaded worker *processes* scale far better than
intra-op torch threads for these small batches (and keep working when the machine is shared), so
the controller can fan jobs out to a `spawn` process pool (`RunOptions.workers`).

Jobs are fully described by their (picklable) arguments: checkpoint paths, opening lines, and an
RNG key derived from (run seed, generation, phase, shard). Workers cache heavy read-only
resources (human data, the reference network, opening book, Stockfish pools) across jobs. They
honour the run's control file: block while paused, abort (StopRequested) when stopped.
Checkpoints are only overwritten atomically after a training job completes, so an interrupted
job simply re-runs on resume.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from chess_ml.analysis.behavior_metrics import masked_softmax_np, policy_similarity
from chess_ml.analysis.engine_pool import EnginePool
from chess_ml.analysis.puzzle_metrics import evaluate_puzzles, load_puzzles
from chess_ml.analysis.stockfish_metrics import evaluate_moves, sample_moves
from chess_ml.core.device import configure_torch_threads, resolve_device
from chess_ml.nn.checkpoint import load_checkpoint, save_checkpoint
from chess_ml.nn.evaluator import Conditioning, NetworkEvaluator
from chess_ml.selfplay.agents import Agent, GreedyMaterialAgent, NeuralAgent, RandomAgent, StockfishAgent
from chess_ml.selfplay.game_batch import BatchStats, GameSpec, StopRequested, play_games
from chess_ml.selfplay.human_data import HumanEvalSet, HumanTrainSet
from chess_ml.selfplay.openings import OpeningBook
from chess_ml.selfplay.trainer import TrainHyperparams, train_member

_CACHE: dict[str, Any] = {}


def close_cached() -> None:
    """Quit cached Stockfish processes. python-chess runs each engine's event loop on a non-daemon
    thread, so a process holding an open engine could never exit; this runs before thread joins."""
    for key in [k for k in _CACHE if k.startswith(("sf_agent:", "engine:"))]:
        obj = _CACHE.pop(key)
        try:
            if obj is not None:
                obj.close()
        except Exception:  # noqa: BLE001
            pass


try:  # runs before non-daemon threads are joined at interpreter exit (unlike atexit)
    threading._register_atexit(close_cached)  # noqa: SLF001
except (AttributeError, RuntimeError):
    import atexit

    atexit.register(close_cached)


def worker_init(parent_pid: int) -> None:
    """Pool-worker initializer: exit if the run process dies (no orphaned workers on Windows)."""

    def watch() -> None:
        import psutil

        while True:
            time.sleep(2.0)
            if not psutil.pid_exists(parent_pid):
                close_cached()
                os._exit(0)

    threading.Thread(target=watch, daemon=True, name="parent-watchdog").start()


@dataclass
class Common:
    run_dir: str
    data_dir: str
    device: str
    cond: dict
    max_plies: int
    parallel: int
    torch_threads: int = 1
    in_worker: bool = False


@dataclass
class TrainJob:
    common: Common
    member_id: str
    generation: int
    checkpoint: str            # absolute path of the member checkpoint (overwritten when done)
    seed_checkpoint: str       # frozen human reference (KL anchor)
    hyperparams: dict
    rng_key: list[int]
    games: int
    selfplay_opening_plies: int
    max_train_steps: int
    human_train_positions: int
    human_seed: int


@dataclass
class MatchJob:
    """Play `games` between named agents. Agent specs: "ckpt:<path>", "random", "greedy",
    "stockfish:<skill>:<nodes>" (with `stockfish_path`)."""

    common: Common
    agents: dict[str, str]
    games: list[tuple[str, str, tuple[str, ...], tuple]]   # (white, black, opening, tag)
    rng_key: list[int]
    eval_temperature: float
    record_moves: bool = False
    stockfish_path: str | None = None
    stockfish_pool: int = 2


@dataclass
class MetricsJob:
    common: Common
    member_id: str
    checkpoint: str
    seed_checkpoint: str
    rng_key: list[int]
    human_eval_positions: int
    puzzle_limit: int
    eval_temperature: float
    acpl_games: list[tuple[list[str], bool]] = field(default_factory=list)  # (moves, member_was_white)
    acpl_moves: int = 0
    acpl_depth: int = 8
    stockfish_path: str | None = None
    stockfish_pool: int = 2


class FileControl:
    """Reads the run's control.json (throttled): blocks on pause, raises StopRequested on stop."""

    def __init__(self, run_dir: str):
        self.path = Path(run_dir) / "control.json"
        self.last = 0.0

    def __call__(self) -> None:
        from chess_ml.evolution.run_store import read_json

        t = time.time()
        if t - self.last < 0.5:
            return
        self.last = t
        while True:
            ctl = read_json(self.path, {}) or {}
            if ctl.get("stop"):
                raise StopRequested()
            if not ctl.get("pause"):
                return
            time.sleep(0.25)


# ── cached resources ─────────────────────────────────────────────────────────────────────────
def _setup(common: Common) -> None:
    if common.in_worker and not _CACHE.get("threads_set"):
        configure_torch_threads(max(1, common.torch_threads))
        _CACHE["threads_set"] = True


def _model(path: str, device, frozen: bool = False):
    st = os.stat(path)
    key = f"model:{path}:{st.st_mtime_ns}:{st.st_size}:{device}"
    if key not in _CACHE:
        for k in [k for k in _CACHE if k.startswith(f"model:{path}:")]:
            del _CACHE[k]
        model = load_checkpoint(path, device=device).model
        if frozen:
            for p in model.parameters():
                p.requires_grad_(False)
        _CACHE[key] = model
    return _CACHE[key]


def _human_train(data_dir: str, positions: int, seed: int) -> HumanTrainSet | None:
    key = f"human_train:{data_dir}:{positions}:{seed}"
    if key not in _CACHE:
        path = Path(data_dir) / "processed" / "train.npz"  # data hygiene: TRAIN split only
        _CACHE[key] = HumanTrainSet.load(path, positions or None, seed=seed) if path.is_file() else None
    return _CACHE[key]


def human_eval_set(data_dir: str, positions: int) -> HumanEvalSet | None:
    key = f"human_eval:{data_dir}:{positions}"
    if key not in _CACHE:
        path = Path(data_dir) / "processed" / "val.npz"  # data hygiene: fixed VAL subset only
        _CACHE[key] = HumanEvalSet.load(path, positions, seed=1234) if path.is_file() else None
    return _CACHE[key]


def _ref_policy(seed_ckpt: str, he: HumanEvalSet, device, positions: int) -> np.ndarray:
    key = f"ref_policy:{seed_ckpt}:{positions}"
    if key not in _CACHE:
        raw = NetworkEvaluator(_model(seed_ckpt, device, frozen=True), device).forward_raw(he.boards, he.contexts, he.styles)
        _CACHE[key] = masked_softmax_np(raw["policy_logits"], he.legal_idx)
    return _CACHE[key]


def _book(data_dir: str) -> OpeningBook:
    key = f"book:{data_dir}"
    if key not in _CACHE:
        _CACHE[key] = OpeningBook.load(Path(data_dir) / "processed" / "opening_tree.json")
    return _CACHE[key]


def _puzzles(data_dir: str, limit: int):
    key = f"puzzles:{data_dir}:{limit}"
    if key not in _CACHE:
        _CACHE[key] = load_puzzles(Path(data_dir) / "raw" / "lichess_cc0_puzzles.json", split="fitness", max_puzzles=limit)
    return _CACHE[key]


def _stockfish_agent(path: str, skill: int, nodes: int, pool: int) -> StockfishAgent | None:
    key = f"sf_agent:{path}:{skill}:{nodes}"
    if key not in _CACHE:
        a = StockfishAgent(path, skill_level=skill, nodes=nodes, pool_size=pool, name=f"stockfish-skill{skill}")
        _CACHE[key] = a if a.available else None
    return _CACHE[key]


def _engine(path: str, pool: int) -> EnginePool | None:
    key = f"engine:{path}"
    if key not in _CACHE:
        e = EnginePool(path, size=pool)
        _CACHE[key] = e if e.available else None
    return _CACHE[key]


def cond_of(common: Common) -> Conditioning:
    return Conditioning(**common.cond)


def build_agent(name: str, spec: str, common: Common, temperature: float, stockfish_path: str | None,
                stockfish_pool: int) -> Agent:
    device = resolve_device(common.device)
    if spec.startswith("ckpt:"):
        return NeuralAgent(name, NetworkEvaluator(_model(spec[5:], device), device), cond_of(common), temperature=temperature)
    if spec == "random":
        return RandomAgent(name)
    if spec == "greedy":
        return GreedyMaterialAgent(name)
    if spec.startswith("stockfish:"):
        _, skill, nodes = spec.split(":")
        a = _stockfish_agent(stockfish_path or "", int(skill), int(nodes), stockfish_pool) if stockfish_path else None
        if a is None:
            raise RuntimeError("Stockfish benchmark opponent requested but Stockfish is unavailable")
        a.name = name
        return a
    raise ValueError(f"unknown agent spec {spec!r}")


# ── jobs ─────────────────────────────────────────────────────────────────────────────────────
def run_train_job(job: TrainJob, control=None) -> dict[str, Any]:
    """Self-play games for one member, then its gradient step. Returns metrics + game stats."""
    c = job.common
    _setup(c)
    control = control or FileControl(c.run_dir)
    device = resolve_device(c.device)
    hp = job.hyperparams
    rng = np.random.default_rng(job.rng_key)
    t0 = time.time()
    ckpt = load_checkpoint(job.checkpoint, device=device)
    agent = NeuralAgent(job.member_id, NetworkEvaluator(ckpt.model, device), cond_of(c),
                        temperature=hp["temperature"], search_simulations=int(hp["search_simulations"]),
                        dirichlet_alpha=hp["dirichlet_alpha"], exploration_fraction=hp["exploration_fraction"])
    book = _book(c.data_dir)
    specs = [GameSpec(agent, agent, tuple(book.sample_line(rng, max_plies=job.selfplay_opening_plies)), True, True)
             for _ in range(job.games)]
    stats = BatchStats()
    results, samples = play_games(specs, rng, max_plies=c.max_plies, parallel=c.parallel, control=control, stats=stats)
    t_play = time.time() - t0
    thp = TrainHyperparams(learning_rate=hp["learning_rate"], weight_decay=hp["weight_decay"],
                           human_loss_weight=hp["human_loss_weight"], kl_anchor_weight=hp["kl_anchor_weight"],
                           value_loss_weight=hp["value_loss_weight"], batch_size=int(hp["batch_size"]),
                           max_steps=job.max_train_steps)
    metrics = train_member(ckpt.model, _model(job.seed_checkpoint, device, frozen=True), samples.get(job.member_id),
                           _human_train(c.data_dir, job.human_train_positions, job.human_seed), thp, rng, device,
                           control=control)
    save_checkpoint(job.checkpoint, ckpt.model, ckpt.spec, {"member_id": job.member_id, "generation": job.generation,
                                                           "trained": True})
    decisive = sum(1 for r in results if r.result != "1/2-1/2")
    metrics.update({"selfplay_games": float(len(results)), "selfplay_decisive": float(decisive),
                    "selfplay_plies": float(stats.plies), "selfplay_seconds": t_play})
    return {"member_id": job.member_id, "metrics": metrics, "stats": _stats(stats)}


def _stats(s: BatchStats) -> dict:
    return {"games": s.games, "plies": s.plies, "neural_positions": s.neural_positions, "seconds": s.seconds}


def run_match_job(job: MatchJob, control=None, on_game_end=None) -> dict[str, Any]:
    """Returns {"results": [(tag, result, termination, plies, moves)], "stats": {...}}."""
    c = job.common
    _setup(c)
    control = control or FileControl(c.run_dir)
    agents = {n: build_agent(n, spec, c, job.eval_temperature, job.stockfish_path, job.stockfish_pool)
              for n, spec in job.agents.items()}
    specs = [GameSpec(agents[w], agents[b], tuple(op), tag=tag) for w, b, op, tag in job.games]
    stats = BatchStats()
    results, _ = play_games(specs, np.random.default_rng(job.rng_key), max_plies=c.max_plies, parallel=c.parallel,
                            control=control, stats=stats, record_moves=job.record_moves, on_game_end=on_game_end)
    out = [(r.spec.tag, r.result, r.termination, r.plies, r.moves if job.record_moves else []) for r in results]
    return {"results": out, "stats": _stats(stats)}


def run_metrics_job(job: MetricsJob, control=None) -> dict[str, Any]:
    c = job.common
    _setup(c)
    control = control or FileControl(c.run_dir)
    control()
    device = resolve_device(c.device)
    agent = NeuralAgent(job.member_id, NetworkEvaluator(_model(job.checkpoint, device), device), cond_of(c),
                        temperature=job.eval_temperature)
    met: dict[str, float] = {}
    he = human_eval_set(c.data_dir, job.human_eval_positions)
    if he is not None and len(he):
        ref = _ref_policy(job.seed_checkpoint, he, device, job.human_eval_positions)
        raw = agent.evaluator.forward_raw(he.boards, he.contexts, he.styles)
        p = masked_softmax_np(raw["policy_logits"], he.legal_idx)
        pred = np.take_along_axis(he.legal_idx, p.argmax(1)[:, None], 1)[:, 0]
        met["human_top1"] = float((pred == he.policy).mean())
        met["human_similarity"] = policy_similarity(p, ref)
    control()
    pz = _puzzles(c.data_dir, job.puzzle_limit)
    if pz:
        score = evaluate_puzzles(agent, pz)
        met["tactical_accuracy"] = score.puzzle_accuracy
        met["puzzle_move_accuracy"] = score.move_accuracy
    control()
    if job.stockfish_path and job.acpl_moves > 0 and job.acpl_games:
        eng = _engine(job.stockfish_path, job.stockfish_pool)
        if eng is not None:
            samples = sample_moves([g[0] for g in job.acpl_games], [bool(g[1]) for g in job.acpl_games],
                                   job.acpl_moves, np.random.default_rng(job.rng_key))
            q = evaluate_moves(eng, samples, depth=job.acpl_depth)
            if q is not None:
                met["acpl"] = q.acpl
                met["blunder_rate"] = q.blunder_rate
    return {"member_id": job.member_id, "metrics": met}


def run_job_in_worker(job) -> dict[str, Any]:
    job.common.in_worker = True
    if isinstance(job, TrainJob):
        return run_train_job(job)
    if isinstance(job, MatchJob):
        return run_match_job(job)
    if isinstance(job, MetricsJob):
        return run_metrics_job(job)
    raise TypeError(type(job))
