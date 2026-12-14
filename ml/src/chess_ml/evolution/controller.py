"""The generation loop (docs/ARCHITECTURE.md §4.1, docs/EVOLUTION.md).

    init      seed baseline + generation-0 population (seed + noise + sampled hyperparameters)
    per generation g:
      train       each non-elite member: self-play games -> gradient step (resumable per member)
      tournament  round robin, colour-balanced, varied openings -> pairwise W/D/L
      benchmark   every member vs the FIXED pool (same openings for everybody)
      metrics     human top-1 / similarity (val subset), puzzles (fitness split), ACPL / blunders
      fitness     Elo MLE (+95% CI, seed-anchored) and rank-normalised multi-objective fitness
      gating      best non-champion vs champion; Wilson LB > 0.5 and no benchmark regression
      selection   elites (+ CI-protected survivors), k-tournament parents, mutation / crossover
      persist     state.json + checkpoints (atomic), retention, stop on generations / patience

Every phase writes its results into state.json before the next starts, so a crashed or stopped run
resumes from the last completed phase (the train phase from the last completed member). Control
commands (pause / stop / save) are checked between phases and between game batches.
"""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
import os
import time
import traceback
from collections.abc import Callable
from itertools import combinations
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np
import torch

from chess_ml.analysis.engine_pool import EnginePool
from chess_ml.config import Settings
from chess_ml.core.device import configure_torch_threads, resolve_device
from chess_ml.evolution import hyperparams as hpmod
from chess_ml.evolution.benchmark_pool import BenchmarkResult, benchmark_games, pool_agent_specs
from chess_ml.evolution.config import RunOptions
from chess_ml.evolution.fitness import compute_fitness, consistency_scores
from chess_ml.evolution.gating import decide
from chess_ml.evolution.mutation import CrossoverError, crossover_weights, mutate_weights
from chess_ml.evolution.population import Member, member_id, now_ms
from chess_ml.evolution.rating import PairRecord, fit_elo
from chess_ml.evolution.run_store import ACTIVE_STATES, RunStore, dict_to_msg, msg_to_dict
from chess_ml.evolution.selection import select_survivors, tournament_select
from chess_ml.evolution.tournament import MatchTag, games_per_pair, member_wdl
from chess_ml.evolution.workers import (
    Common,
    MatchJob,
    MetricsJob,
    TrainJob,
    close_cached,
    run_job_in_worker,
    run_match_job,
    run_metrics_job,
    run_train_job,
    worker_init,
)
from chess_ml.nn.checkpoint import ModelSpec, load_checkpoint, read_checkpoint_payload, save_checkpoint
from chess_ml.nn.evaluator import Conditioning
from chess_ml.rpc.generated import ml_service_pb2 as pb
from chess_ml.selfplay.game_batch import BatchStats, GameResult, StopRequested
from chess_ml.selfplay.openings import OpeningBook

log = logging.getLogger(__name__)

PHASES = ("train", "tournament", "benchmark", "metrics", "fitness", "gating", "selection")
PHASE_CODES = {p: i + 1 for i, p in enumerate(PHASES)} | {"init": 0, "seed": 99}
SEED_OPPONENT = "seed-frozen"
ELO_ANCHOR = 1500.0


class PauseStop(Exception):
    """Internal: stop requested while running."""


def default_torch_threads(settings: Settings | None = None) -> int:
    """Intra-op threads for the run process. Small-batch inference scales badly with threads (and
    collapses on a busy CPU), so parallelism comes from worker processes; default 1."""
    if settings is not None and settings.torch_threads > 0:
        return settings.torch_threads
    return 1


def default_workers() -> int:
    """Worker processes for a run: about a third of the logical cores, at most 4 (laptop-friendly)."""
    return max(1, min(4, (os.cpu_count() or 2) // 3))


class EvolutionController:
    def __init__(self, store: RunStore, settings: Settings, on_champion: Callable[[dict, Path], None] | None = None):
        self.store = store
        self.settings = settings
        self.on_champion = on_champion
        st = store.read_state()
        if st is None:
            raise FileNotFoundError(f"no state.json in {store.dir}")
        self.state: dict[str, Any] = st
        self.config: pb.EvolutionConfig = dict_to_msg(st["config"], pb.EvolutionConfig())
        self.opts = RunOptions.from_dict(st.get("options"))
        self.device = resolve_device(self.config.device or settings.device)
        self.members: dict[str, Member] = {k: Member.from_dict(v) for k, v in st.get("members", {}).items()}
        self._executor: ProcessPoolExecutor | None = None
        self._sf_ok: bool | None = None
        self.book = OpeningBook.load(settings.processed_dir / "opening_tree.json")
        self._last_ctl_check = 0.0
        self._last_status_write = 0.0
        self._save_seq_seen = int(self.store.read_control().get("save_seq", 0))
        self._session_start = time.time()
        self._phase = st.get("phase", "init")
        self._progress = 0.0
        self._message = ""
        self._throughput = {"positions_per_sec": 0.0, "games_per_sec": 0.0}
        self._games_this_phase = 0

    # ═════════════════════════════════════════════ infrastructure ══════════════════════════════
    @property
    def run_id(self) -> str:
        return self.state["run_id"]

    def rng(self, phase: str, *idx: int) -> np.random.Generator:
        return np.random.default_rng([int(self.config.seed), int(self.state["generation"]), PHASE_CODES[phase], *map(int, idx)])

    def elapsed(self) -> float:
        return float(self.state.get("elapsed_sec", 0.0)) + (time.time() - self._session_start)

    def champion_elo(self) -> float:
        return float(self.state.get("champion", {}).get("elo", ELO_ANCHOR))

    def build_status(self) -> pb.RunStatus:
        st = self.state
        return pb.RunStatus(
            run_id=self.run_id, name=self.config.run_name, state=st["state"],
            current_generation=int(st["generation"]), total_generations=int(self.config.generations),
            phase=self._phase, phase_progress=float(min(1.0, max(0.0, self._progress))),
            games_completed=int(st.get("games_completed", 0)), models_trained=int(st.get("models_trained", 0)),
            champion_id=st.get("champion", {}).get("member_id", ""), champion_elo=self.champion_elo(),
            started_at_ms=int(st.get("started_at_ms", 0)), updated_at_ms=now_ms(), elapsed_sec=self.elapsed(),
            message=self._message, config=self.config, active_members=len(st.get("population", [])),
        )

    def write_status(self, force: bool = False) -> None:
        t = time.time()
        if not force and t - self._last_status_write < 0.5:
            return
        self._last_status_write = t
        self.store.write_status(
            self.build_status(), pid=os.getpid(), throughput=self._throughput,
            torch_threads=torch.get_num_threads(), device=str(self.device),
        )

    def emit(self, kind: str, message: str = "", generation: pb.GenerationSummary | None = None,
             member: pb.MemberSummary | None = None, with_status: bool = True) -> None:
        ev = pb.RunEvent(run_id=self.run_id, kind=kind, ts_ms=now_ms(), message=message)
        if with_status:
            ev.status.CopyFrom(self.build_status())
        if generation is not None:
            ev.generation.CopyFrom(generation)
        if member is not None:
            ev.member.CopyFrom(member)
        self.store.append_event(ev)

    def set_phase(self, phase: str, message: str = "", progress: float = 0.0) -> None:
        self._phase = phase
        self._progress = progress
        self._message = message
        self.write_status(force=True)
        self.emit("status", message)

    def progress(self, frac: float, message: str | None = None) -> None:
        self._progress = frac
        if message is not None:
            self._message = message
        self.write_status()

    def save_state(self) -> None:
        self.state["members"] = {k: m.to_dict() for k, m in self.members.items()}
        self.state["elapsed_sec"] = self.elapsed()
        self._session_start = time.time()
        self.state["updated_at_ms"] = now_ms()
        self.state["phase"] = self._phase
        self.store.write_state(self.state)

    def control(self) -> None:
        """Called between phases and between game batches: pause blocks here, stop raises."""
        t = time.time()
        if t - self._last_ctl_check < 0.5:
            return
        self._last_ctl_check = t
        ctl = self.store.read_control()
        if int(ctl.get("save_seq", 0)) != self._save_seq_seen:
            self._save_seq_seen = int(ctl.get("save_seq", 0))
            self.save_state()
            self.state.setdefault("checkpoints", []).append(msg_to_dict(pb.CheckpointRecord(
                checkpoint_id=f"state-{now_ms()}", member_id="", generation=int(self.state["generation"]),
                path="state.json", kind="run_state", created_at_ms=now_ms(), elo=self.champion_elo())))
            self.save_state()
            self.emit("log", "run state saved (manual save)")
        if ctl.get("stop"):
            raise PauseStop()
        if ctl.get("pause"):
            prev = self.state["state"]
            self.state["state"] = "paused"
            self._message = "paused"
            self.write_status(force=True)
            self.emit("status", "paused")
            while True:
                time.sleep(0.25)
                ctl = self.store.read_control()
                if ctl.get("stop"):
                    self.state["state"] = prev
                    raise PauseStop()
                if not ctl.get("pause"):
                    break
            self.state["state"] = "running"
            self._message = "resumed"
            self.write_status(force=True)
            self.emit("status", "resumed")

    # ═════════════════════════════════════════════ resources & job execution ═══════════════════
    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(**self.state["spec"])

    def cond(self) -> Conditioning:
        return Conditioning(elo=self.opts.play_elo, opponent_elo=self.opts.play_elo,
                            personality=self.opts.play_personality, clock_base_sec=600.0, clock_increment_sec=5.0)

    def common(self) -> Common:
        c = self.cond()
        return Common(run_dir=str(self.store.dir), data_dir=str(self.settings.data_dir), device=str(self.device),
                      cond={"elo": c.elo, "opponent_elo": c.opponent_elo, "personality": c.personality,
                            "clock_base_sec": c.clock_base_sec, "clock_increment_sec": c.clock_increment_sec},
                      max_plies=int(self.config.max_plies), parallel=int(self.config.parallel_games),
                      torch_threads=max(1, int(self.opts.worker_torch_threads)))

    @property
    def workers(self) -> int:
        return int(self.opts.workers) if int(self.opts.workers) > 0 else default_workers()

    def pool_specs(self) -> dict[str, str]:
        if "benchmark_pool_specs" not in self.state:
            self.state["benchmark_pool_specs"] = pool_agent_specs(
                str(self.store.seed_path), self.settings.stockfish_path, self.opts.stockfish_levels,
                self.opts.stockfish_nodes, seed_name=SEED_OPPONENT)
        specs = dict(self.state["benchmark_pool_specs"])
        specs[SEED_OPPONENT] = f"ckpt:{self.store.seed_path}"  # absolute path may differ after a move
        return specs

    def stockfish_for_metrics(self) -> str | None:
        if not self.config.use_stockfish_metrics or not self.settings.stockfish_path:
            return None
        if self._sf_ok is None:
            probe = EnginePool(self.settings.stockfish_path, size=1)
            self._sf_ok = probe.available
            probe.close()
        return self.settings.stockfish_path if self._sf_ok else None

    def executor(self) -> ProcessPoolExecutor | None:
        if self.workers <= 1:
            return None
        if self._executor is None:
            self._executor = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context("spawn"),
                                                 initializer=worker_init, initargs=(os.getpid(),))
        return self._executor

    def run_jobs(self, jobs: list, inproc: Callable[..., dict], on_result: Callable[[Any, dict], None],
                 label: str, game_total: int = 0) -> None:
        """Run jobs in the worker pool (or in-process); `on_result(job, out)` in completion order."""
        if not jobs:
            return
        ex = self.executor() if len(jobs) > 1 else None
        if ex is None:
            counter = self.game_counter(game_total, label) if game_total else None
            for k, job in enumerate(jobs):
                kwargs = {"control": self.control}
                if inproc is run_match_job and counter is not None:
                    kwargs["on_game_end"] = counter
                on_result(job, inproc(job, **kwargs))
                if not game_total:
                    self.progress((k + 1) / len(jobs), f"{label}: {k + 1}/{len(jobs)}")
            return
        futs = {ex.submit(run_job_in_worker, job): job for job in jobs}
        pending = set(futs)
        done_n = 0
        self._message = f"{label}: {len(jobs)} jobs on {self.workers} worker processes"
        self.write_status(force=True)
        try:
            while pending:
                finished, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for f in finished:
                    on_result(futs[f], f.result())  # re-raises worker errors (StopRequested on stop)
                    done_n += 1
                    self.progress(done_n / len(jobs), f"{label}: {done_n}/{len(jobs)} jobs done")
                self.control()
        except BaseException:
            for f in pending:
                f.cancel()
            raise

    def close(self) -> None:
        close_cached()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def shard(self, items: list, n: int) -> list[list]:
        n = max(1, min(n, len(items)))
        return [items[i::n] for i in range(n)]

    def collect_match(self, out: dict, sink: list) -> None:
        st = out["stats"]
        self.note_games(BatchStats(games=st["games"], plies=st["plies"], neural_positions=st["neural_positions"],
                                   seconds=st["seconds"]))
        sink.extend(out["results"])

    @staticmethod
    def tally(results: list) -> dict[tuple[str, str, str], PairRecord]:
        out: dict[tuple[str, str, str], PairRecord] = {}
        for tag, result, _term, _plies, _moves in results:
            rec = out.setdefault((tag.group, tag.a, tag.b), PairRecord(tag.a, tag.b))
            white = 1.0 if result == "1-0" else 0.0 if result == "0-1" else 0.5
            a_score = white if tag.a_white else 1.0 - white
            if a_score == 1.0:
                rec.a_wins += 1
            elif a_score == 0.0:
                rec.b_wins += 1
            else:
                rec.draws += 1
        return out

    def member_spec(self, mid: str) -> str:
        return f"ckpt:{self.store.abs(self.members[mid].checkpoint_path)}"

    # ═════════════════════════════════════════════ helpers ═════════════════════════════════════
    def scratch(self) -> dict:
        return self.state.setdefault("scratch", {})

    def phase_done(self, phase: str) -> bool:
        return phase in self.scratch().get("done", [])

    def mark_done(self, phase: str) -> None:
        self.scratch().setdefault("done", []).append(phase)
        self.save_state()

    def population(self) -> list[Member]:
        return [self.members[m] for m in self.state.get("population", [])]

    def add_timing(self, phase: str, seconds: float) -> None:
        t = self.scratch().setdefault("timings", {})
        t[phase] = t.get(phase, 0.0) + seconds

    def note_games(self, stats: BatchStats) -> None:
        if stats.seconds > 0:
            self._throughput = {"positions_per_sec": stats.plies / stats.seconds,
                                "games_per_sec": stats.games / stats.seconds}
        tot = self.state.setdefault("throughput_totals", {"games": 0, "plies": 0, "neural_positions": 0, "seconds": 0.0})
        tot["games"] += stats.games
        tot["plies"] += stats.plies
        tot["neural_positions"] += stats.neural_positions
        tot["seconds"] += stats.seconds
        self.state["games_completed"] = int(self.state.get("games_completed", 0)) + stats.games

    def game_counter(self, total: int, label: str) -> Callable[[GameResult], None]:
        done = [0]

        def cb(_res: GameResult) -> None:
            done[0] += 1
            self.progress(done[0] / max(1, total), f"{label}: {done[0]}/{total} games")
            if done[0] % 32 == 0:
                self.emit("match_batch", f"{label}: {done[0]}/{total} games")
        return cb

    def log_mutation(self, ev: pb.MutationEvent) -> None:
        self.state.setdefault("mutations", []).append(msg_to_dict(ev))

    def add_checkpoint_record(self, mid: str, path: Path, kind: str, elo: float = 0.0) -> None:
        self.state.setdefault("checkpoints", []).append(msg_to_dict(pb.CheckpointRecord(
            checkpoint_id=f"{kind}-{mid}-{now_ms()}", member_id=mid, generation=int(self.state["generation"]),
            path=self.store.rel(path), kind=kind, created_at_ms=now_ms(), elo=elo)))

    def metrics_job(self, name: str, ckpt: str, rng_key: list[int], acpl_games: list) -> MetricsJob:
        sf = self.stockfish_for_metrics()
        return MetricsJob(common=self.common(), member_id=name, checkpoint=ckpt, seed_checkpoint=str(self.store.seed_path),
                          rng_key=rng_key, human_eval_positions=self.opts.human_eval_positions,
                          puzzle_limit=self.opts.puzzle_limit, eval_temperature=self.opts.eval_temperature,
                          acpl_games=acpl_games if sf else [], acpl_moves=self.opts.acpl_moves if sf else 0,
                          acpl_depth=self.opts.acpl_depth, stockfish_path=sf, stockfish_pool=self.opts.stockfish_pool)

    def benchmark_jobs(self, candidates: dict[str, str], key: int) -> list[MatchJob]:
        """One job per (candidate, opponent): small independent units that spread over the workers."""
        specs = self.pool_specs()
        opponents = list(specs)
        per_opp = max(2, int(self.config.benchmark_games) // max(1, len(opponents)))
        jobs = []
        for i, (name, spec) in enumerate(candidates.items()):
            for j, opp in enumerate(opponents):
                games = benchmark_games(name, [opp], per_opp, self.state["benchmark_openings"])
                jobs.append(MatchJob(common=self.common(), agents={name: spec, opp: specs[opp]}, games=games,
                                     rng_key=[int(self.config.seed), int(self.state["generation"]), key, i, j],
                                     eval_temperature=self.opts.eval_temperature, record_moves=True,
                                     stockfish_path=self.settings.stockfish_path, stockfish_pool=self.opts.stockfish_pool))
        return jobs

    # ═════════════════════════════════════════════ init ════════════════════════════════════════
    def init_run(self) -> None:
        """Seed baseline + generation-0 population. Idempotent (skipped when already done)."""
        if self.state.get("init_done"):
            return
        self.set_phase("init", "evaluating the seed and creating generation 0")
        opts = self.opts
        # fixed evaluation opening suites (identical for every candidate and generation)
        rng_open = np.random.default_rng([int(self.config.seed), 777])
        specs = self.pool_specs()
        per_opp = max(2, int(self.config.benchmark_games) // max(1, len(specs)))
        self.state["benchmark_openings"] = self.book.suite(max(1, per_opp // 2), rng_open, max_plies=opts.opening_plies)
        self.state["gating_openings"] = self.book.suite(max(1, int(self.config.gating_games) // 2), rng_open,
                                                        max_plies=opts.opening_plies)
        self.state["benchmark_pool"] = list(specs)
        # seed baseline (the gen-0 reference every later number is compared with)
        if "seed_baseline" not in self.state:
            t0 = time.time()
            results: list = []
            seed_spec = f"ckpt:{self.store.seed_path}"
            seed_jobs = self.benchmark_jobs({"seed": seed_spec}, PHASE_CODES["seed"])
            self.run_jobs(seed_jobs, run_match_job, lambda job, out: self.collect_match(out, results), "seed benchmark",
                          game_total=sum(len(j.games) for j in seed_jobs))
            res = BenchmarkResult("seed")
            for (_g, a, b), rec in self.tally(results).items():
                res.per_opponent[b] = rec
            lo, hi = res.ci()
            met: dict = {}
            self.run_jobs([self.metrics_job("seed", str(self.store.seed_path), [int(self.config.seed), 0, 99, 0], [])],
                          run_metrics_job, lambda job, out: met.update(out["metrics"]), "seed metrics")
            self.state["seed_baseline"] = {
                "benchmark_score": res.score, "benchmark_ci": [lo, hi], "per_opponent": res.to_dict(),
                "human_top1_val": met.get("human_top1", 0.0), "puzzle_accuracy": met.get("tactical_accuracy", 0.0),
                "puzzle_move_accuracy": met.get("puzzle_move_accuracy", 0.0), "seconds": time.time() - t0,
            }
            self.state["champion"] = {
                "member_id": "seed", "weights_id": "seed", "checkpoint": self.store.rel(self.store.seed_path),
                "benchmark": res.to_dict(), "benchmark_score": res.score, "elo": ELO_ANCHOR, "generation": 0,
                "is_seed": True, "human_top1": met.get("human_top1", 0.0),
            }
            self.save_state()
            self.emit("log", f"seed baseline: benchmark {res.score:.3f} [{lo:.3f}, {hi:.3f}], "
                      f"val top-1 {met.get('human_top1', 0.0):.3f}, puzzles {met.get('tactical_accuracy', 0.0):.3f}")
        # generation 0
        seed_state = read_checkpoint_payload(self.store.seed_path)[1]
        base = hpmod.base_hyperparams(self.config)
        pop: list[str] = []
        for i in range(int(self.config.population_size)):
            mid = member_id(0, i)
            rng = self.rng("init", i)
            muts: list[str] = []
            if i == 0:
                state, hp = seed_state, base
                muts.append("exact copy of the seed")
            else:
                g = torch.Generator().manual_seed(int(rng.integers(2**62)))
                state, rep = mutate_weights(seed_state, self.config.weight_noise_std * opts.init_noise_multiplier, 1.0, g)
                hp, hev = hpmod.sample_initial(base, rng)
                muts.append(rep.describe())
                self.log_mutation(pb.MutationEvent(member_id=mid, parent_id="seed", generation=0, kind="weight_noise",
                                                   detail=rep.describe(), magnitude=rep.mean_relative_change))
                for e in hev:
                    muts.append(e.describe())
                    self.log_mutation(pb.MutationEvent(member_id=mid, parent_id="seed", generation=0, kind=e.kind,
                                                       detail=e.describe(), magnitude=e.magnitude))
            path = self.store.member_path(mid)
            model = self.spec.build()
            model.load_state_dict(state)
            save_checkpoint(path, model, self.spec, {"run_id": self.run_id, "member_id": mid, "generation": 0})
            m = Member(mid, 0, "seed", [self.config.seed_model_id], hp, self.store.rel(path), mutations=muts)
            m.same_weights_as = mid
            self.members[mid] = m
            pop.append(mid)
            self.add_checkpoint_record(mid, path, "member")
        self.state["population"] = pop
        self.state["models_trained"] = len(pop)
        self.state["init_done"] = True
        self.state["scratch"] = {"done": [], "games_at_start": int(self.state.get("games_completed", 0))}
        self.save_state()
        self.emit("log", f"generation 0 created: {len(pop)} members")

    # ═════════════════════════════════════════════ phases ══════════════════════════════════════
    def _train_job(self, m: Member) -> TrainJob:
        return TrainJob(
            common=self.common(), member_id=m.member_id, generation=m.generation,
            checkpoint=str(self.store.abs(m.checkpoint_path)), seed_checkpoint=str(self.store.seed_path),
            hyperparams=m.hyperparams.as_dict(),
            rng_key=[int(self.config.seed), int(self.state["generation"]), PHASE_CODES["train"], int(m.member_id[-2:])],
            games=int(self.config.selfplay_games_per_member), selfplay_opening_plies=self.opts.selfplay_opening_plies,
            max_train_steps=self.opts.max_train_steps, human_train_positions=self.opts.human_train_positions,
            human_seed=int(self.config.seed),
        )

    def phase_train(self) -> None:
        todo = [m for m in self.population() if m.origin != "elite" and not m.trained]
        n_total = max(1, len([m for m in self.population() if m.origin != "elite"]))
        done0 = n_total - len(todo)
        self.set_phase("selfplay", f"self-play + training for {len(todo)} members", done0 / n_total)
        t0 = time.time()

        def finish(job: TrainJob, out: dict) -> None:
            m = self.members[job.member_id]
            metrics = out["metrics"]
            st = out["stats"]
            self.note_games(BatchStats(games=st["games"], plies=st["plies"], neural_positions=st["neural_positions"],
                                       seconds=st["seconds"]))
            m.trained = True
            m.train_metrics = {k: float(v) for k, v in metrics.items()}
            m.train_loss = float(metrics.get("total", 0.0))
            self.add_timing("selfplay", float(metrics.get("selfplay_seconds", 0.0)))
            self.add_timing("training", float(metrics.get("seconds", 0.0)))
            self.save_state()  # per-member resume point
            self.emit("member_updated", f"{m.member_id} trained: loss {m.train_loss:.3f}, "
                      f"{metrics.get('selfplay_games', 0):.0f} self-play games "
                      f"({metrics.get('selfplay_decisive', 0):.0f} decisive), {metrics.get('steps', 0):.0f} steps",
                      member=m.to_pb())

        self.run_jobs([self._train_job(m) for m in todo], run_train_job, finish, "self-play + training")
        self.add_timing("train_wall", time.time() - t0)
        self.mark_done("train")

    def phase_tournament(self) -> None:
        pop = self.population()
        t0 = time.time()
        budget = int(self.config.tournament_games)
        self.set_phase("tournament", f"round robin over {len(pop)} members ({budget} games)")
        gpp = games_per_pair(budget, len(pop))
        rng = self.rng("tournament")
        pair_games: list[list[tuple]] = []
        for a, b in combinations([m.member_id for m in pop], 2):
            lines = self.book.suite(max(1, gpp // 2), rng, max_plies=self.opts.opening_plies)
            games = []
            for line in lines:
                games.append((a, b, tuple(line), MatchTag(a, b, True, "rr")))
                games.append((b, a, tuple(line), MatchTag(a, b, False, "rr")))
            pair_games.append(games)
        jobs = []
        for i, shard in enumerate(self.shard(pair_games, self.workers)):
            games = [g for pg in shard for g in pg]
            names = sorted({n for g in games for n in g[:2]})
            jobs.append(MatchJob(common=self.common(), agents={n: self.member_spec(n) for n in names}, games=games,
                                 rng_key=[int(self.config.seed), int(self.state["generation"]), PHASE_CODES["tournament"], i],
                                 eval_temperature=self.opts.eval_temperature))
        results: list = []
        total = sum(len(j.games) for j in jobs)
        self.run_jobs(jobs, run_match_job, lambda job, out: self.collect_match(out, results), "tournament", game_total=total)
        recs = [r for _k, r in sorted(self.tally(results).items())]
        self.scratch()["tournament"] = [[r.a, r.b, r.a_wins, r.draws, r.b_wins] for r in recs]
        self.state["latest_pairings"] = [msg_to_dict(pb.PairwiseResult(a=r.a, b=r.b, a_wins=r.a_wins, draws=r.draws,
                                                                       b_wins=r.b_wins)) for r in recs]
        self.add_timing("tournament", time.time() - t0)
        self.mark_done("tournament")

    def phase_benchmark(self) -> None:
        pop = self.population()
        t0 = time.time()
        self.set_phase("benchmark", f"{len(pop)} members vs fixed pool {list(self.pool_specs())}")
        jobs = self.benchmark_jobs({m.member_id: self.member_spec(m.member_id) for m in pop}, PHASE_CODES["benchmark"])
        results: list = []
        total = sum(len(j.games) for j in jobs)
        self.run_jobs(jobs, run_match_job, lambda job, out: self.collect_match(out, results), "benchmark", game_total=total)
        bench: dict[str, dict] = {}
        for (group, a, b), rec in self.tally(results).items():
            bench.setdefault(a, {})[b] = [rec.a_wins, rec.draws, rec.b_wins]
        self.scratch()["benchmark"] = bench
        moves: dict[str, list] = {}
        for tag, _res, _term, _plies, mv in results:
            moves.setdefault(tag.a, []).append([mv, bool(tag.a_white)])
        self.scratch()["benchmark_moves"] = moves  # the member's own moves, for Stockfish ACPL sampling
        self.add_timing("benchmark", time.time() - t0)
        self.mark_done("benchmark")

    def phase_metrics(self) -> None:
        pop = self.population()
        t0 = time.time()
        self.set_phase("benchmark", "metrics: human similarity, puzzles, Stockfish ACPL")
        out_all = self.scratch().setdefault("metrics", {})
        moves = self.scratch().get("benchmark_moves", {})
        jobs = [self.metrics_job(m.member_id, str(self.store.abs(m.checkpoint_path)),
                                 [int(self.config.seed), int(self.state["generation"]), PHASE_CODES["metrics"], i],
                                 moves.get(m.member_id, []))
                for i, m in enumerate(pop) if m.member_id not in out_all]

        def finish(job: MetricsJob, out: dict) -> None:
            out_all[job.member_id] = out["metrics"]
            self.save_state()

        self.run_jobs(jobs, run_metrics_job, finish, "metrics")
        self.scratch().pop("benchmark_moves", None)  # large; not needed after ACPL
        self.add_timing("metrics", time.time() - t0)
        self.mark_done("metrics")

    def phase_fitness(self) -> None:
        pop = self.population()
        self.set_phase("selection", "ratings and fitness")
        sc = self.scratch()
        rr = [PairRecord(a, b, w, d, l_) for a, b, w, d, l_ in sc.get("tournament", [])]
        bench = {name: BenchmarkResult.from_dict(name, d) for name, d in sc.get("benchmark", {}).items()}
        all_recs = list(rr)
        for br in bench.values():
            all_recs += list(br.per_opponent.values())
        players = [m.member_id for m in pop]
        anchor = SEED_OPPONENT if any(SEED_OPPONENT in (r.a, r.b) for r in all_recs) else None
        elo = fit_elo(all_recs, anchor=anchor, anchor_rating=ELO_ANCHOR, players=players)
        per_opp: dict[str, dict[str, float]] = {}
        for m in pop:
            scores = dict(bench[m.member_id].opponent_scores()) if m.member_id in bench else {}
            per_opp[m.member_id] = scores
        cons = consistency_scores(per_opp)
        raw: dict[str, dict[str, float | None]] = {}
        metrics = sc.get("metrics", {})
        for m in pop:
            w, d, l_ = member_wdl(rr, m.member_id)
            m.wins, m.draws, m.losses = w, d, l_
            m.elo = float(elo.ratings.get(m.member_id, ELO_ANCHOR))
            m.elo_ci_low = float(elo.ci_low.get(m.member_id, m.elo))
            m.elo_ci_high = float(elo.ci_high.get(m.member_id, m.elo))
            b = bench.get(m.member_id)
            if b is not None:
                m.benchmark_score = b.score
                m.benchmark_ci_low, m.benchmark_ci_high = b.ci()
                m.benchmark_by_opponent = b.opponent_scores()
            met = metrics.get(m.member_id, {})
            m.human_top1 = float(met.get("human_top1") or 0.0)
            m.human_similarity = float(met.get("human_similarity") or 0.0)
            m.tactical_accuracy = float(met.get("tactical_accuracy") or 0.0)
            m.acpl = float(met.get("acpl") or 0.0)
            m.blunder_rate = float(met.get("blunder_rate") or 0.0)
            m.consistency = float(cons.get(m.member_id, 0.0))
            raw[m.member_id] = {
                "tournament_elo": m.elo, "benchmark_score": m.benchmark_score, "win_rate": m.win_rate,
                "draw_rate": m.draw_rate, "acpl": met.get("acpl"), "blunder_rate": met.get("blunder_rate"),
                "tactical_accuracy": met.get("tactical_accuracy"), "human_top1": met.get("human_top1"),
                "human_similarity": met.get("human_similarity"), "consistency": m.consistency,
            }
        weights = {f.name: float(getattr(self.config.fitness_weights, f.name))
                   for f in pb.FitnessWeights.DESCRIPTOR.fields}
        fr = compute_fitness(raw, weights)
        for m in pop:
            m.fitness = fr.fitness[m.member_id]
            m.fitness_components = fr.components[m.member_id]
        sc["elo_all"] = {k: [elo.ratings[k], elo.ci_low[k], elo.ci_high[k]] for k in elo.ratings}
        sc["fitness_weights_used"] = fr.used_weights
        self.save_state()
        for m in sorted(pop, key=lambda x: -x.fitness):
            self.emit("member_updated", f"{m.member_id}: fitness {m.fitness:.3f}, Elo {m.elo:.0f} "
                      f"[{m.elo_ci_low:.0f}, {m.elo_ci_high:.0f}], benchmark {m.benchmark_score:.3f}",
                      member=m.to_pb(), with_status=False)
        self.mark_done("fitness")

    def phase_gating(self) -> None:
        pop = self.population()
        sc = self.scratch()
        champ = dict(self.state["champion"])  # committed at the end of the phase (resume-safe)
        t0 = time.time()
        # refresh the champion's benchmark estimate when an unchanged copy was re-evaluated
        for m in pop:
            if (m.same_weights_as or m.member_id) == champ["weights_id"] and m.member_id in sc.get("benchmark", {}):
                merged = BenchmarkResult.from_dict("champ", champ.get("benchmark", {}))
                new = BenchmarkResult.from_dict("champ", sc["benchmark"][m.member_id])
                for o, r in new.per_opponent.items():
                    if o in merged.per_opponent:
                        q = merged.per_opponent[o]
                        q.a_wins += r.a_wins; q.draws += r.draws; q.b_wins += r.b_wins  # noqa: E702
                    else:
                        merged.per_opponent[o] = r
                champ["benchmark"] = merged.to_dict()
                champ["benchmark_score"] = merged.score
                champ["elo"] = m.elo
        cands = sorted([m for m in pop if (m.same_weights_as or m.member_id) != champ["weights_id"]],
                       key=lambda m: -m.fitness)
        decision_d: dict[str, Any] = {"promote": False, "reason": "no challenger"}
        changed = False
        if cands:
            ch = cands[0]
            self.set_phase("gating", f"gating: {ch.member_id} vs champion {champ['member_id']}")
            lines = self.state["gating_openings"]
            champ_name = f"champion:{champ['member_id']}"
            agents = {ch.member_id: self.member_spec(ch.member_id), champ_name: f"ckpt:{self.store.abs(champ['checkpoint'])}"}
            jobs = []
            for i, shard in enumerate(self.shard(list(lines), self.workers)):
                games = []
                for line in shard:
                    games.append((ch.member_id, champ_name, tuple(line), MatchTag(ch.member_id, champ_name, True, "gate")))
                    games.append((champ_name, ch.member_id, tuple(line), MatchTag(ch.member_id, champ_name, False, "gate")))
                jobs.append(MatchJob(common=self.common(), agents=agents, games=games,
                                     rng_key=[int(self.config.seed), int(self.state["generation"]), PHASE_CODES["gating"], i],
                                     eval_temperature=self.opts.eval_temperature))
            results: list = []
            self.run_jobs(jobs, run_match_job, lambda job, out: self.collect_match(out, results), "gating",
                          game_total=2 * len(lines))
            recs = self.tally(results)
            rec = next(iter(recs.values())) if recs else PairRecord(ch.member_id, champ_name)
            dec = decide(rec, ch.benchmark_score, float(champ["benchmark_score"]), float(self.config.min_promotion_margin))
            decision_d = dec.to_dict() | {"challenger": ch.member_id, "champion": champ["member_id"],
                                          "wdl": [rec.a_wins, rec.draws, rec.b_wins]}
            if dec.promote:
                changed = True
                dst = self.store.champion_path(ch.member_id)
                self.store.copy_checkpoint(self.store.abs(ch.checkpoint_path), dst)
                for m in self.members.values():
                    m.is_champion = False
                ch.is_champion = True
                self.state["champion"] = {
                    "member_id": ch.member_id, "weights_id": (ch.same_weights_as or ch.member_id),
                    "checkpoint": self.store.rel(dst), "benchmark": sc.get("benchmark", {}).get(ch.member_id, {}),
                    "benchmark_score": ch.benchmark_score, "elo": ch.elo, "generation": int(self.state["generation"]),
                    "is_seed": False, "parent_ids": list(ch.parent_ids), "gating": decision_d,
                    "human_top1": ch.human_top1, "tactical_accuracy": ch.tactical_accuracy,
                }
                self.state.setdefault("champion_history", []).append(ch.member_id)
                self.add_checkpoint_record(ch.member_id, dst, "champion", ch.elo)
                self.save_state()
                self.emit("champion_changed", f"new champion {ch.member_id}: {dec.reason}", member=ch.to_pb())
                if self.on_champion is not None:
                    try:
                        self.on_champion(self.state["champion"], dst)
                    except Exception as exc:  # noqa: BLE001 - registry problems must not kill the run
                        self.emit("log", f"champion registration failed: {exc}")
            else:
                self.emit("log", f"gating {ch.member_id}: {dec.reason}")
        if not changed:
            self.state["champion"] = champ
        sc["gating"] = decision_d
        sc["champion_changed"] = changed
        self.add_timing("gating", time.time() - t0)
        self.mark_done("gating")

    def phase_selection(self) -> None:
        pop = self.population()
        g = int(self.state["generation"])
        sc = self.scratch()
        t0 = time.time()
        self.set_phase("reproduction", f"selection and reproduction for generation {g + 1}")
        n = int(self.config.population_size)
        min_off = max(1, int(math.ceil(self.opts.min_offspring_fraction * n)))
        sel = select_survivors(pop, int(self.config.elite_count), min_offspring=min_off)
        for m in sel.elites:
            m.is_elite = True
        new_pop: list[str] = []
        idx = 0
        for m in sel.survivors:
            mid = member_id(g + 1, idx)
            idx += 1
            dst = self.store.member_path(mid)
            self.store.copy_checkpoint(self.store.abs(m.checkpoint_path), dst)  # byte-identical
            note = "elite (top fitness), weights unchanged" if m in sel.elites else \
                f"survivor: Elo CI upper {m.elo_ci_high:.0f} overlaps elite cutoff {sel.cutoff_elo:.0f}"
            child = Member(mid, g + 1, "elite", [m.member_id], m.hyperparams, self.store.rel(dst), mutations=[note])
            child.same_weights_as = m.same_weights_as or m.member_id
            child.is_champion = child.same_weights_as == self.state["champion"]["weights_id"]
            self.members[mid] = child
            new_pop.append(mid)
        parents_pool = list(pop)
        k = int(self.config.tournament_size)
        while len(new_pop) < n:
            mid = member_id(g + 1, idx)
            idx += 1
            orng = np.random.default_rng([int(self.config.seed), g, 50, idx])
            tg = torch.Generator().manual_seed(int(orng.integers(2**62)))
            pa = tournament_select(parents_pool, k, orng)
            spec_a, state_a, _ = read_checkpoint_payload(self.store.abs(pa.checkpoint_path))
            muts: list[str] = []
            origin = "mutation"
            parents = [pa.member_id]
            hp = pa.hyperparams
            state = state_a
            if self.config.enable_crossover and len(parents_pool) > 1 and orng.random() < self.opts.crossover_prob:
                others = [m for m in parents_pool if m.member_id != pa.member_id]
                pb_ = tournament_select(others, k, orng)
                spec_b, state_b, _ = read_checkpoint_payload(self.store.abs(pb_.checkpoint_path))
                try:
                    state, frac_a = crossover_weights(spec_a, state_a, spec_b, state_b, orng)
                    hp = hpmod.crossover(pa.hyperparams, pb_.hyperparams, orng)
                    origin = "crossover"
                    parents = [pa.member_id, pb_.member_id]
                    detail = f"per-tensor uniform crossover {pa.member_id} x {pb_.member_id} ({frac_a:.0%} of params from first)"
                    muts.append(detail)
                    self.log_mutation(pb.MutationEvent(member_id=mid, parent_id=pa.member_id, generation=g + 1,
                                                       kind="crossover", detail=detail, magnitude=frac_a))
                except CrossoverError as exc:
                    muts.append(f"crossover refused: {exc}")
                    self.log_mutation(pb.MutationEvent(member_id=mid, parent_id=pa.member_id, generation=g + 1,
                                                       kind="crossover", detail=f"refused: {exc}", magnitude=0.0))
            state, rep = mutate_weights(state, self.config.weight_noise_std, self.config.mutation_strength, tg)
            muts.append(rep.describe())
            self.log_mutation(pb.MutationEvent(member_id=mid, parent_id=pa.member_id, generation=g + 1, kind="weight_noise",
                                               detail=rep.describe(), magnitude=rep.mean_relative_change))
            hp, hev = hpmod.mutate(hp, orng, strength=self.config.mutation_strength,
                                   allow_search=int(self.config.search_simulations) > 0)
            for e in hev:
                muts.append(e.describe())
                self.log_mutation(pb.MutationEvent(member_id=mid, parent_id=pa.member_id, generation=g + 1, kind=e.kind,
                                                   detail=e.describe(), magnitude=e.magnitude))
            model = self.spec.build()
            model.load_state_dict(state)
            dst = self.store.member_path(mid)
            save_checkpoint(dst, model, self.spec, {"run_id": self.run_id, "member_id": mid, "generation": g + 1,
                                                    "parents": parents})
            child = Member(mid, g + 1, origin, parents, hp, self.store.rel(dst), mutations=muts)
            child.same_weights_as = mid
            self.members[mid] = child
            new_pop.append(mid)
            self.state["models_trained"] = int(self.state.get("models_trained", 0)) + 1
        # generation summary
        fits = [m.fitness for m in pop]
        champ = self.state["champion"]
        timings = sc.get("timings", {})
        gs = pb.GenerationSummary(
            generation=g, best_fitness=max(fits) if fits else 0.0, mean_fitness=float(np.mean(fits)) if fits else 0.0,
            best_elo=max(m.elo for m in pop), mean_elo=float(np.mean([m.elo for m in pop])),
            champion_elo=float(champ.get("elo", ELO_ANCHOR)), champion_benchmark_score=float(champ.get("benchmark_score", 0.0)),
            mean_benchmark_score=float(np.mean([m.benchmark_score for m in pop])),
            mean_human_top1=float(np.mean([m.human_top1 for m in pop])),
            mean_train_loss=float(np.mean([m.train_loss for m in pop if m.trained] or [0.0])),
            mean_win_rate=float(np.mean([m.win_rate for m in pop])),
            games_played=int(self.state.get("games_completed", 0)) - int(sc.get("games_at_start", 0)),
            duration_sec=float(sum(timings.values())) + (time.time() - t0),
            champion_id=champ["member_id"], champion_changed=bool(sc.get("champion_changed", False)),
            improved=bool(sc.get("champion_changed", False)),
        )
        self.state.setdefault("generations", []).append(msg_to_dict(gs))
        # per-generation record for reporting (benchmark CI of every member + champion)
        self.state.setdefault("history", []).append({
            "generation": g,
            "members": {m.member_id: {"fitness": m.fitness, "elo": m.elo, "elo_ci": [m.elo_ci_low, m.elo_ci_high],
                                      "benchmark": m.benchmark_score, "benchmark_ci": [m.benchmark_ci_low, m.benchmark_ci_high],
                                      "by_opponent": m.benchmark_by_opponent, "human_top1": m.human_top1,
                                      "human_similarity": m.human_similarity, "tactical": m.tactical_accuracy,
                                      "acpl": m.acpl, "blunder_rate": m.blunder_rate, "origin": m.origin,
                                      "train": m.train_metrics} for m in pop},
            "champion": {k2: champ.get(k2) for k2 in ("member_id", "benchmark_score", "elo", "generation")},
            "champion_benchmark_ci": list(BenchmarkResult.from_dict("c", champ.get("benchmark", {})).ci()),
            "gating": sc.get("gating", {}),
            "timings": timings,
            "throughput": dict(self.state.get("throughput_totals", {})),
        })
        self.state["no_improve"] = 0 if gs.improved else int(self.state.get("no_improve", 0)) + 1
        for m in pop:
            m.alive = False
        for mid in new_pop:
            self.members[mid].alive = True
        self.state["population"] = new_pop
        self.state["generation"] = g + 1
        self.state["scratch"] = {"done": [], "games_at_start": int(self.state.get("games_completed", 0))}
        self.add_timing("selection", time.time() - t0)
        # retention: keep champions (separate dir), every elite, and the last two generations
        keep = {mid for mid, m in self.members.items() if m.is_elite or m.is_champion or m.generation >= g}
        self.store.apply_retention(keep)
        self.save_state()
        self.emit("generation_complete", f"generation {g} complete: champion {champ['member_id']}, "
                  f"best fitness {gs.best_fitness:.3f}, mean benchmark {gs.mean_benchmark_score:.3f}", generation=gs)

    # ═════════════════════════════════════════════ main loop ═══════════════════════════════════
    def should_stop(self) -> str | None:
        g = int(self.state["generation"])
        if self.config.generations and g >= int(self.config.generations):
            return f"reached {self.config.generations} generations"
        if int(self.state.get("no_improve", 0)) >= int(self.config.patience):
            return f"no significant improvement for {self.config.patience} generations (patience)"
        return None

    def run(self) -> pb.RunStatus:
        self.state["state"] = "running"
        if not self.state.get("started_at_ms"):
            self.state["started_at_ms"] = now_ms()
        self.save_state()
        self.write_status(force=True)
        self.emit("status", "run started" if not self.state.get("init_done") else "run resumed")
        try:
            self.control()
            self.init_run()
            phases: list[tuple[str, Callable[[], None]]] = [
                ("train", self.phase_train), ("tournament", self.phase_tournament), ("benchmark", self.phase_benchmark),
                ("metrics", self.phase_metrics), ("fitness", self.phase_fitness), ("gating", self.phase_gating),
            ]
            while True:
                reason = self.should_stop()
                if reason:
                    self.state["state"] = "completed"
                    self._phase = "idle"
                    self._message = reason
                    break
                for name, fn in phases:
                    if not self.phase_done(name):
                        self.control()
                        fn()
                self.control()
                self.phase_selection()
        except (PauseStop, StopRequested):
            self.state["state"] = "stopped"
            self._phase = "idle"
            self._message = "stopped by request; resumable from the last completed phase"
            # do NOT save in-memory partial phase results: state.json already holds the last boundary
            st = self.store.read_state() or self.state
            st["state"] = "stopped"
            st["elapsed_sec"] = self.elapsed()
            self.state = st
            self.members = {k: Member.from_dict(v) for k, v in st.get("members", {}).items()}
            self.store.write_state(st)
            self.write_status(force=True)
            self.emit("status", self._message)
            self.close()
            return self.build_status()
        except Exception as exc:  # noqa: BLE001
            log.exception("evolution run failed")
            st = self.store.read_state() or self.state
            st["state"] = "failed"
            st["error"] = traceback.format_exc()
            self.state = st
            self._phase = "idle"
            self._message = f"failed: {exc}"
            self.store.write_state(st)
            self.write_status(force=True)
            self.emit("log", traceback.format_exc()[-4000:])
            self.emit("status", self._message)
            self.close()
            return self.build_status()
        self.save_state()
        self.write_status(force=True)
        self.emit("status", self._message)
        self.close()
        return self.build_status()


# ═════════════════════════════════════════════ run creation / process entry ═══════════════════
def create_run(settings: Settings, config: pb.EvolutionConfig, seed_checkpoint: Path, run_id: str,
               options: RunOptions | None = None) -> RunStore:
    """Create the run directory with its initial (pending) state. `config` must be normalised."""
    store = RunStore(settings.runs_dir / run_id)
    store.dir.mkdir(parents=True, exist_ok=False)
    loaded = load_checkpoint(seed_checkpoint, device="cpu")
    save_checkpoint(store.seed_path, loaded.model, loaded.spec, {"source": str(seed_checkpoint),
                                                                 "seed_model_id": config.seed_model_id})
    state = {
        "version": 1, "run_id": run_id, "config": msg_to_dict(config), "options": (options or RunOptions()).to_dict(),
        "spec": {"architecture": loaded.spec.architecture, "compact": loaded.spec.compact},
        "state": "pending", "phase": "init", "generation": 0, "created_at_ms": now_ms(), "started_at_ms": 0,
        "elapsed_sec": 0.0, "members": {}, "population": [], "generations": [], "mutations": [],
        "latest_pairings": [], "checkpoints": [], "champion_history": [], "games_completed": 0,
        "models_trained": 0, "no_improve": 0, "scratch": {"done": []},
    }
    store.write_state(state)
    store.clear_control()
    status = pb.RunStatus(run_id=run_id, name=config.run_name, state="pending", total_generations=config.generations,
                          phase="init", started_at_ms=now_ms(), updated_at_ms=now_ms(), config=config,
                          message="starting")
    store.write_status(status, pid=0)
    return store


def configure_process_threads(settings: Settings, options: RunOptions | None = None) -> int:
    n = (options.torch_threads if options and options.torch_threads > 0 else 0) or default_torch_threads(settings)
    configure_torch_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return n


def child_main(run_dir: str, settings_kwargs: dict) -> None:
    """Entry point of the spawned run process."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings(**settings_kwargs)
    store = RunStore(run_dir)
    state = store.read_state() or {}
    configure_process_threads(settings, RunOptions.from_dict(state.get("options")))
    ctl = store.read_control()
    store.write_control(pause=False, stop=False, save_seq=int(ctl.get("save_seq", 0)))
    ctrl = EvolutionController(store, settings, on_champion=None)
    ctrl.run()


def is_active_state(state: str) -> bool:
    return state in ACTIVE_STATES
