"""Evolutionary task-vector merge: combine the *winning* networks into one, with merge coefficients chosen by
playing games, not by hand.

Method (after Ilharco et al. 2023, "Editing models with task arithmetic", and Akiba et al. 2025, "Evolutionary
optimization of model merging recipes", Nature Machine Intelligence):

* every expert is fine-tuned from the same base, so ``tau_i = theta_i - theta_base`` (its "task vector") lives in
  the base's loss basin (the condition under which weight averaging works; Wortsman et al. 2022);
* the merged network is ``theta_base + sum_i lambda[i, g] * tau_i[g]`` with one coefficient per expert per layer
  group ``g`` (embeddings, conditioning, each transformer block, policy head, value head);
* the coefficients are searched with a separable evolution strategy (diagonal CMA-ES-lite: antithetic Gaussian
  sampling, rank-weighted recombination, step-size adaptation);
* fitness = score vs the base in colour-balanced games + engine-move agreement on held-out engine-labelled
  positions + puzzle accuracy; a candidate that loses more than ``human_tolerance`` human top-1 (at human
  conditioning) is rejected, so the human tiers keep their human play;
* every candidate in a generation plays the same openings with the same seeds (common random numbers), and the
  final pick is re-measured on fresh games before the gate, against the winner's curse.

The result still has to pass the same gate as any challenger (``gating.decide``) on games it never saw.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from chess_ml.analysis.puzzle_metrics import evaluate_puzzles, load_puzzles
from chess_ml.config import Settings, get_settings
from chess_ml.core.device import configure_torch_threads
from chess_ml.evolution.benchmark_pool import benchmark_games
from chess_ml.evolution.controller import EvolutionController
from chess_ml.evolution.gating import decide
from chess_ml.evolution.rating import PairRecord, wilson_interval
from chess_ml.evolution.report import _top1_and_policy
from chess_ml.evolution.workers import Common, MatchJob, run_job_in_worker
from chess_ml.nn.checkpoint import read_checkpoint_payload, save_checkpoint
from chess_ml.nn.evaluator import Conditioning, NetworkEvaluator
from chess_ml.selfplay.agents import NeuralAgent
from chess_ml.selfplay.human_data import HumanEvalSet
from chess_ml.selfplay.openings import OpeningBook

log = logging.getLogger(__name__)

GROUPS = ("embed", "conditioning", "blocks.0", "blocks.1", "blocks.2", "policy", "value")


def group_of(name: str) -> str:
    head = name.split(".")[0]
    if head == "blocks":
        return ".".join(name.split(".")[:2])
    if head in ("cls_token", "position_encoder"):
        return "embed"
    if head in ("cond_to_token", "skill_to_token", "skill_estimator", "behavior_model"):
        return "conditioning"
    if head in ("policy_network", "norm_out"):
        return "policy"
    if head == "value_network":
        return "value"
    return "conditioning"


def task_vectors(base: dict[str, torch.Tensor], experts: list[dict[str, torch.Tensor]]) -> list[dict[str, torch.Tensor]]:
    return [{k: (e[k].float() - v.float()) for k, v in base.items() if v.dtype.is_floating_point} for e in experts]


def merge_state(base: dict[str, torch.Tensor], tvs: list[dict[str, torch.Tensor]], coeffs: np.ndarray,
                groups: tuple[str, ...] = GROUPS) -> dict[str, torch.Tensor]:
    """``coeffs[i, g]`` scales expert i's task vector inside layer group g."""
    gi = {g: j for j, g in enumerate(groups)}
    out: dict[str, torch.Tensor] = {}
    for k, v in base.items():
        if not v.dtype.is_floating_point:
            out[k] = v.clone()
            continue
        j = gi[group_of(k)]
        acc = v.float().clone()
        for i, tv in enumerate(tvs):
            c = float(coeffs[i, j])
            if c != 0.0:
                acc += c * tv[k]
        out[k] = acc.to(v.dtype)
    return out


@dataclass
class MergeConfig:
    population: int = 8                 # candidates per generation (even: antithetic pairs)
    generations: int = 8
    sigma0: float = 0.35
    coeff_min: float = -0.5
    coeff_max: float = 1.5
    games: int = 64                     # per candidate vs the base, per generation
    final_games: int = 400              # fresh games for the gate
    puzzle_limit: int = 300
    engine_positions: int = 4000
    human_positions: int = 4000
    human_tolerance: float = 0.01       # max human top-1 loss vs the base
    play_elo: float = 3200.0            # conditioning of both sides in the fitness games (engine tier)
    workers: int = 6
    max_plies: int = 200
    eval_temperature: float = 0.0
    seed: int = 0


@dataclass
class _Eval:
    coeffs: np.ndarray
    score: float = 0.0
    engine_top1: float = 0.0
    puzzle: float = 0.0
    human_top1: float = 0.0
    fitness: float = -1e9
    games: dict = field(default_factory=dict)


class MergeSearch:
    def __init__(self, base_path: Path, expert_paths: list[Path], work_dir: Path, engine_eval: Path,
                 human_eval: Path, cfg: MergeConfig, settings: Settings | None = None):
        self.s = settings or get_settings()
        self.cfg = cfg
        self.work = work_dir
        self.work.mkdir(parents=True, exist_ok=True)
        self.base_path = Path(base_path)
        self.spec, base_sd, _ = read_checkpoint_payload(self.base_path)
        experts = []
        for p in expert_paths:
            spec, sd, _ = read_checkpoint_payload(p)
            if spec != self.spec:
                raise ValueError(f"{p}: architecture differs from the base; task vectors need one basin")
            experts.append(sd)
        self.expert_paths = [str(p) for p in expert_paths]
        self.base_sd = base_sd
        self.tvs = task_vectors(base_sd, experts)
        self.engine = HumanEvalSet.load(engine_eval, cfg.engine_positions, seed=3)
        self.human = HumanEvalSet.load(human_eval, cfg.human_positions, seed=4)
        self.puzzles = load_puzzles(self.s.raw_dir / "lichess_cc0_puzzles.json", split="fitness",
                                    max_puzzles=cfg.puzzle_limit)
        self.cond = Conditioning(elo=cfg.play_elo, opponent_elo=cfg.play_elo, clock_base_sec=600.0,
                                 clock_increment_sec=5.0)
        self.book = OpeningBook.load(self.s.processed_dir / "opening_tree.json")
        self.common = Common(run_dir=str(self.work), data_dir=str(self.s.data_dir), device="cpu",
                             cond={"elo": cfg.play_elo, "opponent_elo": cfg.play_elo,
                                   "personality": "balanced_tournament", "clock_base_sec": 600.0,
                                   "clock_increment_sec": 5.0},
                             max_plies=cfg.max_plies, parallel=64)
        base_model = self.spec.build()
        base_model.load_state_dict(base_sd)
        base_model.eval()
        self.base_stats = self._static(base_model)
        log.info("base: %s", self.base_stats)

    # ── measurement ─────────────────────────────────────────────────────────────────────────
    def _static(self, model) -> dict[str, float]:
        eng, _ = _top1_and_policy(model, self.engine)
        hum, _ = _top1_and_policy(model, self.human)
        pz = evaluate_puzzles(NeuralAgent("m", NetworkEvaluator(model), self.cond), self.puzzles).puzzle_accuracy
        return {"engine_top1": eng, "human_top1": hum, "puzzle": pz}

    def _write(self, coeffs: np.ndarray, name: str) -> Path:
        model = self.spec.build()
        model.load_state_dict(merge_state(self.base_sd, self.tvs, coeffs))
        model.eval()
        return save_checkpoint(self.work / f"{name}.pt", model, self.spec,
                               {"source": "evolutionary_merge", "coeffs": coeffs.tolist(),
                                "experts": self.expert_paths, "base": str(self.base_path)})

    def play(self, specs: dict[str, str], games: int, seed: int) -> dict[str, PairRecord]:
        """Each named candidate vs the base on the same opening suite and seeds (common random numbers)."""
        lines = self.book.suite(max(1, games // 2), np.random.default_rng([seed, 17]), max_plies=8)
        agents = {"base": f"ckpt:{self.base_path}"}
        agents.update(specs)
        all_games: list = []
        for name in specs:
            all_games += benchmark_games(name, ["base"], 2 * len(lines), lines)
        w = max(1, self.cfg.workers)
        jobs = [MatchJob(self.common, agents, all_games[i::w], [seed, i], self.cfg.eval_temperature)
                for i in range(w) if all_games[i::w]]
        results: list = []
        with ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn")) as ex:
            for out in ex.map(run_job_in_worker, jobs):
                results += out["results"]
        recs: dict[str, PairRecord] = {n: PairRecord(n, "base") for n in specs}
        for (_g, a, _b), r in EvolutionController.tally(results).items():
            recs[a].a_wins += r.a_wins
            recs[a].b_wins += r.b_wins
            recs[a].draws += r.draws
        return recs

    def _fitness(self, ev: _Eval) -> float:
        if ev.human_top1 < self.base_stats["human_top1"] - self.cfg.human_tolerance:
            return -1.0 + ev.human_top1  # infeasible: ranks below every feasible candidate
        return ev.score + (ev.engine_top1 - self.base_stats["engine_top1"]) + \
            (ev.puzzle - self.base_stats["puzzle"])

    # ── search ──────────────────────────────────────────────────────────────────────────────
    def run(self) -> dict[str, Any]:
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        n_exp, n_grp = len(self.tvs), len(GROUPS)
        mean = np.full((n_exp, n_grp), 1.0 / n_exp)
        sigma = np.full((n_exp, n_grp), cfg.sigma0)
        mu = cfg.population // 2
        rank_w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        rank_w /= rank_w.sum()
        history: list[dict] = []
        best: _Eval | None = None
        t0 = time.time()
        for gen in range(cfg.generations):
            half = [rng.standard_normal((n_exp, n_grp)) for _ in range(cfg.population // 2)]
            zs = half + [-z for z in half]
            cands = [np.clip(mean + sigma * z, cfg.coeff_min, cfg.coeff_max) for z in zs]
            if gen == 0:
                cands[-1] = mean.copy()  # always measure the plain average once
            evals = [_Eval(c) for c in cands]
            specs = {}
            for j, ev in enumerate(evals):
                path = self._write(ev.coeffs, f"cand_g{gen}_{j}")
                specs[f"c{j}"] = f"ckpt:{path}"
                model = self.spec.build()
                model.load_state_dict(merge_state(self.base_sd, self.tvs, ev.coeffs))
                model.eval()
                st = self._static(model)
                ev.engine_top1, ev.human_top1, ev.puzzle = st["engine_top1"], st["human_top1"], st["puzzle"]
            recs = self.play(specs, cfg.games, seed=1000 + gen)
            for j, ev in enumerate(evals):
                r = recs[f"c{j}"]
                ev.score = (r.a_wins + 0.5 * r.draws) / max(1, r.games)
                ev.games = {"w": r.a_wins, "d": r.draws, "l": r.b_wins}
                ev.fitness = self._fitness(ev)
            order = sorted(range(len(evals)), key=lambda j: evals[j].fitness, reverse=True)
            elite_z = np.stack([zs[j] for j in order[:mu]])
            step = np.tensordot(rank_w, elite_z, axes=1)
            mean = np.clip(mean + sigma * step, cfg.coeff_min, cfg.coeff_max)
            # separable step-size control: shrink where elites agree, keep exploring elsewhere
            spread = np.sqrt(np.tensordot(rank_w, elite_z ** 2, axes=1))
            sigma = np.clip(sigma * (0.85 + 0.25 * (spread - 1.0)), 0.05, 0.6)
            if best is None or evals[order[0]].fitness > best.fitness:
                best = evals[order[0]]
            row = {"generation": gen, "seconds": round(time.time() - t0, 1),
                   "best": {"fitness": evals[order[0]].fitness, "score": evals[order[0]].score,
                            "engine_top1": evals[order[0]].engine_top1, "puzzle": evals[order[0]].puzzle,
                            "human_top1": evals[order[0]].human_top1, "games": evals[order[0]].games},
                   "mean_coeffs": mean.round(3).tolist(),
                   "mean_score": float(np.mean([e.score for e in evals]))}
            history.append(row)
            log.info("merge gen %d: %s", gen, json.dumps(row["best"]))
            for f in self.work.glob(f"cand_g{gen}_*.pt"):
                f.unlink()
        assert best is not None
        # the search mean is usually more robust than the single luckiest sample: measure both on fresh games
        finalists = {"best_sample": best.coeffs, "search_mean": mean}
        paths = {n: self._write(c, f"final_{n}") for n, c in finalists.items()}
        recs = self.play({n: f"ckpt:{p}" for n, p in paths.items()}, cfg.final_games, seed=99991)
        final: dict[str, Any] = {}
        for n, p in paths.items():
            r = recs[n]
            model = self.spec.build()
            model.load_state_dict(merge_state(self.base_sd, self.tvs, finalists[n]))
            model.eval()
            st = self._static(model)
            sc = (r.a_wins + 0.5 * r.draws) / max(1, r.games)
            final[n] = {"path": str(p), "coeffs": finalists[n].round(3).tolist(), "games": r.games,
                        "w": r.a_wins, "d": r.draws, "l": r.b_wins, "score": sc,
                        "ci95": list(wilson_interval(sc, r.games)), **st,
                        "gate": decide(r, 0.0, 0.0, 0.0).to_dict()}
        report = {"base": str(self.base_path), "experts": self.expert_paths, "groups": list(GROUPS),
                  "config": cfg.__dict__, "base_stats": self.base_stats, "history": history, "final": final,
                  "seconds": time.time() - t0}
        (self.work / "merge_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evolutionary task-vector merge of networks fine-tuned from one base")
    p.add_argument("--base", required=True, help="checkpoint path of the shared base")
    p.add_argument("--experts", nargs="+", required=True, help="checkpoint paths fine-tuned from the base")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--engine-eval", required=True, help="engine-labelled held-out shard (engval_000.npz)")
    p.add_argument("--human-eval", required=True, help="human held-out shard (e.g. v3 val_000.npz)")
    p.add_argument("--population", type=int, default=8)
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--games", type=int, default=64)
    p.add_argument("--final-games", type=int, default=400)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--play-elo", type=float, default=3200.0)
    p.add_argument("--human-tolerance", type=float, default=0.01)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    configure_torch_threads(4)
    cfg = MergeConfig(population=a.population, generations=a.generations, games=a.games,
                      final_games=a.final_games, workers=a.workers, play_elo=a.play_elo,
                      human_tolerance=a.human_tolerance)
    rep = MergeSearch(Path(a.base), [Path(x) for x in a.experts], Path(a.work_dir), Path(a.engine_eval),
                      Path(a.human_eval), cfg).run()
    print(json.dumps({"base_stats": rep["base_stats"], "final": rep["final"]}, indent=2))


if __name__ == "__main__":
    main()
