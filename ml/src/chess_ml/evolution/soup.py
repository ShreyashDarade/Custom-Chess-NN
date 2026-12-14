"""Greedy weight soup of an evolution run's winning members, validated and gated before use.

Every member of a run descends from the same seed checkpoint by gradient training, mutation and crossover,
so their weights stay in one basin and can be averaged tensor by tensor (a "model soup",
Wortsman et al. 2022). Blind averaging of every member can hurt, so the soup is built greedily:

1. Candidates are members whose fixed-benchmark score beat the seed's (they *won* more than the seed
   against the fixed opponent pool), ranked by benchmark score, then tournament Elo.
2. Start from the best candidate. Add each next candidate to the average only if the soup's validation
   score does not drop. The validation score is fitness-split puzzle accuracy plus val.npz human top-1:
   both are deterministic and neither uses the test split or the held-out puzzles.
3. The finished soup must then *win*: it plays the run's champion head to head and the fixed benchmark
   pool, and passes the same gate as any challenger (Wilson 95% lower bound > 0.5 and no benchmark
   regression). Only then is it registered as a model. Held-out test metrics are reported for the
   record, never used for a decision.

    python -m chess_ml.evolution.soup artifacts/runs/<run_id> [--max-ingredients 8] [--h2h-games 200]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from chess_ml.analysis.puzzle_metrics import evaluate_puzzles, load_puzzles
from chess_ml.config import Settings, get_settings
from chess_ml.core.device import configure_torch_threads
from chess_ml.evolution.config import RunOptions
from chess_ml.evolution.controller import EvolutionController
from chess_ml.evolution.gating import decide
from chess_ml.evolution.rating import PairRecord, wilson_interval
from chess_ml.evolution.report import _rebenchmark, _top1_and_policy
from chess_ml.evolution.run_store import RunStore, write_json_atomic
from chess_ml.evolution.workers import Common, MatchJob, run_job_in_worker, run_match_job
from chess_ml.nn.checkpoint import load_checkpoint, read_checkpoint_payload, save_checkpoint
from chess_ml.nn.evaluator import Conditioning, NetworkEvaluator
from chess_ml.selfplay.agents import NeuralAgent
from chess_ml.selfplay.human_data import HumanEvalSet


def average_state_dicts(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Uniform average of floating-point tensors; integer buffers are taken from the first state."""
    out: dict[str, torch.Tensor] = {}
    for k, v in states[0].items():
        if v.dtype.is_floating_point:
            out[k] = torch.stack([s[k].float() for s in states]).mean(0).to(v.dtype)
        else:
            out[k] = v.clone()
    return out


def winning_candidates(st: dict, store: RunStore) -> list[dict[str, Any]]:
    """Members (with a checkpoint on disk) whose benchmark score beat the seed's, best first."""
    seed_bench = float(st.get("seed_baseline", {}).get("benchmark_score", 0.0))
    best_by_weights: dict[str, dict[str, Any]] = {}
    for m in st.get("members", {}).values():
        games = m.get("wins", 0) + m.get("draws", 0) + m.get("losses", 0)
        path = store.abs(m.get("checkpoint_path", "")) if m.get("checkpoint_path") else None
        if not path or not path.exists() or games == 0 or m.get("benchmark_score", 0.0) <= seed_bench:
            continue
        # elite copies hold identical weights: count each set of weights once, keeping its best evaluation
        wid = m.get("same_weights_as") or m["member_id"]
        cand = {"member_id": m["member_id"], "weights_id": wid, "path": path, "benchmark": m["benchmark_score"],
                "elo": m.get("elo", 0.0), "generation": m["generation"]}
        prev = best_by_weights.get(wid)
        if prev is None or (cand["benchmark"], cand["elo"]) > (prev["benchmark"], prev["elo"]):
            best_by_weights[wid] = cand
    out = sorted(best_by_weights.values(), key=lambda c: (c["benchmark"], c["elo"]), reverse=True)
    return out


class _Validator:
    """Deterministic validation score: fitness-split puzzle accuracy + val human top-1."""

    def __init__(self, settings: Settings, opts: RunOptions, val_positions: int, puzzle_limit: int):
        self.he = HumanEvalSet.load(settings.processed_dir / "val.npz", val_positions, seed=7)
        self.puzzles = load_puzzles(settings.raw_dir / "lichess_cc0_puzzles.json", split="fitness",
                                    max_puzzles=puzzle_limit)
        self.cond = Conditioning(elo=opts.play_elo, opponent_elo=opts.play_elo, personality=opts.play_personality,
                                 clock_base_sec=600.0, clock_increment_sec=5.0)

    def __call__(self, model) -> dict[str, float]:
        top1, _ = _top1_and_policy(model, self.he)
        pz = evaluate_puzzles(NeuralAgent("cand", NetworkEvaluator(model), self.cond), self.puzzles)
        return {"val_top1": top1, "puzzle_accuracy": pz.puzzle_accuracy, "score": top1 + pz.puzzle_accuracy}


def _head_to_head(store: RunStore, st: dict, settings: Settings, opts: RunOptions, a: str, b: str,
                  games: int, workers: int) -> PairRecord:
    """Colour-balanced games a vs b on the run's opening book, spread over worker processes."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from chess_ml.evolution.benchmark_pool import benchmark_games
    from chess_ml.selfplay.openings import OpeningBook

    common = Common(run_dir=str(store.dir), data_dir=str(settings.data_dir), device="cpu",
                    cond={"elo": opts.play_elo, "opponent_elo": opts.play_elo, "personality": opts.play_personality,
                          "clock_base_sec": 600.0, "clock_increment_sec": 5.0},
                    max_plies=int(st["config"]["max_plies"]), parallel=int(st["config"].get("parallel_games", 64)))
    book = OpeningBook.load(settings.processed_dir / "opening_tree.json")
    lines = book.suite(max(1, games // 2), np.random.default_rng([5151]), max_plies=opts.opening_plies)
    all_games = benchmark_games("soup", ["opponent"], 2 * len(lines), lines)
    chunks = max(1, workers)
    jobs = [MatchJob(common, {"soup": a, "opponent": b}, all_games[i::chunks], [5151, i], opts.eval_temperature)
            for i in range(chunks) if all_games[i::chunks]]
    results: list = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            for out in ex.map(run_job_in_worker, jobs):
                results += out["results"]
    else:
        for job in jobs:
            results += run_match_job(job, control=lambda: None)["results"]
    rec = PairRecord("soup", "opponent")
    for r in EvolutionController.tally(results).values():
        rec.a_wins += r.a_wins
        rec.b_wins += r.b_wins
        rec.draws += r.draws
    return rec


def build_soup(run_dir: str | Path, settings: Settings | None = None, max_ingredients: int = 8,
               val_positions: int = 2000, puzzle_limit: int = 300, h2h_games: int = 200,
               benchmark_games_n: int = 160, workers: int = 4, register: bool = True,
               test_positions: int = 5000) -> dict[str, Any]:
    settings = settings or get_settings()
    configure_torch_threads(1)
    store = RunStore(run_dir)
    st = store.read_state()
    if st is None:
        raise FileNotFoundError(run_dir)
    opts = RunOptions.from_dict(st.get("options"))
    seed_spec, _, _ = read_checkpoint_payload(store.seed_path)
    cands = [c for c in winning_candidates(st, store) if read_checkpoint_payload(c["path"])[0] == seed_spec]
    cands = cands[: max(1, 3 * max_ingredients)]
    report: dict[str, Any] = {"run_id": st["run_id"], "candidates": [
        {k: (str(v) if isinstance(v, Path) else v) for k, v in c.items()} for c in cands]}
    if not cands:
        report["result"] = "no member beat the seed on the fixed benchmark; nothing to combine"
        return report

    t0 = time.time()
    validate = _Validator(settings, opts, val_positions, puzzle_limit)
    states = {c["member_id"]: read_checkpoint_payload(c["path"])[1] for c in cands}
    # greedy soup
    ingredients = [cands[0]["member_id"]]
    soup_model = seed_spec.build()
    soup_model.load_state_dict(states[ingredients[0]])
    soup_model.eval()
    best = validate(soup_model)
    steps = [{"member_id": ingredients[0], "accepted": True, **best}]
    for c in cands[1:]:
        if len(ingredients) >= max_ingredients:
            break
        trial = seed_spec.build()
        trial.load_state_dict(average_state_dicts([states[m] for m in ingredients + [c["member_id"]]]))
        trial.eval()
        v = validate(trial)
        ok = v["score"] >= best["score"]
        steps.append({"member_id": c["member_id"], "accepted": ok, **v})
        if ok:
            ingredients.append(c["member_id"])
            best, soup_model = v, trial
    report["greedy_steps"] = steps
    report["ingredients"] = ingredients
    report["soup_validation"] = best
    report["seed_validation"] = validate(load_checkpoint(store.seed_path).model)

    soup_dir = store.dir / "soup"
    soup_path = save_checkpoint(soup_dir / "soup.pt", soup_model, seed_spec,
                                {"source": "evolution_soup", "run_id": st["run_id"], "ingredients": ingredients,
                                 "validation": best})

    # it has to win: head-to-head vs the champion, then the fixed benchmark pool
    champ = st["champion"]
    champ_path = store.abs(champ["checkpoint"])
    h2h = _head_to_head(store, st, settings, opts, f"ckpt:{soup_path}", f"ckpt:{champ_path}", h2h_games, workers)
    bench = _rebenchmark(store, st, settings, opts, {"soup": f"ckpt:{soup_path}", "champion": f"ckpt:{champ_path}"},
                         benchmark_games_n, workers)
    gate = decide(h2h, bench["soup"].score, bench["champion"].score, float(st["config"]["min_promotion_margin"]))
    score = (h2h.a_wins + 0.5 * h2h.draws) / max(1, h2h.games)
    report["head_to_head_vs_champion"] = {"champion": champ["member_id"], "games": h2h.games, "wins": h2h.a_wins,
                                          "draws": h2h.draws, "losses": h2h.b_wins, "score": score,
                                          "ci95": list(wilson_interval(score, h2h.games))}
    report["benchmark"] = {n: {"score": r.score, "ci": list(r.ci()), "per_opponent": r.opponent_scores()}
                           for n, r in bench.items()}
    report["gate"] = gate.to_dict()

    # held-out record (never used for any decision above)
    test_path = settings.processed_dir / "test.npz"
    if test_path.is_file():
        he = HumanEvalSet.load(test_path, test_positions, seed=99)
        report["test_human_top1"] = {
            "soup": _top1_and_policy(soup_model, he)[0],
            "champion": _top1_and_policy(load_checkpoint(champ_path).model, he)[0],
            "seed": _top1_and_policy(load_checkpoint(store.seed_path).model, he)[0],
        }
    held = load_puzzles(settings.raw_dir / "lichess_cc0_puzzles.json", split="heldout")
    if held:
        def acc(m):
            return evaluate_puzzles(NeuralAgent("x", NetworkEvaluator(m), validate.cond), held).puzzle_accuracy
        report["heldout_puzzles"] = {"soup": acc(soup_model), "champion": acc(load_checkpoint(champ_path).model),
                                     "seed": acc(load_checkpoint(store.seed_path).model), "puzzles": len(held)}

    if gate.promote and register:
        from chess_ml.inference.model_registry import ModelRegistry

        rec = ModelRegistry(settings.models_dir).register(
            soup_path, f"Evolution soup {st['run_id']}", source="evolution_soup", run_id=st["run_id"],
            generation=int(st.get("generation", 0)), human_top1=best["val_top1"], parent_ids=ingredients,
            metrics={"h2h_score_vs_champion": score, "benchmark": bench["soup"].score,
                     "puzzle_accuracy_val": best["puzzle_accuracy"]},
            model_id=f"evo-soup-{st['run_id']}", make_default=False)
        report["registered_model_id"] = rec.model_id
    report["result"] = gate.reason
    report["seconds"] = time.time() - t0
    write_json_atomic(soup_dir / "soup_report.json", report)
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--max-ingredients", type=int, default=8)
    ap.add_argument("--val-positions", type=int, default=2000)
    ap.add_argument("--puzzle-limit", type=int, default=300)
    ap.add_argument("--h2h-games", type=int, default=200)
    ap.add_argument("--benchmark-games", type=int, default=160)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-register", action="store_true")
    a = ap.parse_args(argv)
    rep = build_soup(a.run_dir, max_ingredients=a.max_ingredients, val_positions=a.val_positions,
                     puzzle_limit=a.puzzle_limit, h2h_games=a.h2h_games, benchmark_games_n=a.benchmark_games,
                     workers=a.workers, register=not a.no_register)
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
