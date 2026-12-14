"""Final, held-out reporting for an evolution run (NEVER called inside the evolution loop).

This is the only Track B code that opens `test.npz` and the `heldout` puzzle split. It compares the
final champion (and optionally the best final member) with the gen-0 seed:
  * fixed-benchmark score per opponent with 95% CIs (optionally re-measured with more games on the
    run's fixed opening suite, so seed and champion are compared on identical openings);
  * human top-1 (legal-masked) and policy similarity on a TEST subset (players disjoint from train/val);
  * tactical accuracy on the HELD-OUT puzzle split;
  * per-generation history, throughput and phase timings recorded by the controller.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from chess_ml.analysis.behavior_metrics import masked_softmax_np, policy_similarity
from chess_ml.analysis.puzzle_metrics import evaluate_puzzles, load_puzzles
from chess_ml.config import Settings, get_settings
from chess_ml.core.device import configure_torch_threads
from chess_ml.evolution.benchmark_pool import BenchmarkResult, benchmark_games
from chess_ml.evolution.config import RunOptions
from chess_ml.evolution.controller import EvolutionController
from chess_ml.evolution.rating import wilson_interval
from chess_ml.evolution.run_store import RunStore
from chess_ml.evolution.workers import Common, MatchJob, run_match_job
from chess_ml.nn.checkpoint import load_checkpoint
from chess_ml.nn.evaluator import Conditioning, NetworkEvaluator
from chess_ml.selfplay.agents import NeuralAgent
from chess_ml.selfplay.human_data import HumanEvalSet


def _top1_and_policy(model, he: HumanEvalSet) -> tuple[float, np.ndarray]:
    raw = NetworkEvaluator(model, "cpu", max_batch=512).forward_raw(he.boards, he.contexts, he.styles)
    p = masked_softmax_np(raw["policy_logits"], he.legal_idx)
    pred = np.take_along_axis(he.legal_idx, p.argmax(1)[:, None], 1)[:, 0]
    return float((pred == he.policy).mean()), p


def _rebenchmark(store: RunStore, st: dict, settings: Settings, opts: RunOptions, candidates: dict[str, str],
                 games: int, workers: int) -> dict[str, BenchmarkResult]:
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    from chess_ml.evolution.workers import run_job_in_worker

    specs = dict(st["benchmark_pool_specs"])
    specs["seed-frozen"] = f"ckpt:{store.seed_path}"
    common = Common(run_dir=str(store.dir), data_dir=str(settings.data_dir), device="cpu",
                    cond={"elo": opts.play_elo, "opponent_elo": opts.play_elo, "personality": opts.play_personality,
                          "clock_base_sec": 600.0, "clock_increment_sec": 5.0},
                    max_plies=int(st["config"]["max_plies"]), parallel=int(st["config"].get("parallel_games", 64)))
    # a larger fixed suite for the re-measurement (deterministic, independent of the run's RNG use)
    from chess_ml.selfplay.openings import OpeningBook

    book = OpeningBook.load(settings.processed_dir / "opening_tree.json")
    per_opp = max(2, games // max(1, len(specs)))
    lines = book.suite(max(1, per_opp // 2), np.random.default_rng([4242]), max_plies=opts.opening_plies)
    jobs = []
    for i, (name, spec) in enumerate(candidates.items()):
        for j, opp in enumerate(specs):
            g = benchmark_games(name, [opp], 2 * len(lines), lines)
            jobs.append(MatchJob(common, {name: spec, opp: specs[opp]}, g, [4242, i, j], opts.eval_temperature,
                                 stockfish_path=settings.stockfish_path, stockfish_pool=2))
    results: list = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            for out in ex.map(run_job_in_worker, jobs):
                results += out["results"]
    else:
        for job in jobs:
            results += run_match_job(job, control=lambda: None)["results"]
    out: dict[str, BenchmarkResult] = {n: BenchmarkResult(n) for n in candidates}
    for (_g, a, b), rec in EvolutionController.tally(results).items():
        out[a].per_opponent[b] = rec
    return out


def build_report(run_dir: str | Path, settings: Settings | None = None, test_positions: int = 5000,
                 rebenchmark_games: int = 0, workers: int = 1) -> dict[str, Any]:
    settings = settings or get_settings()
    configure_torch_threads(1)
    store = RunStore(run_dir)
    st = store.read_state()
    if st is None:
        raise FileNotFoundError(run_dir)
    opts = RunOptions.from_dict(st.get("options"))
    champ = st["champion"]
    seed_model = load_checkpoint(store.seed_path).model
    champ_model = load_checkpoint(store.abs(champ["checkpoint"])).model
    last = st.get("history", [])[-1] if st.get("history") else None
    best_last = None
    if last:
        best_last = max(last["members"].items(), key=lambda kv: kv[1]["fitness"])[0]
    report: dict[str, Any] = {
        "run_id": st["run_id"], "state": st["state"], "generations": st["generation"],
        "champion": champ["member_id"], "champion_history": st.get("champion_history", []),
        "games_completed": st.get("games_completed", 0), "models_created": st.get("models_trained", 0),
        "elapsed_sec": st.get("elapsed_sec", 0.0), "benchmark_pool": st.get("benchmark_pool", []),
        "throughput": st.get("throughput_totals", {}), "seed_baseline": st.get("seed_baseline", {}),
    }
    tp = report["throughput"]
    if tp.get("seconds"):
        report["throughput"]["positions_per_sec"] = tp["plies"] / tp["seconds"]
        report["throughput"]["games_per_sec"] = tp["games"] / tp["seconds"]
    # per-generation history
    rows = []
    for h in st.get("history", []):
        mems = h["members"]
        best = max(mems.items(), key=lambda kv: kv[1]["fitness"])
        rows.append({
            "generation": h["generation"], "champion": h["champion"]["member_id"],
            "champion_benchmark": h["champion"].get("benchmark_score"), "champion_benchmark_ci": h.get("champion_benchmark_ci"),
            "best_member": best[0], "best_benchmark": best[1]["benchmark"], "best_benchmark_ci": best[1]["benchmark_ci"],
            "best_elo": best[1]["elo"], "best_elo_ci": best[1]["elo_ci"],
            "mean_benchmark": float(np.mean([m["benchmark"] for m in mems.values()])),
            "max_benchmark": float(np.max([m["benchmark"] for m in mems.values()])),
            "mean_human_top1_val": float(np.mean([m["human_top1"] for m in mems.values()])),
            "mean_similarity_val": float(np.mean([m["human_similarity"] for m in mems.values()])),
            "mean_tactical": float(np.mean([m["tactical"] for m in mems.values()])),
            "gating": h.get("gating", {}), "timings": h.get("timings", {}),
        })
    report["history"] = rows
    # held-out TEST human metrics (test.npz is read here and only here)
    test_path = settings.processed_dir / "test.npz"
    if test_path.is_file():
        he = HumanEvalSet.load(test_path, test_positions, seed=99)
        seed_top1, p_seed = _top1_and_policy(seed_model, he)
        champ_top1, p_champ = _top1_and_policy(champ_model, he)
        n = len(he)
        report["test_human"] = {
            "positions": n, "seed_top1": seed_top1, "seed_top1_ci": list(wilson_interval(seed_top1, n)),
            "champion_top1": champ_top1, "champion_top1_ci": list(wilson_interval(champ_top1, n)),
            "champion_similarity_to_seed": policy_similarity(p_champ, p_seed),
        }
        if best_last and best_last != champ["member_id"]:
            m = st["members"][best_last]
            p = store.abs(m["checkpoint_path"])
            if p.exists():
                t1, pb_ = _top1_and_policy(load_checkpoint(p).model, he)
                report["test_human"]["best_final_member"] = best_last
                report["test_human"]["best_final_member_top1"] = t1
                report["test_human"]["best_final_member_similarity_to_seed"] = policy_similarity(pb_, p_seed)
    # held-out puzzles
    held = load_puzzles(settings.raw_dir / "lichess_cc0_puzzles.json", split="heldout")
    if held:
        cond = Conditioning(elo=opts.play_elo, opponent_elo=opts.play_elo, personality=opts.play_personality,
                            clock_base_sec=600.0, clock_increment_sec=5.0)
        s_seed = evaluate_puzzles(NeuralAgent("seed", NetworkEvaluator(seed_model), cond), held)
        s_ch = evaluate_puzzles(NeuralAgent("champ", NetworkEvaluator(champ_model), cond), held)
        report["heldout_puzzles"] = {
            "puzzles": len(held), "seed_accuracy": s_seed.puzzle_accuracy, "champion_accuracy": s_ch.puzzle_accuracy,
            "seed_move_accuracy": s_seed.move_accuracy, "champion_move_accuracy": s_ch.move_accuracy,
        }
    if rebenchmark_games > 0:
        cands = {"seed": f"ckpt:{store.seed_path}"}
        if not champ.get("is_seed"):
            cands["champion"] = f"ckpt:{store.abs(champ['checkpoint'])}"
        if best_last and best_last != champ["member_id"]:
            p = store.abs(st["members"][best_last]["checkpoint_path"])
            if p.exists():
                cands[f"best-final:{best_last}"] = f"ckpt:{p}"
        t0 = time.time()
        res = _rebenchmark(store, st, settings, opts, cands, rebenchmark_games, workers)
        report["rebenchmark"] = {
            "games_per_candidate": rebenchmark_games, "seconds": time.time() - t0,
            "results": {n: {"score": r.score, "ci": list(r.ci()), "per_opponent": r.opponent_scores(),
                            "wdl": r.to_dict()} for n, r in res.items()},
        }
    return report


def to_markdown(rep: dict[str, Any]) -> str:
    lines = [f"### Run `{rep['run_id']}`", ""]
    sb = rep.get("seed_baseline", {})
    lines.append(f"- state: {rep['state']}, generations: {rep['generations']}, games: {rep['games_completed']}, "
                 f"networks created: {rep['models_created']}, wall time: {rep['elapsed_sec'] / 60:.1f} min")
    tp = rep.get("throughput", {})
    if tp.get("seconds"):
        lines.append(f"- game throughput: {tp['positions_per_sec']:.0f} positions/s, {tp['games_per_sec']:.2f} games/s "
                     f"({tp['games']} games, {tp['plies']} plies in {tp['seconds']:.0f} s of game play)")
    lines.append(f"- fixed benchmark pool: {', '.join(rep.get('benchmark_pool', []))}")
    lines.append(f"- seed (gen-0) benchmark: {sb.get('benchmark_score', 0):.3f} "
                 f"[{sb.get('benchmark_ci', [0, 0])[0]:.3f}, {sb.get('benchmark_ci', [0, 0])[1]:.3f}]")
    lines.append(f"- champion: `{rep['champion']}` (promotions: {rep['champion_history'] or 'none'})")
    lines += ["", "| gen | champion | champion bench [95% CI] | best member | best bench [95% CI] | best Elo [95% CI] | mean bench | mean val top-1 | mean sim. | gating |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep.get("history", []):
        ci = r.get("champion_benchmark_ci") or [0, 0]
        g = r.get("gating", {})
        gtxt = ("promoted" if g.get("promote") else "kept") + (f" ({g.get('score', 0):.2f}, LB {g.get('wilson_low', 0):.2f})" if "score" in g else "")
        lines.append(
            f"| {r['generation']} | {r['champion']} | {r['champion_benchmark']:.3f} [{ci[0]:.2f}, {ci[1]:.2f}] | {r['best_member']} | "
            f"{r['best_benchmark']:.3f} [{r['best_benchmark_ci'][0]:.2f}, {r['best_benchmark_ci'][1]:.2f}] | "
            f"{r['best_elo']:.0f} [{r['best_elo_ci'][0]:.0f}, {r['best_elo_ci'][1]:.0f}] | {r['mean_benchmark']:.3f} | "
            f"{r['mean_human_top1_val']:.3f} | {r['mean_similarity_val']:.3f} | {gtxt} |")
    th = rep.get("test_human")
    if th:
        lines += ["", f"- held-out TEST human top-1 ({th['positions']} positions): seed {th['seed_top1']:.3f} "
                  f"[{th['seed_top1_ci'][0]:.3f}, {th['seed_top1_ci'][1]:.3f}] vs champion {th['champion_top1']:.3f} "
                  f"[{th['champion_top1_ci'][0]:.3f}, {th['champion_top1_ci'][1]:.3f}]; champion policy similarity to seed "
                  f"(1 - JS) {th['champion_similarity_to_seed']:.3f}"]
        if "best_final_member" in th:
            lines.append(f"- best final member `{th['best_final_member']}`: test top-1 {th['best_final_member_top1']:.3f}, "
                         f"similarity {th['best_final_member_similarity_to_seed']:.3f}")
    hp = rep.get("heldout_puzzles")
    if hp:
        lines.append(f"- held-out puzzles ({hp['puzzles']}): seed {hp['seed_accuracy']:.3f} vs champion {hp['champion_accuracy']:.3f} "
                     f"(move accuracy {hp['seed_move_accuracy']:.3f} vs {hp['champion_move_accuracy']:.3f})")
    rb = rep.get("rebenchmark")
    if rb:
        lines += ["", f"Re-benchmark on a fresh fixed opening suite ({rb['games_per_candidate']} games per candidate):", "",
                  "| candidate | score [95% CI] | per opponent |", "|---|---|---|"]
        for n, r in rb["results"].items():
            per = ", ".join(f"{o} {s:.2f}" for o, s in r["per_opponent"].items())
            lines.append(f"| {n} | {r['score']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {per} |")
    timings: dict[str, float] = {}
    for r in rep.get("history", []):
        for k, v in r.get("timings", {}).items():
            timings[k] = timings.get(k, 0.0) + v
    if timings:
        n = max(1, len(rep.get("history", [])))
        lines += ["", "Mean time per generation by phase (s): " + ", ".join(f"{k} {v / n:.0f}" for k, v in timings.items())]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Held-out report for an evolution run")
    ap.add_argument("run_dir")
    ap.add_argument("--test-positions", type=int, default=5000)
    ap.add_argument("--rebenchmark-games", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    rep = build_report(a.run_dir, test_positions=a.test_positions, rebenchmark_games=a.rebenchmark_games, workers=a.workers)
    out = Path(a.out) if a.out else Path(a.run_dir) / "report.json"
    out.write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    md = to_markdown(rep)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
