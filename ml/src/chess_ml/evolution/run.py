"""Command-line runner for evolution experiments (blocking, in this process).

    python -m chess_ml.evolution.run --population 6 --generations 5 --workers 4 ...
    python -m chess_ml.evolution.run --resume <run_id>

Every pb.EvolutionConfig field is a flag (zero / omitted = default); internal RunOptions are
exposed as --opt-<name>. Prints the run status and writes the held-out report when finished.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import fields

from chess_ml.config import get_settings
from chess_ml.evolution.config import RunOptions
from chess_ml.evolution.manager import run_evolution_blocking
from chess_ml.evolution.report import build_report, to_markdown
from chess_ml.rpc.generated import ml_service_pb2 as pb

CONFIG_FLAGS = {
    "run_name": str, "population_size": int, "generations": int, "tournament_games": int,
    "selfplay_games_per_member": int, "benchmark_games": int, "elite_count": int, "tournament_size": int,
    "mutation_strength": float, "weight_noise_std": float, "learning_rate": float, "human_loss_weight": float,
    "kl_anchor_weight": float, "seed_model_id": str, "patience": int, "max_plies": int, "parallel_games": int,
    "search_simulations": int, "device": str, "seed": int, "min_promotion_margin": float, "gating_games": int,
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, typ in CONFIG_FLAGS.items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=typ, default=None)
    ap.add_argument("--population", type=int, default=None, help="alias of --population-size")
    ap.add_argument("--no-crossover", action="store_true")
    ap.add_argument("--no-stockfish-metrics", action="store_true")
    for f in fields(RunOptions):
        if f.name == "stockfish_levels":
            ap.add_argument("--opt-stockfish-levels", type=str, default=None, help="comma separated")
            continue
        ap.add_argument(f"--opt-{f.name.replace('_', '-')}", type=type(f.default), default=None)
    ap.add_argument("--workers", type=int, default=None, help="alias of --opt-workers")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--resume", default=None, metavar="RUN_ID")
    ap.add_argument("--report-test-positions", type=int, default=5000)
    ap.add_argument("--report-rebenchmark-games", type=int, default=0)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = pb.EvolutionConfig(enable_crossover=not a.no_crossover, use_stockfish_metrics=not a.no_stockfish_metrics)
    for name in CONFIG_FLAGS:
        v = getattr(a, name)
        if v is not None:
            setattr(cfg, name, v)
    if a.population is not None:
        cfg.population_size = a.population
    opts = RunOptions()
    for f in fields(RunOptions):
        v = getattr(a, f"opt_{f.name}")
        if v is None:
            continue
        if f.name == "stockfish_levels":
            v = tuple(int(x) for x in str(v).split(",") if x.strip())
        setattr(opts, f.name, v)
    if a.workers is not None:
        opts.workers = a.workers
    settings = get_settings()
    if a.resume:
        status = run_evolution_blocking(cfg, settings, run_id=a.resume, resume=True)
    else:
        status = run_evolution_blocking(cfg, settings, options=opts, run_id=a.run_id)
    print(json.dumps({"run_id": status.run_id, "state": status.state, "generation": status.current_generation,
                      "games": status.games_completed, "champion": status.champion_id, "message": status.message}))
    if status.state == "completed":
        rep = build_report(settings.runs_dir / status.run_id, settings, test_positions=a.report_test_positions,
                           rebenchmark_games=a.report_rebenchmark_games, workers=max(1, opts.workers))
        out = settings.runs_dir / status.run_id / "report.json"
        out.write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
        md = to_markdown(rep)
        out.with_suffix(".md").write_text(md, encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()
