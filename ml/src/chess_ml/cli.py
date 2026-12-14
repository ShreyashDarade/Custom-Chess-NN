"""``chess-ml`` command line: serve | ingest | train-human | evaluate | evolve | benchmark | calibrate."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path


def _setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def cmd_serve(args) -> int:
    from chess_ml.rpc.server import serve

    serve(args.host, args.port)
    return 0


def cmd_ingest(args) -> int:
    from chess_ml.config import get_settings
    from chess_ml.data.pgn_pipeline import PipelineConfig, run_pipeline

    s = get_settings()
    inputs = args.input or [str(s.raw_dir / "lichess_cc0_human_sample.pgn")]
    overrides = json.loads(Path(args.split_overrides).read_text(encoding="utf-8")) if args.split_overrides else {}
    cfg = PipelineConfig(input_paths=inputs, output_dir=args.output or str(s.processed_dir / "v2"),
                         max_games=args.max_games, position_sample_rate=args.sample_rate, workers=args.workers,
                         shard_size=args.shard_size, min_plies=args.min_plies, require_clocks=not args.allow_missing_clocks,
                         split_overrides=overrides, seed=args.seed)
    manifest = run_pipeline(cfg, progress=lambda stage, n: print(f"[ingest] {stage}: {n}", flush=True))
    print(json.dumps({k: manifest[k] for k in ("games_parsed", "games_accepted", "duplicates_removed", "positions_train",
                                               "positions_val", "positions_test", "player_style_counts", "seconds")}, indent=2))
    return 0


def cmd_train_human(args) -> int:
    from chess_ml.config import get_settings
    from chess_ml.inference.model_registry import ModelRegistry

    s = get_settings()
    if args.job_dir:  # spawned by the JobManager
        from chess_ml.training.jobs import run_job

        st = run_job(args.job_dir, s)
        return 0 if st.get("state") == "completed" else 1
    from chess_ml.training.trainer import TrainConfig, Trainer

    cfg = TrainConfig(architecture=args.architecture, compact=not args.full_size, epochs=args.epochs,
                      batch_size=args.batch_size, learning_rate=args.lr, max_positions=args.max_positions,
                      device=args.device, num_threads=args.threads, init_model_id=args.init_model or "",
                      data_dir=args.data_dir or "", model_id=args.model_id or "", display_name=args.display_name or "",
                      make_default=args.make_default, compare_model_id=args.compare_model or "",
                      max_train_seconds=args.max_seconds, run_name=args.run_name or "", eval_every_steps=args.eval_every,
                      val_max_positions=args.val_positions, test_max_positions=args.test_positions)

    def progress(ev):
        m = ev.get("metrics") or {}
        keep = {k: round(v, 4) for k, v in m.items() if isinstance(v, float) and k in (
            "total", "policy", "positions_per_sec", "val_masked_policy_nll", "val_masked_top1", "masked_top1", "top1")}
        print(f"[{time.strftime('%H:%M:%S')}] {ev.get('stage')} progress={ev.get('progress', 0):.3f} {keep}", flush=True)

    res = Trainer(cfg, s, ModelRegistry(s.models_dir), progress=progress).run()
    print(json.dumps({"model_id": res.model_id, "made_default": res.made_default, "train_seconds": res.train_seconds,
                      "test": res.test_metrics, "baseline_test": res.baseline_test_metrics}, indent=2, default=float))
    return 0


def cmd_evaluate(args) -> int:
    from chess_ml.config import get_settings
    from chess_ml.core.device import configure_torch_threads, resolve_device
    from chess_ml.data.datasets import ShardedDataset
    from chess_ml.inference.model_registry import ModelRegistry
    from chess_ml.training.trainer import evaluate_model, resolve_data_dir

    s = get_settings()
    configure_torch_threads(args.threads)
    reg = ModelRegistry(s.models_dir)
    dev = resolve_device(args.device)
    data_dir = resolve_data_dir(args.data_dir or "", s)
    ds = ShardedDataset.from_dir(data_dir, args.split, max_positions=args.max_positions, seed=2)
    out = {}
    for mid in args.model_id:
        model = reg.load_model(mid, device=dev).model
        t0 = time.time()
        metrics, _ = evaluate_model(model, ds, dev, args.batch_size)
        metrics["eval_seconds"] = round(time.time() - t0, 1)
        out[mid] = metrics
        if args.update_registry and args.split == "test":
            reg.update_metrics(mid, human_top1=float(metrics.get("masked_top1", metrics["top1"])),
                               **{f"test_{k}": float(v) for k, v in metrics.items()
                                  if k in ("top1", "masked_top1", "policy_nll", "masked_policy_nll", "top3", "masked_top3")})
    print(json.dumps({"data_dir": str(data_dir), "split": args.split, "positions": len(ds), "results": out}, indent=2))
    return 0


def cmd_evolve(args) -> int:
    from google.protobuf import json_format

    from chess_ml.rpc.generated import ml_service_pb2 as pb

    try:
        from chess_ml.evolution.manager import run_evolution_blocking
    except ImportError as exc:
        print(f"evolution module unavailable: {exc}", file=sys.stderr)
        return 2
    cfg = pb.EvolutionConfig()
    if args.config:
        text = Path(args.config).read_text(encoding="utf-8") if Path(args.config).exists() else args.config
        json_format.Parse(text, cfg)
    result = run_evolution_blocking(cfg)
    if result is not None:
        try:
            print(json_format.MessageToJson(result, preserving_proto_field_name=True))
        except Exception:  # noqa: BLE001 - result may not be a proto message
            print(result)
    return 0


def cmd_benchmark(args) -> int:
    from chess_ml.inference.benchmark import run_benchmarks

    res = run_benchmarks(model_id=args.model_id or None, quick=args.quick, update_docs=not args.no_docs,
                         clients=args.clients, threads=args.threads or None)
    print(json.dumps(res["summary"], indent=2))
    print(f"results written to {res['path']}")
    return 0


def cmd_calibrate(args) -> int:
    from chess_ml.config import get_settings
    from chess_ml.inference.calibration import SkillCalibrator, calibrate_against_stockfish
    from chess_ml.inference.engine import InferenceEngine
    from chess_ml.inference.model_registry import ModelRegistry
    from chess_ml.inference.move_selector import MoveSelector, all_tier_ids

    s = get_settings()
    cal = SkillCalibrator(s.calibration_path)
    if args.reset:
        cal.reset()
    if args.show or not s.stockfish_path:
        if not s.stockfish_path and not args.show:
            print("Stockfish not found (set STOCKFISH_PATH or run scripts/setup_stockfish.py)", file=sys.stderr)
        print(json.dumps({t: {"current": cal.current(t), "performance": cal.performance(t)} for t in all_tier_ids()}, indent=2))
        return 0 if args.show else 2
    engine = InferenceEngine(s, ModelRegistry(s.models_dir), use_batcher=False)
    selector = MoveSelector(engine, cal)
    tiers = args.tiers.split(",") if args.tiers else all_tier_ids()
    summary = calibrate_against_stockfish(selector, cal, s.stockfish_path, tiers, games_per_tier=args.games,
                                          movetime_ms=args.movetime, model_id=args.model_id or None)
    out = s.artifacts_dir / "calibration" / f"stockfish_calibration_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="chess-ml", description="Neural chess ML service")
    ap.add_argument("--log-level", default="INFO")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("serve", help="run the gRPC server")
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("ingest", help="PGN(.zst) -> npz shards + opening tree")
    p.add_argument("--input", nargs="*", help="PGN files (default: data/raw/lichess_cc0_human_sample.pgn)")
    p.add_argument("--output", default=None, help="output dir (default: data/processed/v2)")
    p.add_argument("--max-games", type=int, default=0)
    p.add_argument("--sample-rate", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--shard-size", type=int, default=50_000)
    p.add_argument("--min-plies", type=int, default=10)
    p.add_argument("--allow-missing-clocks", action="store_true")
    p.add_argument("--split-overrides", default=None, help="JSON {username: split} pinning players to splits")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("train-human", help="Track A supervised training")
    p.add_argument("--job-dir", default=None, help=argparse.SUPPRESS)
    p.add_argument("--architecture", default="transformer", choices=["resnet", "transformer", "hybrid"])
    p.add_argument("--full-size", action="store_true", help="non-compact network")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--max-positions", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--init-model", default="", help="registry model id to fine-tune from")
    p.add_argument("--data-dir", default="")
    p.add_argument("--model-id", default="")
    p.add_argument("--display-name", default="")
    p.add_argument("--make-default", default="never", choices=["never", "always", "if_better"])
    p.add_argument("--compare-model", default="", help="baseline model evaluated on the same test split")
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--run-name", default="")
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--val-positions", type=int, default=8000)
    p.add_argument("--test-positions", type=int, default=0)
    p.set_defaults(fn=cmd_train_human)

    p = sub.add_parser("evaluate", help="held-out metrics for registry model ids")
    p.add_argument("model_id", nargs="+")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--data-dir", default="")
    p.add_argument("--max-positions", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--update-registry", action="store_true")
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("evolve", help="run a Track B evolution run in the foreground")
    p.add_argument("--config", default=None, help="EvolutionConfig as JSON (file path or inline)")
    p.set_defaults(fn=cmd_evolve)

    p = sub.add_parser("benchmark", help="inference latency/throughput benchmarks")
    p.add_argument("--model-id", default="")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no-docs", action="store_true", help="do not update docs/BENCHMARKS.md")
    p.add_argument("--clients", type=int, default=16)
    p.add_argument("--threads", type=int, default=0, help="intra-op threads (default: serving default)")
    p.set_defaults(fn=cmd_benchmark)

    p = sub.add_parser("calibrate", help="calibrate tiers vs Stockfish UCI_LimitStrength / show calibration")
    p.add_argument("--tiers", default="")
    p.add_argument("--games", type=int, default=10)
    p.add_argument("--movetime", type=int, default=50, help="Stockfish ms per move")
    p.add_argument("--model-id", default="")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--show", action="store_true")
    p.set_defaults(fn=cmd_calibrate)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.log_level)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
