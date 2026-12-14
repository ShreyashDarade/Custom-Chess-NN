"""gRPC server for the chess ML service.

Run with ``python -m chess_ml.rpc.server`` or ``chess-ml serve`` (``--host``, ``--port``; defaults from
``CHESS_ML_GRPC_HOST`` / ``CHESS_ML_GRPC_PORT``, 127.0.0.1:50051).  SIGINT/SIGTERM trigger a graceful
shutdown: stop accepting RPCs, let in-flight ones finish (grace period), stop the evolution manager
(which checkpoints its run), terminate training jobs and the micro-batcher.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import threading
from concurrent.futures import ThreadPoolExecutor

import grpc

from chess_ml.config import Settings, get_settings
from chess_ml.core.device import configure_torch_threads
from chess_ml.rpc.generated import ml_service_pb2_grpc as pb_grpc
from chess_ml.rpc.servicers import InferenceServicer, ServiceContext, TrainingServicer

log = logging.getLogger("chess_ml.server")

MAX_MESSAGE_BYTES = 64 * 1024 * 1024
SERVER_OPTIONS = [
    ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
    ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
    ("grpc.keepalive_time_ms", 30_000),
    ("grpc.keepalive_timeout_ms", 10_000),
    ("grpc.http2.max_pings_without_data", 0),
    ("grpc.keepalive_permit_without_calls", 1),
]


def serving_threads(settings: Settings) -> int:
    """Intra-op threads for serving. Small-batch inference does not scale past a few threads and degrades
    badly when cores are oversubscribed (see docs/BENCHMARKS.md), so the default is min(4, cpus/2)."""
    if settings.torch_threads > 0:
        return settings.torch_threads
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def build_context(settings: Settings | None = None, job_mode: str = "process", evolution_factory=None,
                  use_batcher: bool = True) -> ServiceContext:
    from chess_ml.inference.calibration import SkillCalibrator
    from chess_ml.inference.engine import InferenceEngine
    from chess_ml.inference.model_registry import ModelRegistry
    from chess_ml.inference.move_selector import MoveSelector
    from chess_ml.training.jobs import JobManager

    settings = settings or get_settings()
    configure_torch_threads(serving_threads(settings))
    registry = ModelRegistry(settings.models_dir)
    engine = InferenceEngine(settings, registry, use_batcher=use_batcher)
    calibrator = SkillCalibrator(settings.calibration_path)
    selector = MoveSelector(engine, calibrator)
    jobs = JobManager(settings, registry, mode=job_mode)
    return ServiceContext(settings=settings, registry=registry, engine=engine, selector=selector,
                          calibrator=calibrator, jobs=jobs, evolution_factory=evolution_factory)


def create_server(ctx: ServiceContext, host: str | None = None, port: int | None = None, max_workers: int = 32
                  ) -> tuple[grpc.Server, int]:
    """Create and start a server; ``port=0`` binds an ephemeral port (returned)."""
    server = grpc.server(ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="grpc"), options=SERVER_OPTIONS)
    pb_grpc.add_InferenceServiceServicer_to_server(InferenceServicer(ctx), server)
    pb_grpc.add_TrainingServiceServicer_to_server(TrainingServicer(ctx), server)
    h = host if host is not None else ctx.settings.grpc_host
    p = ctx.settings.grpc_port if port is None else port
    bound = server.add_insecure_port(f"{h}:{p}")
    if bound == 0:
        raise RuntimeError(f"could not bind gRPC server to {h}:{p}")
    server.start()
    return server, bound


def serve(host: str | None = None, port: int | None = None, settings: Settings | None = None, grace: float = 5.0) -> None:
    settings = settings or get_settings()
    ctx = build_context(settings)
    server, bound = create_server(ctx, host, port)
    log.info("chess-ml gRPC listening on %s:%d (device=%s, default model=%s)", host or settings.grpc_host, bound,
             ctx.engine.device, ctx.registry.default_id())

    def warmup() -> None:
        try:
            ctx.engine.get_model(None)
        except Exception:  # noqa: BLE001
            log.exception("model warm-up failed")
        try:  # construct the evolution manager now so interrupted runs are recovered at boot
            ctx.evolution()
        except Exception as exc:  # noqa: BLE001 - training RPCs will report UNAVAILABLE
            log.warning("evolution manager unavailable: %s", exc)

    threading.Thread(target=warmup, daemon=True).start()

    stopping = threading.Event()

    def on_signal(signum, _frame) -> None:
        log.info("signal %s received: shutting down", signum)
        stopping.set()

    sigs = [signal.SIGINT, signal.SIGTERM] + ([signal.SIGBREAK] if hasattr(signal, "SIGBREAK") else [])  # Windows
    for sig in sigs:
        try:
            signal.signal(sig, on_signal)
        except (ValueError, OSError):  # not in main thread / unsupported on this platform
            pass
    try:
        while not stopping.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        log.info("stopping gRPC server (grace %.1fs)", grace)
        server.stop(grace).wait(grace + 1)
        ctx.shutdown()
        log.info("shutdown complete")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="chess-ml gRPC server")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    serve(args.host, args.port)


if __name__ == "__main__":
    main()
