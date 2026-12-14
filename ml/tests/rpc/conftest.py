from __future__ import annotations

import time

import grpc
import pytest
import torch

from chess_ml.config import Settings, get_settings
from chess_ml.data.datasets import write_subset
from chess_ml.inference.model_registry import ModelRegistry
from chess_ml.rpc.generated import ml_service_pb2 as pb
from chess_ml.rpc.generated import ml_service_pb2_grpc as pb_grpc
from chess_ml.rpc.server import build_context, create_server

torch.set_num_threads(2)


class FakeEvolutionManager:
    """Implements the EvolutionManager interface contract to test the RPC wiring and status mapping."""

    def __init__(self, settings, registry):
        self.runs: dict[str, pb.RunStatus] = {}
        self.shutdown_called = False

    def default_config(self) -> pb.EvolutionConfig:
        return pb.EvolutionConfig(run_name="default", population_size=8, generations=10)

    def start(self, config: pb.EvolutionConfig) -> pb.RunStatus:
        if config.population_size == 1:
            raise ValueError("population_size must be >= 2")
        if any(r.state == "running" for r in self.runs.values()):
            raise RuntimeError("a run is already active")
        rid = f"run-{len(self.runs) + 1}"
        self.runs[rid] = pb.RunStatus(run_id=rid, name=config.run_name, state="running", config=config,
                                      total_generations=config.generations)
        return self.runs[rid]

    def _get(self, run_id):
        if run_id not in self.runs:
            raise KeyError(f"unknown run {run_id}")
        return self.runs[run_id]

    def pause(self, run_id):
        r = self._get(run_id)
        r.state = "paused"
        return r

    def resume(self, run_id):
        r = self._get(run_id)
        r.state = "running"
        return r

    def stop(self, run_id):
        r = self._get(run_id)
        r.state = "stopped"
        return r

    def save(self, run_id):
        return self._get(run_id)

    def status(self, run_id):
        return self._get(run_id)

    def detail(self, run_id):
        return pb.RunDetail(status=self._get(run_id))

    def list_runs(self):
        return pb.ListRunsResponse(runs=list(self.runs.values()))

    def events(self, run_id, is_active):
        r = self._get(run_id)
        for i in range(3):
            if not is_active():
                return
            yield pb.RunEvent(run_id=run_id, kind="status", ts_ms=int(time.time() * 1000), message=f"e{i}", status=r)

    def hardware(self):
        return pb.HardwareStats(device="cpu", positions_per_sec=10.0, cpu_count=1)

    def shutdown(self):
        self.shutdown_called = True


@pytest.fixture(scope="session")
def rpc_settings(tmp_path_factory):
    root = tmp_path_factory.mktemp("rpc")
    try:
        write_subset(get_settings().processed_dir, root / "data" / "processed", {"train": 512, "val": 160, "test": 160})
    except FileNotFoundError:
        pytest.skip("processed data not present")
    s = Settings(artifacts_dir=root / "artifacts", data_dir=root / "data", device="cpu", batch_window_ms=2.0)
    for d in (s.models_dir, s.jobs_dir, s.runs_dir, s.calibration_path.parent):
        d.mkdir(parents=True, exist_ok=True)
    real = ModelRegistry(get_settings().models_dir)
    rec = real.get(None)
    reg = ModelRegistry(s.models_dir)
    reg.register(real.resolve_path(rec), rec.display_name, copy=False, model_id=rec.model_id, make_default=True)
    return s


@pytest.fixture(scope="session")
def rpc_server(rpc_settings):
    ctx = build_context(rpc_settings, job_mode="thread", evolution_factory=FakeEvolutionManager)
    server, port = create_server(ctx, "127.0.0.1", 0)
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    grpc.channel_ready_future(channel).result(timeout=10)
    yield {"ctx": ctx, "port": port, "inference": pb_grpc.InferenceServiceStub(channel),
           "training": pb_grpc.TrainingServiceStub(channel)}
    channel.close()
    server.stop(1).wait(3)
    ctx.shutdown()
