"""TrainingService: evolution RPCs delegate to ``chess_ml.evolution.manager.EvolutionManager`` (Track B,
imported lazily -> UNAVAILABLE when missing); human-training jobs go to the ``JobManager`` (Track A)."""

from __future__ import annotations

from chess_ml.rpc.generated import ml_service_pb2 as pb
from chess_ml.rpc.generated import ml_service_pb2_grpc as pb_grpc
from chess_ml.rpc.servicers.common import ServiceContext, ServiceUnavailable, local_hardware_stats, rpc_method, stream_method


def _run_id(ref: pb.RunRef) -> str:
    if not ref.run_id:
        raise ValueError("run_id is required")
    return ref.run_id


class TrainingServicer(pb_grpc.TrainingServiceServicer):
    def __init__(self, ctx: ServiceContext):
        self.ctx = ctx

    # ── Track B: evolution ────────────────────────────────────────────────
    @rpc_method
    def GetDefaultEvolutionConfig(self, request, context):
        return self.ctx.evolution().default_config()

    @rpc_method
    def StartEvolution(self, request: pb.EvolutionConfig, context):
        return self.ctx.evolution().start(request)

    @rpc_method
    def PauseRun(self, request: pb.RunRef, context):
        return self.ctx.evolution().pause(_run_id(request))

    @rpc_method
    def ResumeRun(self, request: pb.RunRef, context):
        return self.ctx.evolution().resume(_run_id(request))

    @rpc_method
    def StopRun(self, request: pb.RunRef, context):
        return self.ctx.evolution().stop(_run_id(request))

    @rpc_method
    def SaveRun(self, request: pb.RunRef, context):
        return self.ctx.evolution().save(_run_id(request))

    @rpc_method
    def GetRunStatus(self, request: pb.RunRef, context):
        return self.ctx.evolution().status(_run_id(request))

    @rpc_method
    def GetRunDetail(self, request: pb.RunRef, context):
        return self.ctx.evolution().detail(_run_id(request))

    @rpc_method
    def ListRuns(self, request, context):
        return self.ctx.evolution().list_runs()

    @stream_method
    def StreamRunEvents(self, request: pb.RunRef, context):
        mgr = self.ctx.evolution()
        yield from mgr.events(_run_id(request), context.is_active)

    @rpc_method
    def GetHardwareStats(self, request, context):
        serving_pps = self.ctx.engine.positions_per_sec() if self.ctx.engine is not None else 0.0
        try:
            hs = self.ctx.evolution().hardware()
        except ServiceUnavailable:
            return local_hardware_stats(self.ctx.engine.device, serving_pps)
        # evolution throughput (its own evaluators) + live serving throughput of this process
        hs.positions_per_sec = float(hs.positions_per_sec) + float(serving_pps)
        return hs

    # ── Track A: human-move training jobs ─────────────────────────────────
    @rpc_method
    def StartHumanTraining(self, request: pb.HumanTrainingConfig, context):
        return self.ctx.jobs.start(request)

    @rpc_method
    def GetJob(self, request: pb.JobRef, context):
        if not request.job_id:
            raise ValueError("job_id is required")
        return self.ctx.jobs.get(request.job_id)

    @rpc_method
    def ListJobs(self, request, context):
        return self.ctx.jobs.list()
