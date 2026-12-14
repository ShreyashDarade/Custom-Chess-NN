"""End-to-end gRPC tests against an in-process server on an ephemeral port."""

from __future__ import annotations

import threading
import time

import chess
import grpc
import pytest

import chess_ml
from chess_ml.core.profiles import PERSONALITIES, SKILL_TIERS
from chess_ml.rpc.generated import ml_service_pb2 as pb
from chess_ml.rpc.generated import ml_service_pb2_grpc as pb_grpc
from chess_ml.rpc.server import build_context, create_server

ITALIAN = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"]


def _code(fn, *a, **kw):
    with pytest.raises(grpc.RpcError) as ei:
        fn(*a, **kw)
    return ei.value.code()


def test_health(rpc_server, rpc_settings):
    h = rpc_server["inference"].Health(pb.Empty(), timeout=10)
    assert h.status == "ok" and h.device == "cpu" and h.version == chess_ml.__version__
    assert h.default_model_id == rpc_server["ctx"].registry.default_id()
    assert isinstance(h.stockfish_available, bool)


def test_list_and_set_default_model(rpc_server):
    inf, reg = rpc_server["inference"], rpc_server["ctx"].registry
    resp = inf.ListModels(pb.Empty())
    default = resp.default_model_id
    assert any(m.model_id == default and m.is_default for m in resp.models)
    m = next(m for m in resp.models if m.model_id == default)
    assert m.architecture in ("transformer", "resnet", "hybrid") and m.parameters > 0 and m.source
    rec = reg.get(default)
    if "alt-model" not in {r.model_id for r in reg.list()}:
        reg.register(reg.resolve_path(rec), "Alt", copy=False, model_id="alt-model")
    out = inf.SetDefaultModel(pb.ModelRef(model_id="alt-model"))
    assert out.default_model_id == "alt-model" and inf.Health(pb.Empty()).default_model_id == "alt-model"
    inf.SetDefaultModel(pb.ModelRef(model_id=default))
    assert _code(inf.SetDefaultModel, pb.ModelRef(model_id="nope")) == grpc.StatusCode.NOT_FOUND
    assert _code(inf.SetDefaultModel, pb.ModelRef()) == grpc.StatusCode.INVALID_ARGUMENT


def test_opponent_catalog(rpc_server):
    cat = rpc_server["inference"].GetOpponentCatalog(pb.Empty())
    assert [t.id for t in cat.tiers] == [t["id"] for t in SKILL_TIERS]
    sims = [t.search_simulations for t in cat.tiers]
    temps = [t.temperature for t in cat.tiers]
    assert sims[0] == 0 and sims[-1] >= 64 and sims == sorted(sims)
    assert temps == sorted(temps, reverse=True)
    for t in cat.tiers:
        assert t.elo_min < t.default_elo < t.elo_max and t.conditioning_elo > 0
    assert [p.id for p in cat.personalities] == list(PERSONALITIES)
    assert all(p.label and p.description for p in cat.personalities)


def test_select_move_legal_all_tiers(rpc_server):
    inf = rpc_server["inference"]
    board = chess.Board()
    for u in ITALIAN:
        board.push_uci(u)
    for i, tier in enumerate(t["id"] for t in SKILL_TIERS):
        req = pb.SelectMoveRequest(fen=board.fen(), uci_history=ITALIAN, profile_id=tier, seed=11 + i,
                                   conditioning=pb.PlayerConditioning(personality=PERSONALITIES[i], clock_base_ms=180_000,
                                                                      clock_increment_ms=2000, remaining_ms=150_000))
        r = inf.SelectMove(req, timeout=60)
        assert chess.Move.from_uci(r.uci) in board.legal_moves
        assert r.san == board.san(chess.Move.from_uci(r.uci))
        assert 0 < len(r.candidates) <= 8
        probs = [c.probability for c in r.candidates]
        assert probs == sorted(probs, reverse=True)
        assert abs(r.eval.win + r.eval.draw + r.eval.loss - 1) < 1e-4
        assert r.eval.expected_score == pytest.approx(r.eval.win + 0.5 * r.eval.draw, abs=1e-5)
        assert r.think_time_ms > 0 and r.inference_ms > 0 and r.model_id
        base = "policy" if tier in ("beginner", "casual") else "policy+search"
        assert r.decision_source in (base, base + "+guard")
        if r.decision_source.startswith("policy+search"):
            assert sum(c.visits for c in r.candidates) > 0


def test_select_move_seeded_determinism_and_defaults(rpc_server):
    inf = rpc_server["inference"]
    req = pb.SelectMoveRequest(fen=chess.STARTING_FEN, profile_id="casual", seed=99)
    assert inf.SelectMove(req).uci == inf.SelectMove(req).uci
    # empty profile -> derived from target_elo; untimed conditioning defaults
    r = inf.SelectMove(pb.SelectMoveRequest(fen=chess.STARTING_FEN, conditioning=pb.PlayerConditioning(target_elo=900), seed=3))
    assert chess.Move.from_uci(r.uci) in chess.Board().legal_moves


def test_select_move_errors(rpc_server):
    inf = rpc_server["inference"]
    C = grpc.StatusCode
    assert _code(inf.SelectMove, pb.SelectMoveRequest(fen="not a fen")) == C.INVALID_ARGUMENT
    assert _code(inf.SelectMove, pb.SelectMoveRequest(fen=chess.STARTING_FEN, profile_id="gm")) == C.INVALID_ARGUMENT
    assert _code(inf.SelectMove, pb.SelectMoveRequest(
        fen=chess.STARTING_FEN, conditioning=pb.PlayerConditioning(personality="berserker"))) == C.INVALID_ARGUMENT
    mated = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    assert _code(inf.SelectMove, pb.SelectMoveRequest(fen=mated, profile_id="casual")) == C.FAILED_PRECONDITION
    assert _code(inf.SelectMove, pb.SelectMoveRequest(fen=chess.STARTING_FEN, model_id="ghost")) == C.NOT_FOUND
    # an inconsistent history is ignored (fen wins), not fatal
    r = inf.SelectMove(pb.SelectMoveRequest(fen=chess.STARTING_FEN, uci_history=["e2e4"], profile_id="beginner", seed=1))
    assert chess.Move.from_uci(r.uci) in chess.Board().legal_moves


def test_evaluate_with_score_moves(rpc_server):
    inf = rpc_server["inference"]
    req = pb.EvaluateRequest(fen=chess.STARTING_FEN, top_k=4, score_moves=["e2e4", "g1f3", "e7e5", "a2a3"],
                             conditioning=pb.PlayerConditioning(target_elo=1600))
    r = inf.Evaluate(req)
    assert len(r.top_moves) == 4
    assert [m.probability for m in r.top_moves] == sorted((m.probability for m in r.top_moves), reverse=True)
    sm = {s.uci: s for s in r.scored_moves}
    assert sm["e7e5"].rank == 0 and sm["e7e5"].probability == 0  # not legal for White
    for u in ("e2e4", "g1f3", "a2a3"):
        assert 1 <= sm[u].rank <= 20 and 0 < sm[u].probability < 1
    top = r.top_moves[0]
    if top.uci in sm:
        assert sm[top.uci].rank == 1
    for m in r.top_moves:
        if m.uci in sm:
            assert sm[m.uci].probability == pytest.approx(m.probability)
    assert 400 < r.predicted_elo < 3200 and r.model_id
    assert abs(r.eval.win + r.eval.draw + r.eval.loss - 1) < 1e-4
    default_k = inf.Evaluate(pb.EvaluateRequest(fen=chess.STARTING_FEN))
    assert len(default_k.top_moves) == 5


def test_evaluate_batch_matches_single(rpc_server):
    inf = rpc_server["inference"]
    board = chess.Board()
    reqs = []
    for i, u in enumerate(ITALIAN * 2):
        if not board.is_legal(chess.Move.from_uci(u)):
            break
        reqs.append(pb.EvaluateRequest(fen=board.fen(), score_moves=[u],
                                       conditioning=pb.PlayerConditioning(target_elo=1000 + 100 * i)))
        board.push_uci(u)
    batch = inf.EvaluateBatch(pb.EvaluateBatchRequest(requests=reqs))
    assert len(batch.responses) == len(reqs)
    for req, resp in zip(reqs, batch.responses):
        single = inf.Evaluate(req)
        assert resp.scored_moves[0].rank == single.scored_moves[0].rank
        assert resp.scored_moves[0].probability == pytest.approx(single.scored_moves[0].probability, abs=1e-5)
    assert inf.EvaluateBatch(pb.EvaluateBatchRequest()).responses == []


def test_report_game_result(rpc_server):
    inf = rpc_server["inference"]
    t0 = inf.ReportGameResult(pb.GameResultReport(profile_id="advanced", opponent_rating=1750, ai_score=1.0, game_id="g-1"))
    assert t0.id == "advanced" and t0.calibration_games == 1
    t1 = inf.ReportGameResult(pb.GameResultReport(profile_id="advanced", opponent_rating=1750, ai_score=1.0, game_id="g-1"))
    assert t1.calibration_games == 1  # retried report is idempotent
    for i in range(3):
        t = inf.ReportGameResult(pb.GameResultReport(profile_id="advanced", opponent_rating=1800, ai_score=0.5,
                                                     game_id=f"g-{i + 2}"))
    assert t.calibration_games == 4 and t.calibrated_elo > 0 and t.calibrated_elo_ci > 0
    cat = inf.GetOpponentCatalog(pb.Empty())
    assert next(x for x in cat.tiers if x.id == "advanced").calibration_games == 4
    assert _code(inf.ReportGameResult, pb.GameResultReport(profile_id="nope", opponent_rating=1500, ai_score=1)) == \
        grpc.StatusCode.INVALID_ARGUMENT
    assert _code(inf.ReportGameResult, pb.GameResultReport(profile_id="casual", opponent_rating=1500, ai_score=0.3)) == \
        grpc.StatusCode.INVALID_ARGUMENT


def test_concurrent_select_moves(rpc_server):
    inf = rpc_server["inference"]
    errors, results = [], []

    def worker(i):
        try:
            board = chess.Board()
            for u in ITALIAN[: i % 6]:
                board.push_uci(u)
            r = inf.SelectMove(pb.SelectMoveRequest(fen=board.fen(), profile_id=["beginner", "casual"][i % 2], seed=i + 1),
                               timeout=120)
            results.append(chess.Move.from_uci(r.uci) in board.legal_moves)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(results) == 16 and all(results)


# ── TrainingService ────────────────────────────────────────────────────────


def test_training_rpcs_delegate_to_evolution_manager(rpc_server):
    tr = rpc_server["training"]
    C = grpc.StatusCode
    cfg = tr.GetDefaultEvolutionConfig(pb.Empty())
    assert cfg.population_size == 8
    st = tr.StartEvolution(pb.EvolutionConfig(run_name="t", population_size=4, generations=2))
    assert st.state == "running" and st.run_id
    assert _code(tr.StartEvolution, pb.EvolutionConfig(population_size=4)) == C.FAILED_PRECONDITION
    assert _code(tr.StartEvolution, pb.EvolutionConfig(population_size=1)) == C.INVALID_ARGUMENT
    ref = pb.RunRef(run_id=st.run_id)
    assert tr.PauseRun(ref).state == "paused"
    assert tr.ResumeRun(ref).state == "running"
    assert tr.SaveRun(ref).run_id == st.run_id
    assert tr.GetRunStatus(ref).run_id == st.run_id
    assert tr.GetRunDetail(ref).status.run_id == st.run_id
    assert [r.run_id for r in tr.ListRuns(pb.Empty()).runs] == [st.run_id]
    events = list(tr.StreamRunEvents(ref, timeout=10))
    assert [e.message for e in events] == ["e0", "e1", "e2"]
    assert tr.StopRun(ref).state == "stopped"
    assert _code(tr.GetRunStatus, pb.RunRef(run_id="ghost")) == C.NOT_FOUND
    assert _code(lambda: list(tr.StreamRunEvents(pb.RunRef(run_id="ghost")))) == C.NOT_FOUND
    assert _code(tr.PauseRun, pb.RunRef()) == C.INVALID_ARGUMENT
    hs = tr.GetHardwareStats(pb.Empty())
    assert hs.positions_per_sec >= 10.0 and hs.device == "cpu"


def test_human_training_job_over_grpc(rpc_server):
    tr, inf = rpc_server["training"], rpc_server["inference"]
    st = tr.StartHumanTraining(pb.HumanTrainingConfig(architecture="transformer", compact=True, epochs=1, batch_size=32,
                                                      max_positions=96, device="cpu", display_name="gRPC job"))
    assert st.job_id and st.kind == "human_training"
    deadline = time.time() + 600
    job = st
    while time.time() < deadline:
        job = tr.GetJob(pb.JobRef(job_id=st.job_id))
        if job.state in ("completed", "failed"):
            break
        time.sleep(0.5)
    assert job.state == "completed", job.message
    assert job.progress == 1.0 and job.result_model_id and len(job.history) > 0
    assert any(m.model_id == job.result_model_id for m in inf.ListModels(pb.Empty()).models)
    assert st.job_id in [j.job_id for j in tr.ListJobs(pb.Empty()).jobs]
    assert _code(tr.GetJob, pb.JobRef(job_id="missing")) == grpc.StatusCode.NOT_FOUND
    assert _code(tr.StartHumanTraining, pb.HumanTrainingConfig(architecture="cnn")) == grpc.StatusCode.INVALID_ARGUMENT


def test_unavailable_when_evolution_missing(rpc_settings):
    def broken(settings, registry):
        raise ImportError("No module named 'chess_ml.evolution.manager'")

    ctx = build_context(rpc_settings, job_mode="thread", evolution_factory=broken)
    server, port = create_server(ctx, "127.0.0.1", 0)
    try:
        ch = grpc.insecure_channel(f"127.0.0.1:{port}")
        tr = pb_grpc.TrainingServiceStub(ch)
        assert _code(tr.ListRuns, pb.Empty()) == grpc.StatusCode.UNAVAILABLE
        assert _code(tr.StartEvolution, pb.EvolutionConfig()) == grpc.StatusCode.UNAVAILABLE
        hs = tr.GetHardwareStats(pb.Empty())  # still served locally
        assert hs.cpu_count > 0 and hs.process_rss_mb > 0
        assert tr.ListJobs(pb.Empty()) is not None
        ch.close()
    finally:
        server.stop(0).wait(2)
        ctx.shutdown()


def test_graceful_shutdown_stops_manager(rpc_settings):
    calls = []

    class Mgr:
        def __init__(self, settings, registry):
            pass

        def list_runs(self):
            return pb.ListRunsResponse()

        def shutdown(self):
            calls.append("shutdown")

    ctx = build_context(rpc_settings, job_mode="thread", evolution_factory=Mgr)
    server, port = create_server(ctx, "127.0.0.1", 0)
    ch = grpc.insecure_channel(f"127.0.0.1:{port}")
    assert pb_grpc.TrainingServiceStub(ch).ListRuns(pb.Empty()).runs == []
    ch.close()
    server.stop(1).wait(3)
    ctx.shutdown()
    assert calls == ["shutdown"]


def test_real_evolution_manager_wiring(rpc_settings):
    """Integration with the Track B EvolutionManager (skipped until that module exists)."""
    try:
        from chess_ml.evolution.manager import EvolutionManager  # noqa: F401
    except ImportError:
        pytest.skip("chess_ml.evolution.manager not available yet")
    ctx = build_context(rpc_settings, job_mode="thread")
    server, port = create_server(ctx, "127.0.0.1", 0)
    try:
        ch = grpc.insecure_channel(f"127.0.0.1:{port}")
        tr = pb_grpc.TrainingServiceStub(ch)
        cfg = tr.GetDefaultEvolutionConfig(pb.Empty(), timeout=60)
        assert cfg.population_size >= 2
        runs = tr.ListRuns(pb.Empty(), timeout=60)
        assert runs is not None
        hs = tr.GetHardwareStats(pb.Empty(), timeout=60)
        assert hs.cpu_count > 0
        assert _code(tr.GetRunStatus, pb.RunRef(run_id="definitely-not-a-run")) == grpc.StatusCode.NOT_FOUND
        assert _code(tr.StartEvolution, pb.EvolutionConfig(population_size=1, architecture="lstm")) in (
            grpc.StatusCode.INVALID_ARGUMENT, grpc.StatusCode.FAILED_PRECONDITION)
        ch.close()
    finally:
        server.stop(0).wait(2)
        ctx.shutdown()
