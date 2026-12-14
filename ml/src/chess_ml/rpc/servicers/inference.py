"""InferenceService implementation (all RPCs of proto chess.ml.v1.InferenceService)."""

from __future__ import annotations

import time
from collections import defaultdict

import chess

import chess_ml
from chess_ml.core.profiles import PERSONALITIES, PERSONALITY_METADATA, PERSONALITY_TO_ID, SKILL_TIERS, TIER_BY_ID
from chess_ml.nn.evaluator import Conditioning, PositionEval
from chess_ml.rpc.generated import ml_service_pb2 as pb
from chess_ml.rpc.generated import ml_service_pb2_grpc as pb_grpc
from chess_ml.rpc.servicers.common import ServiceContext, board_from_request, rpc_method, wdl_pb

MAX_BATCH_REQUESTS = 2048
DEFAULT_EVAL_ELO = 1500


def conditioning_from_pb(c: pb.PlayerConditioning, default_elo: int = DEFAULT_EVAL_ELO) -> Conditioning:
    if c.personality and c.personality not in PERSONALITY_TO_ID:
        raise ValueError(f"unknown personality {c.personality!r}")
    elo = float(c.target_elo or default_elo)
    if not (100 <= elo <= 3500):
        raise ValueError("target_elo out of range")
    if c.clock_base_ms > 0:
        base, inc = c.clock_base_ms / 1000.0, c.clock_increment_ms / 1000.0
        remaining = (c.remaining_ms or c.clock_base_ms) / 1000.0
    else:
        base, inc, remaining = 300.0, c.clock_increment_ms / 1000.0, None
    return Conditioning(elo=min(max(elo, 400.0), 2800.0), opponent_elo=float(c.opponent_elo) if c.opponent_elo > 0 else None,
                        personality=c.personality or "balanced_tournament", clock_base_sec=base, clock_increment_sec=inc,
                        remaining_sec=remaining)


def model_info(rec, default_id: str) -> pb.ModelInfo:
    return pb.ModelInfo(model_id=rec.model_id, display_name=rec.display_name, architecture=rec.architecture,
                        parameters=int(rec.parameters), source=rec.source, run_id=rec.run_id or "",
                        generation=int(rec.generation or 0), elo=float(rec.elo or 0.0),
                        human_top1=float(rec.human_top1 or 0.0), is_default=rec.model_id == default_id,
                        created_at_ms=int(rec.created_at_ms or 0), parent_ids=list(rec.parent_ids or []))


class InferenceServicer(pb_grpc.InferenceServiceServicer):
    def __init__(self, ctx: ServiceContext):
        self.ctx = ctx

    # ── moves ──────────────────────────────────────────────────────────────
    @rpc_method
    def SelectMove(self, request: pb.SelectMoveRequest, context) -> pb.SelectMoveResponse:
        board = board_from_request(request.fen, request.start_fen, request.uci_history)
        if request.profile_id and request.profile_id not in TIER_BY_ID:
            raise ValueError(f"unknown profile_id {request.profile_id!r}")
        if not any(True for _ in board.legal_moves):
            raise RuntimeError("position has no legal moves (game is over)")
        c = request.conditioning
        dec = self.ctx.selector.select(
            board, profile_id=request.profile_id or None, model_id=request.model_id or None, target_elo=c.target_elo,
            personality=c.personality, opponent_elo=c.opponent_elo, clock_base_ms=c.clock_base_ms,
            clock_increment_ms=c.clock_increment_ms, remaining_ms=c.remaining_ms, seed=int(request.seed),
            coach=bool(request.coach))
        return pb.SelectMoveResponse(
            uci=dec.uci, san=dec.san,
            candidates=[pb.MoveCandidate(uci=x.uci, san=x.san, probability=x.probability, prior=x.prior,
                                         q_value=x.q_value, visits=x.visits) for x in dec.candidates],
            eval=wdl_pb(dec.root_eval.wdl), think_time_ms=dec.think_time_ms, model_id=dec.model_id,
            decision_source=dec.decision_source, inference_ms=float(dec.inference_ms))

    # ── evaluation ─────────────────────────────────────────────────────────
    def _evaluate_response(self, board: chess.Board, ev: PositionEval, req: pb.EvaluateRequest, model_id: str,
                           inference_ms: float) -> pb.EvaluateResponse:
        k = req.top_k or 5
        order = sorted(range(len(ev.moves)), key=lambda i: -float(ev.priors[i]))
        top = [pb.MoveCandidate(uci=ev.moves[i].uci(), san=board.san(ev.moves[i]), probability=float(ev.priors[i]),
                                prior=float(ev.priors[i])) for i in order[:k]]
        rank_of = {ev.moves[i]: r + 1 for r, i in enumerate(order)}
        prob_of = {m: float(p) for m, p in zip(ev.moves, ev.priors)}
        scored = []
        for uci in req.score_moves:
            try:
                mv = chess.Move.from_uci(uci)
            except ValueError as exc:
                raise ValueError(f"invalid score_move {uci!r}") from exc
            if mv in rank_of:
                scored.append(pb.ScoredMove(uci=uci, san=board.san(mv), probability=prob_of[mv], rank=rank_of[mv]))
            else:  # not legal here: probability 0, rank 0
                scored.append(pb.ScoredMove(uci=uci, san="", probability=0.0, rank=0))
        return pb.EvaluateResponse(top_moves=top, eval=wdl_pb(ev.wdl), scored_moves=scored,
                                   predicted_elo=float(ev.elo_pred), model_id=model_id, inference_ms=float(inference_ms))

    @rpc_method
    def Evaluate(self, request: pb.EvaluateRequest, context) -> pb.EvaluateResponse:
        t0 = time.perf_counter()
        board = board_from_request(request.fen, request.start_fen, request.uci_history)
        cond = conditioning_from_pb(request.conditioning)
        mid = self.ctx.engine.resolve_model_id(request.model_id or None)
        ev = self.ctx.engine.evaluate([board], [cond], mid)[0]
        return self._evaluate_response(board, ev, request, mid, (time.perf_counter() - t0) * 1000)

    @rpc_method
    def EvaluateBatch(self, request: pb.EvaluateBatchRequest, context) -> pb.EvaluateBatchResponse:
        t0 = time.perf_counter()
        reqs = list(request.requests)
        if len(reqs) > MAX_BATCH_REQUESTS:
            raise ValueError(f"at most {MAX_BATCH_REQUESTS} requests per batch")
        boards, conds, mids = [], [], []
        for r in reqs:
            boards.append(board_from_request(r.fen, r.start_fen, r.uci_history))
            conds.append(conditioning_from_pb(r.conditioning))
            mids.append(self.ctx.engine.resolve_model_id(r.model_id or None))
        groups: dict[str, list[int]] = defaultdict(list)
        for i, m in enumerate(mids):
            groups[m].append(i)
        evals: list[PositionEval | None] = [None] * len(reqs)
        for mid, idx in groups.items():  # one batched forward per model
            res = self.ctx.engine.evaluate([boards[i] for i in idx], [conds[i] for i in idx], mid)
            for i, ev in zip(idx, res):
                evals[i] = ev
        per_ms = (time.perf_counter() - t0) * 1000 / max(1, len(reqs))
        return pb.EvaluateBatchResponse(responses=[
            self._evaluate_response(boards[i], evals[i], reqs[i], mids[i], per_ms) for i in range(len(reqs))])

    # ── models ─────────────────────────────────────────────────────────────
    @rpc_method
    def ListModels(self, request: pb.Empty, context) -> pb.ListModelsResponse:
        reg = self.ctx.registry
        default = reg.default_id()
        return pb.ListModelsResponse(models=[model_info(r, default) for r in reg.list()], default_model_id=default)

    @rpc_method
    def SetDefaultModel(self, request: pb.ModelRef, context) -> pb.ListModelsResponse:
        if not request.model_id:
            raise ValueError("model_id is required")
        self.ctx.registry.set_default(request.model_id)
        return self.ListModels(pb.Empty(), context)

    # ── opponents & calibration ────────────────────────────────────────────
    def _tier_pb(self, tier_id: str) -> pb.SkillTier:
        t = TIER_BY_ID[tier_id]
        pol = self.ctx.selector.tier_policy(tier_id)
        elo, ci, games = self.ctx.calibrator.performance(tier_id) if self.ctx.calibrator else (0.0, 0.0, 0)
        return pb.SkillTier(id=t["id"], label=t["label"], elo_min=t["elo_min"], elo_max=t["elo_max"],
                            default_elo=t["default_elo"], calibrated_elo=float(elo), calibrated_elo_ci=float(ci),
                            calibration_games=int(games), search_simulations=int(pol.simulations),
                            temperature=float(pol.temperature), conditioning_elo=int(pol.conditioning_elo))

    @rpc_method
    def GetOpponentCatalog(self, request: pb.Empty, context) -> pb.OpponentCatalog:
        return pb.OpponentCatalog(
            tiers=[self._tier_pb(t["id"]) for t in SKILL_TIERS],
            personalities=[pb.Personality(id=p, label=PERSONALITY_METADATA[p]["label"],
                                          description=PERSONALITY_METADATA[p]["description"]) for p in PERSONALITIES])

    @rpc_method
    def ReportGameResult(self, request: pb.GameResultReport, context) -> pb.SkillTier:
        if request.profile_id not in TIER_BY_ID:
            raise ValueError(f"unknown profile_id {request.profile_id!r}")
        if request.ai_score not in (0.0, 0.5, 1.0):
            raise ValueError("ai_score must be 0, 0.5 or 1")
        self.ctx.calibrator.report(request.profile_id, float(request.opponent_rating), float(request.ai_score),
                                   game_id=request.game_id)
        return self._tier_pb(request.profile_id)

    @rpc_method
    def Health(self, request: pb.Empty, context) -> pb.HealthResponse:
        return pb.HealthResponse(status="ok", device=self.ctx.engine.device.type,
                                 default_model_id=self.ctx.registry.default_id(),
                                 stockfish_available=self.ctx.stockfish_available(), version=chess_ml.__version__)
