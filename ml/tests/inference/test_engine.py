"""InferenceEngine: micro-batcher correctness under concurrency, cache semantics, model LRU, INT8, search adapter."""

from __future__ import annotations

import threading

import chess
import numpy as np
import pytest

from chess_ml.inference.engine import InferenceEngine, position_key
from chess_ml.inference.model_registry import ModelRegistry
from chess_ml.nn.evaluator import Conditioning, NetworkEvaluator
from chess_ml.search.mcts import SearchConfig, run_search


def _assert_same(a, b, atol=1e-4):
    assert a.moves == b.moves
    np.testing.assert_allclose(a.priors, b.priors, atol=atol)
    np.testing.assert_allclose(a.wdl, b.wdl, atol=atol)
    assert abs(a.think_time_sec - b.think_time_sec) < 1e-2 * max(1.0, b.think_time_sec)
    assert abs(a.elo_pred - b.elo_pred) < 0.5


def test_microbatcher_matches_direct_eval_under_concurrency(engine, inf_registry, diverse_positions):
    boards = diverse_positions[:96]
    conds = [Conditioning(elo=800 + 25 * (i % 40), personality=["aggressive_attacker", "solid_positional", ""][i % 3]
                          or "balanced_tournament") for i in range(len(boards))]
    direct = NetworkEvaluator(inf_registry.load_model(None).model, "cpu")
    expected = [direct.evaluate([b], [c])[0] for b, c in zip(boards, conds)]
    results: dict[int, object] = {}
    errors: list[BaseException] = []
    b0 = engine.batcher.batches

    def client(k: int) -> None:
        try:
            for i in range(k, len(boards), 12):
                results[i] = engine.evaluate([boards[i]], [conds[i]], use_cache=False)[0]
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=client, args=(k,)) for k in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    for i in range(len(boards)):
        _assert_same(results[i], expected[i])
    forward_batches = engine.batcher.batches - b0
    assert forward_batches < len(boards), "concurrent requests should share forward passes"


def test_multi_position_request_and_order(engine, diverse_positions):
    boards = diverse_positions[100:140]
    cond = Conditioning(elo=1500)
    many = engine.evaluate(boards, cond, use_cache=False)
    for b, ev in zip(boards, many):
        assert ev.moves == list(b.legal_moves)
        assert ev.priors.sum() == pytest.approx(1.0, abs=1e-4)


def test_position_cache_semantics(inf_settings, inf_registry):
    eng = InferenceEngine(inf_settings, inf_registry, use_batcher=False, cache_size=3)
    try:
        b = chess.Board()
        c = Conditioning(elo=1200)
        first = eng.evaluate_one(b, c)
        second = eng.evaluate_one(b, c)
        assert second is first and eng.cache_hits == 1
        eng.evaluate_one(b, Conditioning(elo=1201))  # conditioning is part of the key
        assert eng.cache_misses == 2
        b2 = chess.Board(b.fen().replace(" 0 1", " 7 30"))  # same placement, different counters
        assert position_key(b2) != position_key(b)
        eng.evaluate_one(b2, c)
        assert eng.cache_misses == 3
        for elo in (1300, 1400, 1500):
            eng.evaluate_one(b, Conditioning(elo=elo))
        assert len(eng._cache) == 3  # LRU bounded
        assert eng.stats()["cache_hit_rate"] > 0
    finally:
        eng.close()


def test_model_lru_eviction(inf_settings, inf_registry):
    rec = inf_registry.get(None)
    path = inf_registry.resolve_path(rec)
    reg = ModelRegistry(inf_settings.models_dir)
    if "lru-copy" not in {r.model_id for r in reg.list()}:
        reg.register(path, "LRU copy", copy=False, model_id="lru-copy")
    eng = InferenceEngine(inf_settings, reg, use_batcher=False, max_models=1)
    try:
        eng.evaluate_one(chess.Board(), Conditioning(), rec.model_id)
        assert eng.loaded_model_ids() == [rec.model_id]
        eng.evaluate_one(chess.Board(), Conditioning(), "lru-copy")
        assert eng.loaded_model_ids() == ["lru-copy"]
        assert all(k[0] == "lru-copy" for k in eng._cache)  # evicted model's cache entries dropped
        with pytest.raises(KeyError):
            eng.evaluate_one(chess.Board(), Conditioning(), "unknown-model")
    finally:
        eng.close()


def test_int8_engine_valid_and_close_to_fp32(inf_settings, inf_registry, diverse_positions):
    fp = InferenceEngine(inf_settings, inf_registry, use_batcher=False, quantize=False)
    q = InferenceEngine(inf_settings, inf_registry, use_batcher=False, quantize=True)
    try:
        boards = diverse_positions[:40]
        a = fp.evaluate(boards, Conditioning(), use_cache=False)
        b = q.evaluate(boards, Conditioning(), use_cache=False)
        assert q.get_model(None).quantized
        agree = np.mean([np.argmax(x.priors) == np.argmax(y.priors) for x, y in zip(a, b)])
        assert agree >= 0.7
        for y in b:
            assert y.priors.sum() == pytest.approx(1.0, abs=1e-4)
    finally:
        fp.close()
        q.close()


def test_batch_eval_fn_drives_search(engine):
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
    fn = engine.batch_eval_fn(None, Conditioning(elo=2000))
    res = run_search(board, fn, SearchConfig(simulations=32, leaf_batch=8))
    assert res.visits.sum() >= 30
    assert res.moves[int(np.argmax(res.visits))] == chess.Move.from_uci("d1d8")  # back-rank mate found
    assert engine.positions_per_sec() >= 0.0
