from __future__ import annotations

import chess
import numpy as np
import pytest

from chess_ml.analysis.behavior_metrics import js_divergence, masked_softmax_np, policy_similarity, style_stats
from chess_ml.analysis.engine_pool import EnginePool
from chess_ml.analysis.puzzle_metrics import Puzzle, evaluate_puzzles, load_puzzles, puzzle_split
from chess_ml.analysis.stockfish_metrics import MoveSample, evaluate_moves, sample_moves
from chess_ml.config import get_settings
from chess_ml.selfplay.moves import legal_indices

from trackb_testutils import DATA_DIR

SF = get_settings().stockfish_path


def test_js_divergence_properties():
    p = np.array([[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]])
    q = np.array([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0]])
    js = js_divergence(p, q, axis=1)
    assert js[0] == pytest.approx(0.0) and js[1] == pytest.approx(1.0)
    r = np.random.default_rng(0).dirichlet(np.ones(10), size=50)
    s = np.random.default_rng(1).dirichlet(np.ones(10), size=50)
    a, b = js_divergence(r, s, 1), js_divergence(s, r, 1)
    assert np.allclose(a, b) and np.all((a >= 0) & (a <= 1))
    assert policy_similarity(r, r) == pytest.approx(1.0)
    assert 0.0 < policy_similarity(r, s) < 1.0


def test_masked_softmax():
    logits = np.zeros((2, 4672), dtype=np.float32)
    logits[0, 5] = 10.0
    legal = np.array([[5, 7, -1], [1, 2, 3]])
    p = masked_softmax_np(logits, legal)
    assert p.shape == (2, 3) and np.allclose(p.sum(1), 1.0)
    assert p[0, 2] == 0.0 and p[0, 0] > 0.99 and np.allclose(p[1], 1 / 3)


def test_style_stats_on_known_game():
    # 1.e4 e5 2.Qh5 Nc6 3.Bc4 Nf6 4.Qxf7# (scholar's mate) -- white: 1 capture, 1 check (the mate)
    moves = ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"]
    s = style_stats([(moves, chess.WHITE, "1-0")])
    assert s.moves == 4 and s.capture_rate == pytest.approx(0.25) and s.check_rate == pytest.approx(0.25)
    assert s.pawn_advance_rate == pytest.approx(0.25) and s.draw_rate == 0.0 and s.avg_game_length == 7
    trade = style_stats([(["e2e4", "d7d5", "e4d5", "d8d5"], None, "1/2-1/2")])
    assert trade.trade_rate == pytest.approx(0.5) and trade.draw_rate == 1.0


def test_puzzle_split_is_stable_and_disjoint():
    ids = [f"p{i:05d}" for i in range(2000)]
    splits = [puzzle_split(i) for i in ids]
    assert splits == [puzzle_split(i) for i in ids]
    frac = splits.count("fitness") / len(splits)
    assert 0.4 < frac < 0.6
    path = DATA_DIR / "raw" / "lichess_cc0_puzzles.json"
    if path.is_file():
        fit = {p.id for p in load_puzzles(path, "fitness")}
        held = {p.id for p in load_puzzles(path, "heldout")}
        assert fit and held and not (fit & held)


class OracleAgent:
    """Plays the stored solution (perfect solver) or the first legal move (bad solver)."""

    def __init__(self, solutions: dict[str, str] | None):
        self.solutions = solutions

    def evaluate(self, boards, legal):
        logits = []
        for b, ms in zip(boards, legal):
            lg = np.zeros(len(ms), dtype=np.float32)
            if self.solutions is not None:
                want = self.solutions.get(b.fen())
                for i, m in enumerate(ms):
                    if m.uci() == want:
                        lg[i] = 1.0
            logits.append(lg)
        return None, None, None, [legal_indices(b, ms) for b, ms in zip(boards, legal)], logits, None


def test_puzzle_accuracy_sequence_aware():
    pz = Puzzle("t1", "r6k/pp2r2p/4Rp1Q/3p4/8/1N1P2R1/PqP2bPP/7K b - - 0 24",
                ("f2g3", "e6e7", "b2b1", "b3c1", "b1c1", "h6c1"))
    sol: dict[str, str] = {}
    b = chess.Board(pz.fen)
    for i, u in enumerate(pz.moves):
        if i % 2 == 1:
            sol[b.fen()] = u
        b.push_uci(u)
    perfect = evaluate_puzzles(OracleAgent(sol), [pz])
    assert perfect.puzzle_accuracy == 1.0 and perfect.move_accuracy == 1.0 and perfect.n_moves == 3
    wrong_last = dict(sol)
    wrong_last.pop(list(sol)[-1])
    partial = evaluate_puzzles(OracleAgent(wrong_last), [pz])
    assert partial.puzzle_accuracy == 0.0 and partial.move_accuracy == pytest.approx(2 / 3)


@pytest.mark.stockfish
@pytest.mark.skipif(not SF, reason="Stockfish not available")
def test_stockfish_acpl_detects_blunder():
    with EnginePool(SF, size=2) as pool:
        good = MoveSample("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4")
        blunder = MoveSample("4k3/8/8/8/8/2p5/8/3QK3 w - - 0 1", "d1d2")   # queen walks into cxd2
        q_good = evaluate_moves(pool, [good], depth=8)
        q_bad = evaluate_moves(pool, [blunder], depth=8)
        assert q_good is not None and q_bad is not None
        assert q_good.acpl < 60 and q_good.blunder_rate == 0.0
        assert q_bad.acpl >= 200 and q_bad.blunder_rate == 1.0
    games = [["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]] * 3
    s = sample_moves(games, [chess.WHITE] * 3, 4, np.random.default_rng(0), skip_plies=0)
    assert len(s) == 4 and all(chess.Board(x.fen).turn == chess.WHITE for x in s)


def test_engine_pool_absent_is_graceful():
    pool = EnginePool("/definitely/not/stockfish", size=1)
    assert not pool.available
    assert evaluate_moves(pool, [MoveSample(chess.STARTING_FEN, "e2e4")]) is None
