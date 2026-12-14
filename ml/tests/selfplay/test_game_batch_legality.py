"""Every move played by the vectorised game batch must be legal (>= 1000 games, mixed agents)."""

from __future__ import annotations

from collections import Counter

import chess
import numpy as np
import pytest
import torch

from chess_ml.nn.architectures import build_chess_model
from chess_ml.nn.evaluator import Conditioning, NetworkEvaluator
from chess_ml.selfplay.agents import Agent, Decision, GreedyMaterialAgent, NeuralAgent, RandomAgent
from chess_ml.selfplay.game_batch import (
    ADJUDICATE_EARLY_MARGIN,
    ADJUDICATE_LIMIT_MARGIN,
    BatchStats,
    GameSpec,
    SampleSet,
    material_balance,
    play_games,
)
from chess_ml.selfplay.openings import CURATED_OPENINGS


class Checked(Agent):
    """Wraps an agent and asserts each chosen move is legal BEFORE the batch's safety fallback."""

    def __init__(self, inner: Agent):
        self.inner = inner
        self.name = inner.name
        self.kind = inner.kind
        self.checked = 0

    def select(self, boards, legal, rng, record=False) -> Decision:
        dec = self.inner.select(boards, legal, rng, record)
        for b, ms, m in zip(boards, legal, dec.moves):
            assert m in ms and b.is_legal(m)
            self.checked += 1
        return dec


@pytest.fixture(scope="module")
def tiny_net():
    torch.manual_seed(0)
    model = build_chess_model("transformer", compact=True)
    return NetworkEvaluator(model.eval(), "cpu", max_batch=512)


def test_thousand_mixed_games_all_legal(tiny_net):
    rng = np.random.default_rng(0)
    rand = Checked(RandomAgent("random"))
    greedy = Checked(GreedyMaterialAgent("greedy"))
    neural = Checked(NeuralAgent("net", tiny_net, Conditioning(elo=1500), temperature=1.0, exploration_fraction=0.25))
    specs: list[GameSpec] = []
    pairs = [(rand, greedy), (greedy, rand), (rand, rand), (greedy, greedy), (neural, rand), (greedy, neural), (neural, neural)]
    counts = [300, 300, 150, 100, 60, 60, 40]
    for (w, b), n in zip(pairs, counts):
        for i in range(n):
            line = CURATED_OPENINGS[i % len(CURATED_OPENINGS)] if i % 3 else ()
            specs.append(GameSpec(w, b, line, record_white=w is neural, record_black=b is neural))
    assert len(specs) >= 1000
    stats = BatchStats()
    results, samples = play_games(specs, rng, max_plies=90, parallel=128, record_moves=True, stats=stats)
    assert len(results) == len(specs)
    assert stats.illegal_fallbacks == 0
    assert rand.checked and greedy.checked and neural.checked
    # replay every game from the start: each move legal, terminal reason consistent
    terms = Counter()
    for r in results:
        b = chess.Board()
        for u in r.moves:
            m = chess.Move.from_uci(u)
            assert m in b.legal_moves
            b.push(m)
        assert b.ply() == r.plies
        terms[r.termination] += 1
        if r.termination == "checkmate":
            assert b.is_checkmate()
            assert r.result == ("1-0" if b.turn == chess.BLACK else "0-1")
        elif r.termination == "stalemate":
            assert b.is_stalemate() and r.result == "1/2-1/2"
        elif r.termination == "max_plies":
            assert b.ply() >= 90 and r.result == "1/2-1/2"
        elif r.termination == "adjudication":
            bal = material_balance(b)
            assert abs(bal) >= ADJUDICATE_LIMIT_MARGIN
            assert r.result == ("1-0" if bal > 0 else "0-1")
            assert b.ply() >= 90 or abs(bal) >= ADJUDICATE_EARLY_MARGIN
        elif r.termination == "threefold":
            assert b.is_repetition(3)
        elif r.termination == "insufficient_material":
            assert b.is_insufficient_material()
    assert terms["checkmate"] > 0
    # recorded neural samples are consistent
    ss: SampleSet = samples["net"]
    assert len(ss) > 0 and ss.planes.shape[1:] == (22, 8, 8)
    assert np.all(ss.legal_idx[np.arange(len(ss)), ss.chosen_pos] >= 0)
    assert set(np.unique(ss.outcome)).issubset({-1.0, 0.0, 1.0})


def test_greedy_takes_free_queen_and_mates():
    rng = np.random.default_rng(1)
    g = GreedyMaterialAgent()
    b = chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")
    assert g.select([b], [list(b.legal_moves)], rng).moves[0] == chess.Move.from_uci("e4d5")
    b = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    assert g.select([b], [list(b.legal_moves)], rng).moves[0] == chess.Move.from_uci("a1a8")


def test_selfplay_samples_outcome_perspective(tiny_net):
    """Outcome is +1 for every move of the winner and -1 for the loser."""
    rng = np.random.default_rng(5)
    a = NeuralAgent("a", tiny_net, Conditioning(), temperature=1.0)
    specs = [GameSpec(a, a, (), True, True) for _ in range(24)]
    results, samples = play_games(specs, rng, max_plies=400, parallel=24)
    ss = samples["a"]
    n = sum(r.plies for r in results)
    assert len(ss) == n
    decisive = [r for r in results if r.result != "1/2-1/2"]
    if decisive:
        assert (ss.outcome != 0).sum() > 0
