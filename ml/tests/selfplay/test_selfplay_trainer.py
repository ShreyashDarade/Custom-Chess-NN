from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from chess_ml.nn.architectures import build_chess_model
from chess_ml.nn.evaluator import Conditioning, NetworkEvaluator
from chess_ml.selfplay.agents import NeuralAgent
from chess_ml.selfplay.game_batch import GameSpec, play_games
from chess_ml.selfplay.human_data import HumanTrainSet
from chess_ml.selfplay.trainer import TrainHyperparams, kl_divergence, masked_log_softmax, train_member

from trackb_testutils import DATA_DIR


@pytest.fixture(scope="module")
def samples():
    torch.manual_seed(0)
    model = build_chess_model("transformer", compact=True).eval()
    agent = NeuralAgent("m", NetworkEvaluator(model), Conditioning(), temperature=1.0)
    _, s = play_games([GameSpec(agent, agent, (), True, True) for _ in range(8)], np.random.default_rng(0),
                      max_plies=60, parallel=8)
    return model, s["m"]


def test_masked_log_softmax_and_kl():
    logits = torch.randn(3, 4672)
    legal = torch.tensor([[1, 2, 3, -1], [4, 5, -1, -1], [6, 7, 8, 9]])
    logp, mask = masked_log_softmax(logits, legal)
    assert torch.allclose(logp.exp().sum(1), torch.ones(3))
    assert torch.isinf(logp[0, 3]) and torch.isinf(logp[1, 2])
    assert torch.allclose(kl_divergence(logp, logp, mask), torch.zeros(3), atol=1e-6)
    logq, _ = masked_log_softmax(torch.randn(3, 4672), legal)
    assert torch.all(kl_divergence(logp, logq, mask) > 0)


def test_train_member_updates_weights_and_reports(samples):
    model, data = samples
    student = copy.deepcopy(model)
    ref = copy.deepcopy(model)
    before = {k: v.clone() for k, v in student.state_dict().items()}
    human = None
    path = DATA_DIR / "processed" / "train.npz"
    if path.is_file():
        human = HumanTrainSet.load(path, max_positions=500, seed=0)
    hp = TrainHyperparams(learning_rate=1e-3, batch_size=64, max_steps=3, human_loss_weight=0.5, kl_anchor_weight=0.2)
    m = train_member(student, ref, data, human, hp, np.random.default_rng(0))
    assert m["steps"] == 3 and np.isfinite(m["total"])
    assert 0.0 <= m["kl_anchor"] < 1.0  # starts at the reference (only dropout + 3 small steps apart)
    for k in ("selfplay_policy", "selfplay_value", "grad_norm"):
        assert k in m
    if human is not None:
        assert "human_policy" in m and np.isfinite(m["human_policy"])
    changed = sum(not torch.equal(before[k], v) for k, v in student.state_dict().items())
    assert changed > 10
    assert not student.training  # left in eval mode


def test_train_member_with_search_targets(samples):
    model, data = samples
    data.targets = np.zeros(data.legal_idx.shape, dtype=np.float32)
    data.targets[np.arange(len(data)), data.chosen_pos] = 1.0
    try:
        m = train_member(copy.deepcopy(model), None, data, None, TrainHyperparams(batch_size=32, max_steps=2),
                         np.random.default_rng(1))
    finally:
        data.targets = None
    assert m["steps"] == 2 and np.isfinite(m["selfplay_policy"])
