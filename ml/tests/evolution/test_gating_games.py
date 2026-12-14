"""Champion gating on real games: a degraded challenger is rejected, a clearly stronger one accepted."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from chess_ml.config import REPO_ROOT
from chess_ml.evolution.controller import EvolutionController
from chess_ml.evolution.gating import decide
from chess_ml.evolution.mutation import mutate_weights
from chess_ml.evolution.rating import PairRecord
from chess_ml.evolution.tournament import MatchTag
from chess_ml.evolution.workers import Common, MatchJob, run_match_job
from chess_ml.nn.checkpoint import load_checkpoint, save_checkpoint
from chess_ml.selfplay.openings import OpeningBook

from trackb_testutils import requires_seed

pytestmark = [requires_seed, pytest.mark.timeout(900)]


def test_gating_rejects_degraded_and_accepts_stronger(seed_model, tmp_path):
    seed_path = tmp_path / "seed.pt"
    save_checkpoint(seed_path, seed_model.model, seed_model.spec)
    state, rep = mutate_weights(seed_model.model.state_dict(), 1.0, 1.0, torch.Generator().manual_seed(0))
    degraded = seed_model.spec.build()
    degraded.load_state_dict(state)
    deg_path = tmp_path / "degraded.pt"
    save_checkpoint(deg_path, degraded, seed_model.spec)
    assert rep.mean_relative_change > 0.5  # heavy noise

    book = OpeningBook.load(REPO_ROOT / "data" / "processed" / "opening_tree.json")
    lines = book.suite(40, np.random.default_rng(0), max_plies=8)
    games = []
    for line in lines:
        games.append(("seed", "degraded", tuple(line), MatchTag("seed", "degraded", True, "g")))
        games.append(("degraded", "seed", tuple(line), MatchTag("seed", "degraded", False, "g")))
    common = Common(run_dir=str(tmp_path), data_dir=str(REPO_ROOT / "data"), device="cpu",
                    cond={"elo": 1900.0, "opponent_elo": 1900.0}, max_plies=140, parallel=80)
    out = run_match_job(MatchJob(common, {"seed": f"ckpt:{seed_path}", "degraded": f"ckpt:{deg_path}"}, games, [0], 0.2),
                        control=lambda: None)
    rec = next(iter(EvolutionController.tally(out["results"]).values()))
    assert rec.games == 80

    # degraded challenger vs the (seed) champion: rejected, the champion is retained
    flipped = PairRecord("degraded", "seed", rec.b_wins, rec.draws, rec.a_wins)
    reject = decide(flipped, challenger_benchmark=0.2, champion_benchmark=0.5, min_promotion_margin=0.02)
    assert not reject.promote and reject.wilson_low < 0.5

    # the seed challenging a degraded champion: clearly stronger -> promoted
    accept = decide(rec, challenger_benchmark=0.5, champion_benchmark=0.2, min_promotion_margin=0.02)
    assert accept.score > 0.6, rec
    assert accept.promote and accept.wilson_low > 0.5, accept.reason

    # even a head-to-head win is refused when it regresses on the fixed benchmark
    assert not decide(rec, challenger_benchmark=0.2, champion_benchmark=0.5, min_promotion_margin=0.02).promote
    assert load_checkpoint(deg_path).spec == seed_model.spec
