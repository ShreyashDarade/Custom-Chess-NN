from __future__ import annotations

import numpy as np
import pytest
import torch

from chess_ml.evolution import hyperparams as hpm
from chess_ml.evolution.mutation import CrossoverError, crossover_weights, mutate_weights
from chess_ml.evolution.population import Member
from chess_ml.evolution.selection import select_survivors, tournament_select
from chess_ml.nn.architectures import build_chess_model
from chess_ml.nn.checkpoint import ModelSpec


@pytest.fixture(scope="module")
def state():
    torch.manual_seed(0)
    return {k: v.clone() for k, v in build_chess_model("transformer", compact=True).state_dict().items()}


def test_mutation_relative_magnitude(state):
    g = torch.Generator().manual_seed(1)
    rel_std, strength = 0.02, 0.5
    new, rep = mutate_weights(state, rel_std, strength, g)
    assert rep.relative_std == pytest.approx(rel_std * strength)
    assert rep.tensors_perturbed > 10 and rep.tensors_skipped > 0 and rep.tensors_shrunk > 0
    for k, t in state.items():
        if not torch.is_floating_point(t) or t.numel() < 2:
            continue
        d = (new[k] - t).float()
        if "norm" in k:
            assert torch.equal(new[k], t), k                       # norms untouched
        elif any(p in k for p in ("embed", "cls_token")):
            assert d.std() <= 0.1 * rel_std * strength * t.float().std() * 1.5 + 1e-12, k  # shrunk
        elif t.float().std() > 0 and t.numel() >= 1000:
            ratio = float(d.std() / t.float().std())
            assert ratio == pytest.approx(rel_std * strength, rel=0.15), k
    # inputs are not modified, and mutation is reproducible from the generator seed
    new2, _ = mutate_weights(state, rel_std, strength, torch.Generator().manual_seed(1))
    assert all(torch.equal(new[k], new2[k]) for k in state)
    assert rep.mean_relative_change == pytest.approx(rel_std * strength, rel=0.6)


def test_crossover_refuses_mismatched_specs(state):
    rng = np.random.default_rng(0)
    other = build_chess_model("resnet", compact=True).state_dict()
    with pytest.raises(CrossoverError):
        crossover_weights(ModelSpec("transformer", True), state, ModelSpec("resnet", True), other, rng)
    big = build_chess_model("transformer", compact=False).state_dict()
    with pytest.raises(CrossoverError):  # same architecture name, different sizes
        crossover_weights(ModelSpec("transformer", True), state, ModelSpec("transformer", False), big, rng)
    bad = dict(state)
    k0 = next(iter(bad))
    bad[k0] = torch.zeros(3)
    with pytest.raises(CrossoverError):  # equal specs but a shape mismatch
        crossover_weights(ModelSpec("transformer", True), state, ModelSpec("transformer", True), bad, rng)


def test_crossover_takes_whole_tensors(state):
    rng = np.random.default_rng(3)
    b = {k: v + 1.0 if torch.is_floating_point(v) else v for k, v in state.items()}
    child, frac = crossover_weights(ModelSpec(), state, ModelSpec(), b, rng)
    from_a = from_b = 0
    for k in state:
        if torch.equal(child[k], state[k]):
            from_a += 1
        elif torch.equal(child[k], b[k]):
            from_b += 1
        else:
            pytest.fail(f"tensor {k} is neither parent's (blended?)")
    assert from_a > 5 and from_b > 5 and 0.0 < frac < 1.0


def test_hyperparam_mutation_stays_in_bounds():
    rng = np.random.default_rng(0)
    hp = hpm.Hyperparams()
    seen_kinds = set()
    for _ in range(500):
        hp, evs = hpm.mutate(hp, rng, strength=1.0, allow_search=False)
        assert hpm.within_bounds(hp)
        seen_kinds |= {e.kind for e in evs}
        for e in evs:
            assert e.new != e.old
    assert {"learning_rate", "temperature", "loss_weights", "exploration", "batch_size", "weight_decay"} <= seen_kinds
    s, evs = hpm.sample_initial(hpm.Hyperparams(search_simulations=16), rng)
    assert hpm.within_bounds(s)
    # extreme input is clipped back into the space
    assert hpm.within_bounds(hpm.Hyperparams(learning_rate=10.0, batch_size=1000, temperature=0.0).clipped())
    # strength scales the size of continuous perturbations
    small = [abs(np.log(hpm.mutate(hpm.Hyperparams(), np.random.default_rng(i), 0.05, prob=1.0)[0].learning_rate / 2e-4)) for i in range(200)]
    large = [abs(np.log(hpm.mutate(hpm.Hyperparams(), np.random.default_rng(i), 1.0, prob=1.0)[0].learning_rate / 2e-4)) for i in range(200)]
    assert np.mean(large) > 5 * np.mean(small)


def _m(i: int, fit: float, elo: float, lo: float, hi: float) -> Member:
    return Member(f"g000-m{i:02d}", 0, "seed", fitness=fit, elo=elo, elo_ci_low=lo, elo_ci_high=hi)


def test_selection_elites_and_ci_protection():
    pop = [_m(0, 0.9, 1600, 1550, 1650), _m(1, 0.8, 1580, 1530, 1630), _m(2, 0.5, 1560, 1500, 1590),
           _m(3, 0.3, 1450, 1400, 1500), _m(4, 0.1, 1400, 1350, 1450), _m(5, 0.2, 1570, 1520, 1620)]
    sel = select_survivors(pop, elite_count=2, min_offspring=2)
    assert [m.member_id for m in sel.elites] == ["g000-m00", "g000-m01"]
    assert sel.cutoff_elo == 1580
    prot = {m.member_id for m in sel.protected}
    assert prot == {"g000-m02", "g000-m05"}          # CI upper bound >= 1580
    assert {m.member_id for m in sel.eliminated} == {"g000-m03", "g000-m04"}
    capped = select_survivors(pop, elite_count=2, min_offspring=3)
    assert len(capped.protected) == 1 and capped.protected[0].member_id == "g000-m02"  # fittest first


def test_tournament_selection_prefers_fitter():
    pop = [_m(i, float(i), 1500, 1400, 1600) for i in range(8)]
    rng = np.random.default_rng(0)
    picks = [tournament_select(pop, 3, rng).fitness for _ in range(2000)]
    assert np.mean(picks) > 4.5
    assert tournament_select(pop, 8, rng).fitness == 7.0
    assert min(tournament_select(pop, 1, rng).fitness for _ in range(500)) == 0.0
