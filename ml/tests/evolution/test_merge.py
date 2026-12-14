"""Task-vector merge arithmetic (the evolutionary search itself is exercised by the CLI run)."""

import numpy as np
import torch

from chess_ml.evolution.merge import GROUPS, group_of, merge_state, task_vectors
from chess_ml.nn.architectures import build_chess_model


def _model(seed: int):
    torch.manual_seed(seed)
    return build_chess_model("transformer", compact=True)


def test_every_parameter_has_a_known_group():
    names = _model(0).state_dict().keys()
    assert {group_of(n) for n in names} <= set(GROUPS)
    assert {"blocks.0", "policy", "value"} <= {group_of(n) for n in names}


def test_zero_coefficients_give_the_base_and_ones_give_the_expert():
    base, expert = _model(0).state_dict(), _model(1).state_dict()
    tvs = task_vectors(base, [expert])
    zero = merge_state(base, tvs, np.zeros((1, len(GROUPS))))
    one = merge_state(base, tvs, np.ones((1, len(GROUPS))))
    for k, v in base.items():
        if v.dtype.is_floating_point:
            assert torch.allclose(zero[k], v)
            assert torch.allclose(one[k], expert[k], atol=1e-6)


def test_per_group_coefficients_only_touch_their_group():
    base, expert = _model(0).state_dict(), _model(1).state_dict()
    tvs = task_vectors(base, [expert])
    coeffs = np.zeros((1, len(GROUPS)))
    coeffs[0, GROUPS.index("value")] = 1.0
    merged = merge_state(base, tvs, coeffs)
    for k, v in base.items():
        if not v.dtype.is_floating_point:
            continue
        want = expert[k] if group_of(k) == "value" else v
        assert torch.allclose(merged[k], want, atol=1e-6), k


def test_two_experts_average():
    base, e1, e2 = _model(0).state_dict(), _model(1).state_dict(), _model(2).state_dict()
    merged = merge_state(base, task_vectors(base, [e1, e2]), np.full((2, len(GROUPS)), 0.5))
    k = next(k for k, v in base.items() if v.dtype.is_floating_point and v.numel() > 1)
    assert torch.allclose(merged[k], 0.5 * (e1[k] + e2[k]), atol=1e-6)
