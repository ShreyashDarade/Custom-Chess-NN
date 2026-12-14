import torch

from chess_ml.evolution.run_store import RunStore
from chess_ml.evolution.soup import average_state_dicts, winning_candidates


def test_average_state_dicts_means_floats_and_keeps_int_buffers():
    a = {"w": torch.tensor([1.0, 3.0]), "n": torch.tensor(5)}
    b = {"w": torch.tensor([3.0, 5.0]), "n": torch.tensor(9)}
    out = average_state_dicts([a, b])
    assert torch.allclose(out["w"], torch.tensor([2.0, 4.0]))
    assert out["n"].item() == 5


def _member(mid, gen, bench, elo=0.0, same="", path=None, games=10):
    return {"member_id": mid, "generation": gen, "benchmark_score": bench, "elo": elo, "wins": games, "draws": 0,
            "losses": 0, "same_weights_as": same or mid, "checkpoint_path": path or f"members/{mid}.pt"}


def test_winning_candidates_only_keeps_members_that_beat_the_seed(tmp_path):
    store = RunStore(tmp_path)
    (tmp_path / "members").mkdir()
    for mid in ("a", "b", "c", "e"):
        (tmp_path / "members" / f"{mid}.pt").write_bytes(b"x")
    st = {
        "seed_baseline": {"benchmark_score": 0.5},
        "members": {
            "a": _member("a", 0, 0.70, elo=1550),
            "b": _member("b", 1, 0.45),                      # lost to the seed's benchmark: excluded
            "c": _member("c", 1, 0.70, elo=1600),
            "d": _member("d", 2, 0.90),                      # checkpoint deleted: excluded
            "e": _member("e", 2, 0.65, same="a"),            # elite copy of a: same weights, counted once
            "f": _member("f", 2, 0.80, games=0, path="members/a.pt"),  # never played: excluded
        },
    }
    out = winning_candidates(st, store)
    assert [c["member_id"] for c in out] == ["c", "a"]
    assert all(c["benchmark"] > 0.5 for c in out)
