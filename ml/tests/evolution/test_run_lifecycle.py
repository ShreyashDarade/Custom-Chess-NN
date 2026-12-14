"""End-to-end lifecycle of real (tiny) evolution runs in spawned child processes:
manager interface, elite preservation, inheritance, crash -> resume, pause / resume / stop."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import psutil
import pytest
import torch

from chess_ml.evolution.config import RunOptions
from chess_ml.evolution.manager import EvolutionManager
from chess_ml.evolution.run_store import RunStore
from chess_ml.inference.model_registry import ModelRegistry
from chess_ml.nn.checkpoint import read_checkpoint_payload
from chess_ml.rpc.generated import ml_service_pb2 as pb

pytestmark = pytest.mark.timeout(1500)

TINY_OPTS = RunOptions(human_eval_positions=120, puzzle_limit=12, acpl_moves=0, human_train_positions=600,
                       max_train_steps=2, crossover_prob=0.5, opening_plies=6, selfplay_opening_plies=4, workers=1)


def tiny_config(**kw) -> pb.EvolutionConfig:
    base = dict(run_name="tiny", population_size=3, generations=2, tournament_games=6, selfplay_games_per_member=2,
                benchmark_games=6, gating_games=4, max_plies=30, parallel_games=32, elite_count=1, tournament_size=2,
                seed=11, use_stockfish_metrics=False, enable_crossover=True, patience=10)
    base.update(kw)
    return pb.EvolutionConfig(**base)


def wait_for(pred, timeout: float, interval: float = 0.5):
    end = time.time() + timeout
    while time.time() < end:
        v = pred()
        if v:
            return v
        time.sleep(interval)
    raise AssertionError("timed out waiting for condition")


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture()
def manager(isolated_settings):
    reg = ModelRegistry(isolated_settings.models_dir)
    mgr = EvolutionManager(isolated_settings, reg, options=TINY_OPTS)
    yield mgr
    mgr.shutdown()


def check_consistent(store: RunStore, generations: int, population: int) -> dict:
    st = store.read_state()
    assert st["state"] == "completed"
    assert st["generation"] == generations
    assert [g["generation"] for g in st["generations"]] == list(range(generations))  # no duplicates / gaps
    assert len(st["population"]) == population
    for mid in st["population"]:
        m = st["members"][mid]
        assert m["alive"] and (store.dir / m["checkpoint_path"]).is_file()
    assert sum(1 for m in st["members"].values() if m["alive"]) == population
    champ = st["champion"]
    assert (store.dir / champ["checkpoint"]).is_file()
    assert st["games_completed"] > 0 and st["seed_baseline"]["benchmark_score"] >= 0
    return st


def test_manager_end_to_end_elites_and_inheritance(manager, isolated_settings):
    cfg = manager.default_config()
    assert cfg.population_size == 8 and cfg.seed_model_id and cfg.architecture == "transformer"
    with pytest.raises(ValueError):
        manager.start(tiny_config(population_size=1))
    with pytest.raises(ValueError):
        manager.start(tiny_config(architecture="resnet"))
    with pytest.raises(KeyError):
        manager.status("no-such-run")

    status = manager.start(tiny_config())
    rid = status.run_id
    assert status.state in {"pending", "running"} and status.config.population_size == 3
    with pytest.raises(RuntimeError):
        manager.start(tiny_config())

    events = manager.events(rid, is_active=lambda: True)
    first = next(events)
    assert first.kind == "status" and first.status.run_id == rid
    kinds = set()
    for ev in events:  # stream ends when the run ends
        kinds.add(ev.kind)
    assert {"status", "member_updated", "generation_complete"} <= kinds

    final = manager.status(rid)
    assert final.state == "completed", final.message
    assert final.current_generation == 2 and final.games_completed > 0 and final.models_trained >= 3
    assert manager.save(rid).run_id == rid  # no-op on a finished run
    assert any(r.run_id == rid for r in manager.list_runs().runs)
    hw = manager.hardware()
    assert hw.cpu_count > 0 and hw.memory_total_mb > 0 and hw.device

    detail = manager.detail(rid)
    assert len(detail.generations) == 2 and len(detail.members) == 9  # 3 per generation x (g0, g1, g2)
    assert detail.mutations and detail.latest_pairings and detail.checkpoints
    assert sum(1 for m in detail.members if m.alive) == 3

    store = RunStore(isolated_settings.runs_dir / rid)
    st = check_consistent(store, 2, 3)
    members = st["members"]
    # elite preservation: an elite's checkpoint is byte-identical to its parent's evaluated checkpoint
    last = [members[m] for m in st["population"]]
    elites = [m for m in last if m["origin"] == "elite"]
    assert elites
    for e in elites:
        parent = members[e["parent_ids"][0]]
        assert parent["is_elite"] or "survivor" in " ".join(e["mutations"])
        assert sha(store.dir / e["checkpoint_path"]) == sha(store.dir / parent["checkpoint_path"])
        assert e["hyperparams"] == parent["hyperparams"]
    # inheritance: offspring list their parents (previous generation) and their weights derive from them
    for child in [m for m in last if m["origin"] in ("mutation", "crossover")]:
        assert child["parent_ids"] and all(members[p]["generation"] == child["generation"] - 1 for p in child["parent_ids"])
        _, cs, _ = read_checkpoint_payload(store.dir / child["checkpoint_path"])
        parents = [read_checkpoint_payload(store.dir / members[p]["checkpoint_path"])[1] for p in child["parent_ids"]]
        num = den = 0.0
        for k, t in cs.items():
            if not torch.is_floating_point(t):
                continue
            ref = parents[0][k]
            if child["origin"] == "crossover":
                ref = min((p[k] for p in parents), key=lambda p: float((t - p).norm()))
            num += float((t - ref).float().norm() ** 2)
            den += float(ref.float().norm() ** 2)
        rel = (num / den) ** 0.5
        assert 0.0 < rel < 0.05, (child["member_id"], rel)  # small relative mutation of the parent
        mut_events = [e for e in st["mutations"] if e["member_id"] == child["member_id"]]
        assert any(e["kind"] == "weight_noise" for e in mut_events)


def test_kill_child_then_resume_completes(isolated_settings):
    # this run fans its phases out to a 2-process worker pool (the production code path)
    opts = RunOptions(**{**TINY_OPTS.to_dict(), "workers": 2, "stockfish_levels": (0,)})
    manager = EvolutionManager(isolated_settings, ModelRegistry(isolated_settings.models_dir), options=opts)
    rid = manager.start(tiny_config(seed=23)).run_id
    store = RunStore(isolated_settings.runs_dir / rid)
    # wait until generation 0 is mid-way (train phase done, evaluation running)
    wait_for(lambda: "train" in (store.read_state() or {}).get("scratch", {}).get("done", []), 600)
    pid = int(store.read_status_raw().get("pid", 0))
    assert pid > 0
    psutil.Process(pid).kill()
    wait_for(lambda: manager.status(rid).state == "interrupted", 60)
    before = store.read_state()
    assert before["generation"] == 0 and "train" in before["scratch"]["done"]
    trained = {mid: sha(store.dir / before["members"][mid]["checkpoint_path"]) for mid in before["population"]}

    # a restarted service sees the interrupted run and resumes it from its last checkpoint
    manager.shutdown()
    mgr2 = EvolutionManager(isolated_settings, ModelRegistry(isolated_settings.models_dir), options=opts)
    try:
        assert mgr2.status(rid).state == "interrupted"
        st = mgr2.resume(rid)
        assert st.state in {"pending", "running"}
        wait_for(lambda: mgr2.status(rid).state in {"completed", "failed"}, 900, 1.0)
        assert mgr2.status(rid).state == "completed", mgr2.status(rid).message
        final = check_consistent(store, 2, 3)
        # the completed train phase was not redone: gen-0 trained checkpoints are unchanged
        g0 = final["history"][0]["members"]
        assert set(g0) == set(trained)
        for mid, h in trained.items():
            p = store.dir / final["members"][mid]["checkpoint_path"]
            if p.exists():
                assert sha(p) == h
        assert final["members"]["g000-m00"]["trained"]
    finally:
        mgr2.shutdown()


def test_pause_resume_stop_resume(manager, isolated_settings):
    rid = manager.start(tiny_config(seed=31)).run_id
    store = RunStore(isolated_settings.runs_dir / rid)
    wait_for(lambda: manager.status(rid).state == "running" and store.read_state().get("init_done"), 600)
    st = manager.pause(rid)
    wait_for(lambda: manager.status(rid).state == "paused", 120)
    g1 = manager.status(rid).games_completed
    time.sleep(3)
    assert manager.status(rid).games_completed == g1 and manager.status(rid).state == "paused"
    st = manager.resume(rid)
    wait_for(lambda: manager.status(rid).state == "running", 60)
    st = manager.stop(rid)
    assert st.state in {"stopping", "running", "stopped"}
    wait_for(lambda: manager.status(rid).state == "stopped", 300)
    assert store.read_state()["state"] == "stopped"
    st = manager.resume(rid)  # a stopped run resumes from its last completed phase
    wait_for(lambda: manager.status(rid).state in {"completed", "failed"}, 900, 1.0)
    assert manager.status(rid).state == "completed", manager.status(rid).message
    check_consistent(store, 2, 3)
    with pytest.raises(ValueError):
        manager.resume(rid)  # completed runs cannot be resumed


def test_champion_registration_is_idempotent(isolated_settings, tmp_path):
    from chess_ml.evolution.manager import register_champion

    reg = ModelRegistry(isolated_settings.models_dir)
    store = RunStore(isolated_settings.runs_dir / "run-x")
    store.dir.mkdir(parents=True)
    ckpt = reg.resolve_path(reg.get(None))
    champ = {"member_id": "g003-m01", "generation": 3, "elo": 1540.0, "parent_ids": ["g002-m04"],
             "benchmark_score": 0.61, "human_top1": 0.31, "is_seed": False}
    default_before = reg.default_id()
    mid = register_champion(reg, store, champ, ckpt, "demo")
    assert mid == "evo-run-x-g003-m01"
    rec = reg.get(mid)
    assert rec.source == "evolution_champion" and rec.run_id == "run-x" and rec.generation == 3
    assert rec.parent_ids == ["g002-m04"] and rec.elo == 1540.0 and rec.metrics["benchmark_score"] == 0.61
    assert reg.default_id() == default_before  # promotion never changes the default model
    n = len(reg.list())
    assert register_champion(reg, store, champ, ckpt, "demo") == mid and len(reg.list()) == n
    assert register_champion(reg, store, {"member_id": "seed", "is_seed": True}, ckpt, "demo") is None
