"""Population members, their lineage and conversion to pb.MemberSummary.

A `Member` is one network in one generation. Every generation creates new Member records (an
elite carried over is a new record with origin "elite" whose checkpoint is a byte copy of its
parent's), so the full genealogy is a DAG over member ids: `parent_ids` link each record to the
record(s) it was derived from.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from chess_ml.evolution.hyperparams import Hyperparams
from chess_ml.rpc.generated import ml_service_pb2 as pb


def now_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class Member:
    member_id: str
    generation: int
    origin: str                          # seed | elite | mutation | crossover
    parent_ids: list[str] = field(default_factory=list)
    hyperparams: Hyperparams = field(default_factory=Hyperparams)
    checkpoint_path: str = ""            # relative to the run directory
    same_weights_as: str = ""            # member id whose weights this record holds unchanged (elite copies)
    trained: bool = False                # gradient step done this generation (elites stay frozen)
    alive: bool = True
    is_elite: bool = False
    is_champion: bool = False
    mutations: list[str] = field(default_factory=list)
    created_at_ms: int = field(default_factory=now_ms)
    # evaluation results for this generation
    fitness: float = 0.0
    elo: float = 0.0
    elo_ci_low: float = 0.0
    elo_ci_high: float = 0.0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    benchmark_score: float = 0.0
    benchmark_ci_low: float = 0.0
    benchmark_ci_high: float = 0.0
    benchmark_by_opponent: dict[str, float] = field(default_factory=dict)
    acpl: float = 0.0
    blunder_rate: float = 0.0
    tactical_accuracy: float = 0.0
    human_top1: float = 0.0
    human_similarity: float = 0.0
    consistency: float = 0.0
    train_loss: float = 0.0
    train_metrics: dict[str, float] = field(default_factory=dict)
    fitness_components: dict[str, float] = field(default_factory=dict)

    @property
    def win_rate(self) -> float:
        n = self.wins + self.draws + self.losses
        return self.wins / n if n else 0.0

    @property
    def draw_rate(self) -> float:
        n = self.wins + self.draws + self.losses
        return self.draws / n if n else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["hyperparams"] = self.hyperparams.as_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Member":
        d = dict(d)
        d["hyperparams"] = Hyperparams.from_dict(d.get("hyperparams", {}))
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_pb(self, run_dir_prefix: str = "") -> pb.MemberSummary:
        return pb.MemberSummary(
            member_id=self.member_id, generation=self.generation, parent_ids=list(self.parent_ids),
            origin=self.origin, hyperparams=self.hyperparams.to_pb(), fitness=self.fitness, elo=self.elo,
            elo_ci_low=self.elo_ci_low, elo_ci_high=self.elo_ci_high, wins=self.wins, draws=self.draws,
            losses=self.losses, benchmark_score=self.benchmark_score, acpl=self.acpl,
            blunder_rate=self.blunder_rate, tactical_accuracy=self.tactical_accuracy,
            human_top1=self.human_top1, human_similarity=self.human_similarity, train_loss=self.train_loss,
            is_elite=self.is_elite, is_champion=self.is_champion, alive=self.alive,
            checkpoint_path=(run_dir_prefix + self.checkpoint_path) if self.checkpoint_path else "",
            mutations=list(self.mutations), created_at_ms=self.created_at_ms,
        )


def member_id(generation: int, index: int) -> str:
    return f"g{generation:03d}-m{index:02d}"


def lineage(members: dict[str, Member], mid: str, max_depth: int = 1000) -> list[str]:
    """Ancestor chain following the first parent (most recent first)."""
    out: list[str] = []
    cur = members.get(mid)
    while cur is not None and cur.parent_ids and len(out) < max_depth:
        pid = cur.parent_ids[0]
        out.append(pid)
        cur = members.get(pid)
    return out
