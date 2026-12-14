"""Hyperparameter genome: search space, sampling and mutation.

Positive scale parameters (learning rate, weight decay, loss weights, temperature, Dirichlet alpha)
mutate log-normally: x' = clip(x * exp(N(0, sigma * strength))). Bounded fractions mutate with an
additive gaussian. Batch size moves one power of two; search simulations move by a factor of
two (only when search is enabled for the run). Every change is reported as a pb.MutationEvent.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace

import numpy as np

from chess_ml.rpc.generated import ml_service_pb2 as pb


@dataclass(frozen=True)
class Bound:
    low: float
    high: float
    log: bool = True
    kind: str = ""          # MutationEvent.kind


SPACE: dict[str, Bound] = {
    "learning_rate": Bound(1e-5, 3e-3, True, "learning_rate"),
    "weight_decay": Bound(1e-6, 1e-2, True, "weight_decay"),
    "temperature": Bound(0.3, 1.5, True, "temperature"),
    "dirichlet_alpha": Bound(0.03, 1.0, True, "exploration"),
    "exploration_fraction": Bound(0.0, 0.5, False, "exploration"),
    "human_loss_weight": Bound(0.05, 3.0, True, "loss_weights"),
    "kl_anchor_weight": Bound(0.01, 2.0, True, "loss_weights"),
    "value_loss_weight": Bound(0.1, 2.0, True, "loss_weights"),
}
BATCH_SIZES = (64, 128, 256, 512)
MAX_SEARCH_SIMULATIONS = 256


@dataclass(frozen=True)
class Hyperparams:
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    temperature: float = 1.0
    dirichlet_alpha: float = 0.3
    exploration_fraction: float = 0.05
    human_loss_weight: float = 0.5
    kl_anchor_weight: float = 0.2
    value_loss_weight: float = 1.0
    search_simulations: int = 0
    batch_size: int = 256

    def to_pb(self) -> pb.Hyperparams:
        return pb.Hyperparams(**asdict(self))

    @classmethod
    def from_pb(cls, msg: pb.Hyperparams) -> "Hyperparams":
        return cls(**{f.name: getattr(msg, f.name) for f in fields(cls)})

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Hyperparams":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def clipped(self) -> "Hyperparams":
        upd: dict = {}
        for name, b in SPACE.items():
            upd[name] = float(np.clip(getattr(self, name), b.low, b.high))
        upd["search_simulations"] = int(np.clip(self.search_simulations, 0, MAX_SEARCH_SIMULATIONS))
        upd["batch_size"] = int(min(BATCH_SIZES, key=lambda s: abs(s - self.batch_size)))
        return replace(self, **upd)


def base_hyperparams(config: pb.EvolutionConfig) -> Hyperparams:
    return Hyperparams(
        learning_rate=config.learning_rate,
        human_loss_weight=config.human_loss_weight,
        kl_anchor_weight=config.kl_anchor_weight,
        search_simulations=config.search_simulations,
    ).clipped()


@dataclass
class HyperMutation:
    name: str
    kind: str
    old: float
    new: float

    @property
    def magnitude(self) -> float:
        if self.old > 0 and self.new > 0:
            return abs(math.log(self.new / self.old))
        return abs(self.new - self.old)

    def describe(self) -> str:
        return f"{self.name}: {self.old:.4g} -> {self.new:.4g}"


def _perturb(name: str, value: float, rng: np.random.Generator, sigma: float) -> float:
    b = SPACE[name]
    if b.log:
        v = max(value, b.low) * math.exp(rng.normal(0.0, sigma))
    else:
        v = value + rng.normal(0.0, sigma * (b.high - b.low) * 0.25)
    return float(np.clip(v, b.low, b.high))


def sample_initial(base: Hyperparams, rng: np.random.Generator, spread: float = 0.5) -> tuple[Hyperparams, list[HyperMutation]]:
    """Generation-0 diversity: every continuous gene perturbed around the configured base."""
    return mutate(base, rng, strength=1.0, prob=1.0, sigma=spread, allow_search=base.search_simulations > 0)


def mutate(hp: Hyperparams, rng: np.random.Generator, strength: float = 0.5, prob: float | None = None,
           sigma: float = 0.6, allow_search: bool = False) -> tuple[Hyperparams, list[HyperMutation]]:
    """Mutate each gene with probability `prob` (default 0.25 + 0.5 * strength)."""
    strength = float(np.clip(strength, 0.0, 1.0))
    p = (0.25 + 0.5 * strength) if prob is None else prob
    s = sigma * max(strength, 0.05)
    upd: dict = {}
    events: list[HyperMutation] = []
    for name, b in SPACE.items():
        if rng.random() < p:
            old = float(getattr(hp, name))
            new = _perturb(name, old, rng, s)
            if new != old:
                upd[name] = new
                events.append(HyperMutation(name, b.kind, old, new))
    if rng.random() < p * 0.5:
        i = BATCH_SIZES.index(min(BATCH_SIZES, key=lambda x: abs(x - hp.batch_size)))
        j = int(np.clip(i + (1 if rng.random() < 0.5 else -1), 0, len(BATCH_SIZES) - 1))
        if j != i:
            upd["batch_size"] = BATCH_SIZES[j]
            events.append(HyperMutation("batch_size", "batch_size", hp.batch_size, BATCH_SIZES[j]))
    if allow_search and hp.search_simulations > 0 and rng.random() < p * 0.5:
        new = int(np.clip(round(hp.search_simulations * (2.0 if rng.random() < 0.5 else 0.5)), 2, MAX_SEARCH_SIMULATIONS))
        if new != hp.search_simulations:
            upd["search_simulations"] = new
            events.append(HyperMutation("search_simulations", "search", hp.search_simulations, new))
    return replace(hp, **upd).clipped(), events


def crossover(a: Hyperparams, b: Hyperparams, rng: np.random.Generator) -> Hyperparams:
    """Uniform gene-wise crossover of two genomes."""
    return Hyperparams(**{f.name: getattr(a if rng.random() < 0.5 else b, f.name) for f in fields(Hyperparams)})


def within_bounds(hp: Hyperparams) -> bool:
    for name, b in SPACE.items():
        v = getattr(hp, name)
        if not (b.low - 1e-12 <= v <= b.high + 1e-12):
            return False
    return hp.batch_size in BATCH_SIZES and 0 <= hp.search_simulations <= MAX_SEARCH_SIMULATIONS
