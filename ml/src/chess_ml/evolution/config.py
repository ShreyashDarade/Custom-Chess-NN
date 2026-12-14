"""EvolutionConfig defaults, normalisation (zero = default) and validation, plus internal options."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, fields

from chess_ml.evolution.fitness import DEFAULT_WEIGHTS, weights_from_pb
from chess_ml.rpc.generated import ml_service_pb2 as pb

# Laptop-CPU defaults (see docs/EVOLUTION.md "Defaults").
DEFAULTS = dict(
    population_size=8,
    generations=30,
    tournament_games=224,
    selfplay_games_per_member=64,
    benchmark_games=40,
    elite_count=2,
    tournament_size=3,
    mutation_strength=0.5,
    weight_noise_std=0.01,
    learning_rate=2e-4,
    human_loss_weight=0.5,
    kl_anchor_weight=0.2,
    enable_crossover=True,
    patience=4,
    max_plies=240,
    parallel_games=64,
    search_simulations=0,
    use_stockfish_metrics=True,
    device="auto",
    min_promotion_margin=0.02,
    gating_games=60,
)

# fields where 0 / "" is replaced by the default ("zero-valued fields = use defaults")
_ZERO_IS_DEFAULT = (
    "population_size", "tournament_games", "selfplay_games_per_member", "benchmark_games", "elite_count",
    "tournament_size", "mutation_strength", "weight_noise_std", "learning_rate", "human_loss_weight",
    "kl_anchor_weight", "patience", "max_plies", "parallel_games", "min_promotion_margin", "gating_games",
)


def default_config() -> pb.EvolutionConfig:
    cfg = pb.EvolutionConfig(**DEFAULTS)
    cfg.fitness_weights.CopyFrom(pb.FitnessWeights(**DEFAULT_WEIGHTS))
    return cfg


def normalize_config(config: pb.EvolutionConfig, seed_architecture: str, seed_model_id: str) -> pb.EvolutionConfig:
    """Fill defaults for zero-valued fields and validate. Raises ValueError on invalid values.

    Literal fields: `generations` (0 = open-ended, stop on patience), `search_simulations`
    (0 = pure policy), booleans (`enable_crossover`, `use_stockfish_metrics`)."""
    cfg = pb.EvolutionConfig()
    cfg.CopyFrom(config)
    for name in _ZERO_IS_DEFAULT:
        if getattr(cfg, name) == 0:
            setattr(cfg, name, DEFAULTS[name])
    if not cfg.device:
        cfg.device = "auto"
    if not cfg.seed_model_id:
        cfg.seed_model_id = seed_model_id
    if not cfg.architecture:
        cfg.architecture = seed_architecture
    if not cfg.run_name:
        cfg.run_name = time.strftime("evolution-%Y%m%d-%H%M%S")
    if cfg.seed == 0:
        cfg.seed = int(time.time() * 1000) % (2**31 - 1) or 1
    w = weights_from_pb(cfg.fitness_weights if cfg.HasField("fitness_weights") else None)
    cfg.fitness_weights.CopyFrom(pb.FitnessWeights(**w))

    errs: list[str] = []
    if not 2 <= cfg.population_size <= 128:
        errs.append("population_size must be in [2, 128]")
    if cfg.elite_count >= cfg.population_size:
        errs.append("elite_count must be < population_size")
    if cfg.tournament_size > cfg.population_size:
        errs.append("tournament_size must be <= population_size")
    if not 0.0 < cfg.mutation_strength <= 1.0:
        errs.append("mutation_strength must be in (0, 1]")
    if not 0.0 < cfg.weight_noise_std <= 0.5:
        errs.append("weight_noise_std must be in (0, 0.5]")
    if not 0.0 < cfg.learning_rate <= 0.1:
        errs.append("learning_rate must be in (0, 0.1]")
    if cfg.human_loss_weight < 0 or cfg.kl_anchor_weight < 0:
        errs.append("loss weights must be >= 0")
    if not 0.0 <= cfg.min_promotion_margin <= 1.0:
        errs.append("min_promotion_margin must be in [0, 1]")
    if cfg.max_plies < 20 or cfg.max_plies > 2000:
        errs.append("max_plies must be in [20, 2000]")
    if cfg.parallel_games > 4096:
        errs.append("parallel_games must be <= 4096")
    if cfg.search_simulations > 1024:
        errs.append("search_simulations must be <= 1024")
    if cfg.generations > 10000:
        errs.append("generations must be <= 10000")
    if cfg.gating_games < 2 or cfg.benchmark_games < 2 or cfg.tournament_games < 2:
        errs.append("game budgets must be >= 2")
    if cfg.device not in {"auto", "cpu", "mps", "cuda"}:
        errs.append("device must be auto | cpu | mps | cuda")
    if cfg.architecture != seed_architecture:
        errs.append(f"architecture {cfg.architecture!r} does not match the seed model ({seed_architecture!r})")
    if errs:
        raise ValueError("; ".join(errs))
    return cfg


@dataclass
class RunOptions:
    """Internal knobs not exposed in the proto (stored in state.json for reproducibility)."""

    play_elo: float = 1900.0            # conditioning Elo for every network game
    play_personality: str = "balanced_tournament"
    eval_temperature: float = 0.2       # tournament / benchmark / gating move sampling temperature
    opening_plies: int = 8              # max book plies for evaluation games
    selfplay_opening_plies: int = 6
    human_eval_positions: int = 2000    # fixed val.npz subset for human_top1 / similarity
    human_train_positions: int = 0      # 0 = all of train.npz
    puzzle_limit: int = 300             # fitness-split puzzles per member
    acpl_moves: int = 40                # moves sampled per member for Stockfish ACPL
    acpl_depth: int = 8
    stockfish_levels: tuple[int, ...] = (0,)
    stockfish_nodes: int = 2000
    stockfish_pool: int = 4
    crossover_prob: float = 0.3
    init_noise_multiplier: float = 1.0  # gen-0 weight noise = weight_noise_std * this
    max_train_steps: int = 0            # cap per member (0 = one pass over self-play samples)
    min_offspring_fraction: float = 0.34
    torch_threads: int = 0              # 0 = settings / heuristic
    workers: int = 0                    # worker processes for the phases (0 = auto: min(4, cores // 3); 1 = in-process)
    worker_torch_threads: int = 1       # torch threads inside each worker process

    def to_dict(self) -> dict:
        d = asdict(self)
        d["stockfish_levels"] = list(self.stockfish_levels)
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "RunOptions":
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        if "stockfish_levels" in d:
            d["stockfish_levels"] = tuple(d["stockfish_levels"])
        return cls(**{k: v for k, v in d.items() if k in names})
