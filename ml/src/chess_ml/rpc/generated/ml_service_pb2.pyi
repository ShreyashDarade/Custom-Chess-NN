from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Empty(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class PlayerConditioning(_message.Message):
    __slots__ = ("target_elo", "personality", "opponent_elo", "clock_base_ms", "clock_increment_ms", "remaining_ms")
    TARGET_ELO_FIELD_NUMBER: _ClassVar[int]
    PERSONALITY_FIELD_NUMBER: _ClassVar[int]
    OPPONENT_ELO_FIELD_NUMBER: _ClassVar[int]
    CLOCK_BASE_MS_FIELD_NUMBER: _ClassVar[int]
    CLOCK_INCREMENT_MS_FIELD_NUMBER: _ClassVar[int]
    REMAINING_MS_FIELD_NUMBER: _ClassVar[int]
    target_elo: int
    personality: str
    opponent_elo: int
    clock_base_ms: int
    clock_increment_ms: int
    remaining_ms: int
    def __init__(self, target_elo: _Optional[int] = ..., personality: _Optional[str] = ..., opponent_elo: _Optional[int] = ..., clock_base_ms: _Optional[int] = ..., clock_increment_ms: _Optional[int] = ..., remaining_ms: _Optional[int] = ...) -> None: ...

class SelectMoveRequest(_message.Message):
    __slots__ = ("fen", "start_fen", "uci_history", "model_id", "profile_id", "conditioning", "seed", "coach")
    FEN_FIELD_NUMBER: _ClassVar[int]
    START_FEN_FIELD_NUMBER: _ClassVar[int]
    UCI_HISTORY_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    PROFILE_ID_FIELD_NUMBER: _ClassVar[int]
    CONDITIONING_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    COACH_FIELD_NUMBER: _ClassVar[int]
    fen: str
    start_fen: str
    uci_history: _containers.RepeatedScalarFieldContainer[str]
    model_id: str
    profile_id: str
    conditioning: PlayerConditioning
    seed: int
    coach: bool
    def __init__(self, fen: _Optional[str] = ..., start_fen: _Optional[str] = ..., uci_history: _Optional[_Iterable[str]] = ..., model_id: _Optional[str] = ..., profile_id: _Optional[str] = ..., conditioning: _Optional[_Union[PlayerConditioning, _Mapping]] = ..., seed: _Optional[int] = ..., coach: _Optional[bool] = ...) -> None: ...

class MoveCandidate(_message.Message):
    __slots__ = ("uci", "san", "probability", "prior", "q_value", "visits")
    UCI_FIELD_NUMBER: _ClassVar[int]
    SAN_FIELD_NUMBER: _ClassVar[int]
    PROBABILITY_FIELD_NUMBER: _ClassVar[int]
    PRIOR_FIELD_NUMBER: _ClassVar[int]
    Q_VALUE_FIELD_NUMBER: _ClassVar[int]
    VISITS_FIELD_NUMBER: _ClassVar[int]
    uci: str
    san: str
    probability: float
    prior: float
    q_value: float
    visits: int
    def __init__(self, uci: _Optional[str] = ..., san: _Optional[str] = ..., probability: _Optional[float] = ..., prior: _Optional[float] = ..., q_value: _Optional[float] = ..., visits: _Optional[int] = ...) -> None: ...

class WdlEval(_message.Message):
    __slots__ = ("win", "draw", "loss", "expected_score")
    WIN_FIELD_NUMBER: _ClassVar[int]
    DRAW_FIELD_NUMBER: _ClassVar[int]
    LOSS_FIELD_NUMBER: _ClassVar[int]
    EXPECTED_SCORE_FIELD_NUMBER: _ClassVar[int]
    win: float
    draw: float
    loss: float
    expected_score: float
    def __init__(self, win: _Optional[float] = ..., draw: _Optional[float] = ..., loss: _Optional[float] = ..., expected_score: _Optional[float] = ...) -> None: ...

class SelectMoveResponse(_message.Message):
    __slots__ = ("uci", "san", "candidates", "eval", "think_time_ms", "model_id", "decision_source", "inference_ms")
    UCI_FIELD_NUMBER: _ClassVar[int]
    SAN_FIELD_NUMBER: _ClassVar[int]
    CANDIDATES_FIELD_NUMBER: _ClassVar[int]
    EVAL_FIELD_NUMBER: _ClassVar[int]
    THINK_TIME_MS_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    DECISION_SOURCE_FIELD_NUMBER: _ClassVar[int]
    INFERENCE_MS_FIELD_NUMBER: _ClassVar[int]
    uci: str
    san: str
    candidates: _containers.RepeatedCompositeFieldContainer[MoveCandidate]
    eval: WdlEval
    think_time_ms: int
    model_id: str
    decision_source: str
    inference_ms: float
    def __init__(self, uci: _Optional[str] = ..., san: _Optional[str] = ..., candidates: _Optional[_Iterable[_Union[MoveCandidate, _Mapping]]] = ..., eval: _Optional[_Union[WdlEval, _Mapping]] = ..., think_time_ms: _Optional[int] = ..., model_id: _Optional[str] = ..., decision_source: _Optional[str] = ..., inference_ms: _Optional[float] = ...) -> None: ...

class EvaluateRequest(_message.Message):
    __slots__ = ("fen", "start_fen", "uci_history", "model_id", "conditioning", "top_k", "score_moves")
    FEN_FIELD_NUMBER: _ClassVar[int]
    START_FEN_FIELD_NUMBER: _ClassVar[int]
    UCI_HISTORY_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    CONDITIONING_FIELD_NUMBER: _ClassVar[int]
    TOP_K_FIELD_NUMBER: _ClassVar[int]
    SCORE_MOVES_FIELD_NUMBER: _ClassVar[int]
    fen: str
    start_fen: str
    uci_history: _containers.RepeatedScalarFieldContainer[str]
    model_id: str
    conditioning: PlayerConditioning
    top_k: int
    score_moves: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, fen: _Optional[str] = ..., start_fen: _Optional[str] = ..., uci_history: _Optional[_Iterable[str]] = ..., model_id: _Optional[str] = ..., conditioning: _Optional[_Union[PlayerConditioning, _Mapping]] = ..., top_k: _Optional[int] = ..., score_moves: _Optional[_Iterable[str]] = ...) -> None: ...

class ScoredMove(_message.Message):
    __slots__ = ("uci", "san", "probability", "rank")
    UCI_FIELD_NUMBER: _ClassVar[int]
    SAN_FIELD_NUMBER: _ClassVar[int]
    PROBABILITY_FIELD_NUMBER: _ClassVar[int]
    RANK_FIELD_NUMBER: _ClassVar[int]
    uci: str
    san: str
    probability: float
    rank: int
    def __init__(self, uci: _Optional[str] = ..., san: _Optional[str] = ..., probability: _Optional[float] = ..., rank: _Optional[int] = ...) -> None: ...

class EvaluateResponse(_message.Message):
    __slots__ = ("top_moves", "eval", "scored_moves", "predicted_elo", "model_id", "inference_ms")
    TOP_MOVES_FIELD_NUMBER: _ClassVar[int]
    EVAL_FIELD_NUMBER: _ClassVar[int]
    SCORED_MOVES_FIELD_NUMBER: _ClassVar[int]
    PREDICTED_ELO_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    INFERENCE_MS_FIELD_NUMBER: _ClassVar[int]
    top_moves: _containers.RepeatedCompositeFieldContainer[MoveCandidate]
    eval: WdlEval
    scored_moves: _containers.RepeatedCompositeFieldContainer[ScoredMove]
    predicted_elo: float
    model_id: str
    inference_ms: float
    def __init__(self, top_moves: _Optional[_Iterable[_Union[MoveCandidate, _Mapping]]] = ..., eval: _Optional[_Union[WdlEval, _Mapping]] = ..., scored_moves: _Optional[_Iterable[_Union[ScoredMove, _Mapping]]] = ..., predicted_elo: _Optional[float] = ..., model_id: _Optional[str] = ..., inference_ms: _Optional[float] = ...) -> None: ...

class EvaluateBatchRequest(_message.Message):
    __slots__ = ("requests",)
    REQUESTS_FIELD_NUMBER: _ClassVar[int]
    requests: _containers.RepeatedCompositeFieldContainer[EvaluateRequest]
    def __init__(self, requests: _Optional[_Iterable[_Union[EvaluateRequest, _Mapping]]] = ...) -> None: ...

class EvaluateBatchResponse(_message.Message):
    __slots__ = ("responses",)
    RESPONSES_FIELD_NUMBER: _ClassVar[int]
    responses: _containers.RepeatedCompositeFieldContainer[EvaluateResponse]
    def __init__(self, responses: _Optional[_Iterable[_Union[EvaluateResponse, _Mapping]]] = ...) -> None: ...

class ModelRef(_message.Message):
    __slots__ = ("model_id",)
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    model_id: str
    def __init__(self, model_id: _Optional[str] = ...) -> None: ...

class ModelInfo(_message.Message):
    __slots__ = ("model_id", "display_name", "architecture", "parameters", "source", "run_id", "generation", "elo", "human_top1", "is_default", "created_at_ms", "parent_ids")
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    DISPLAY_NAME_FIELD_NUMBER: _ClassVar[int]
    ARCHITECTURE_FIELD_NUMBER: _ClassVar[int]
    PARAMETERS_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    GENERATION_FIELD_NUMBER: _ClassVar[int]
    ELO_FIELD_NUMBER: _ClassVar[int]
    HUMAN_TOP1_FIELD_NUMBER: _ClassVar[int]
    IS_DEFAULT_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_MS_FIELD_NUMBER: _ClassVar[int]
    PARENT_IDS_FIELD_NUMBER: _ClassVar[int]
    model_id: str
    display_name: str
    architecture: str
    parameters: int
    source: str
    run_id: str
    generation: int
    elo: float
    human_top1: float
    is_default: bool
    created_at_ms: int
    parent_ids: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, model_id: _Optional[str] = ..., display_name: _Optional[str] = ..., architecture: _Optional[str] = ..., parameters: _Optional[int] = ..., source: _Optional[str] = ..., run_id: _Optional[str] = ..., generation: _Optional[int] = ..., elo: _Optional[float] = ..., human_top1: _Optional[float] = ..., is_default: _Optional[bool] = ..., created_at_ms: _Optional[int] = ..., parent_ids: _Optional[_Iterable[str]] = ...) -> None: ...

class ListModelsResponse(_message.Message):
    __slots__ = ("models", "default_model_id")
    MODELS_FIELD_NUMBER: _ClassVar[int]
    DEFAULT_MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    models: _containers.RepeatedCompositeFieldContainer[ModelInfo]
    default_model_id: str
    def __init__(self, models: _Optional[_Iterable[_Union[ModelInfo, _Mapping]]] = ..., default_model_id: _Optional[str] = ...) -> None: ...

class SkillTier(_message.Message):
    __slots__ = ("id", "label", "elo_min", "elo_max", "default_elo", "calibrated_elo", "calibrated_elo_ci", "calibration_games", "search_simulations", "temperature", "conditioning_elo")
    ID_FIELD_NUMBER: _ClassVar[int]
    LABEL_FIELD_NUMBER: _ClassVar[int]
    ELO_MIN_FIELD_NUMBER: _ClassVar[int]
    ELO_MAX_FIELD_NUMBER: _ClassVar[int]
    DEFAULT_ELO_FIELD_NUMBER: _ClassVar[int]
    CALIBRATED_ELO_FIELD_NUMBER: _ClassVar[int]
    CALIBRATED_ELO_CI_FIELD_NUMBER: _ClassVar[int]
    CALIBRATION_GAMES_FIELD_NUMBER: _ClassVar[int]
    SEARCH_SIMULATIONS_FIELD_NUMBER: _ClassVar[int]
    TEMPERATURE_FIELD_NUMBER: _ClassVar[int]
    CONDITIONING_ELO_FIELD_NUMBER: _ClassVar[int]
    id: str
    label: str
    elo_min: int
    elo_max: int
    default_elo: int
    calibrated_elo: float
    calibrated_elo_ci: float
    calibration_games: int
    search_simulations: int
    temperature: float
    conditioning_elo: int
    def __init__(self, id: _Optional[str] = ..., label: _Optional[str] = ..., elo_min: _Optional[int] = ..., elo_max: _Optional[int] = ..., default_elo: _Optional[int] = ..., calibrated_elo: _Optional[float] = ..., calibrated_elo_ci: _Optional[float] = ..., calibration_games: _Optional[int] = ..., search_simulations: _Optional[int] = ..., temperature: _Optional[float] = ..., conditioning_elo: _Optional[int] = ...) -> None: ...

class Personality(_message.Message):
    __slots__ = ("id", "label", "description")
    ID_FIELD_NUMBER: _ClassVar[int]
    LABEL_FIELD_NUMBER: _ClassVar[int]
    DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    id: str
    label: str
    description: str
    def __init__(self, id: _Optional[str] = ..., label: _Optional[str] = ..., description: _Optional[str] = ...) -> None: ...

class OpponentCatalog(_message.Message):
    __slots__ = ("tiers", "personalities")
    TIERS_FIELD_NUMBER: _ClassVar[int]
    PERSONALITIES_FIELD_NUMBER: _ClassVar[int]
    tiers: _containers.RepeatedCompositeFieldContainer[SkillTier]
    personalities: _containers.RepeatedCompositeFieldContainer[Personality]
    def __init__(self, tiers: _Optional[_Iterable[_Union[SkillTier, _Mapping]]] = ..., personalities: _Optional[_Iterable[_Union[Personality, _Mapping]]] = ...) -> None: ...

class GameResultReport(_message.Message):
    __slots__ = ("profile_id", "personality", "model_id", "opponent_rating", "ai_score", "game_id")
    PROFILE_ID_FIELD_NUMBER: _ClassVar[int]
    PERSONALITY_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    OPPONENT_RATING_FIELD_NUMBER: _ClassVar[int]
    AI_SCORE_FIELD_NUMBER: _ClassVar[int]
    GAME_ID_FIELD_NUMBER: _ClassVar[int]
    profile_id: str
    personality: str
    model_id: str
    opponent_rating: float
    ai_score: float
    game_id: str
    def __init__(self, profile_id: _Optional[str] = ..., personality: _Optional[str] = ..., model_id: _Optional[str] = ..., opponent_rating: _Optional[float] = ..., ai_score: _Optional[float] = ..., game_id: _Optional[str] = ...) -> None: ...

class HealthResponse(_message.Message):
    __slots__ = ("status", "device", "default_model_id", "stockfish_available", "version")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    DEFAULT_MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    STOCKFISH_AVAILABLE_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    status: str
    device: str
    default_model_id: str
    stockfish_available: bool
    version: str
    def __init__(self, status: _Optional[str] = ..., device: _Optional[str] = ..., default_model_id: _Optional[str] = ..., stockfish_available: _Optional[bool] = ..., version: _Optional[str] = ...) -> None: ...

class FitnessWeights(_message.Message):
    __slots__ = ("tournament_elo", "benchmark_score", "win_rate", "draw_rate", "acpl", "blunder_rate", "tactical_accuracy", "human_top1", "human_similarity", "consistency")
    TOURNAMENT_ELO_FIELD_NUMBER: _ClassVar[int]
    BENCHMARK_SCORE_FIELD_NUMBER: _ClassVar[int]
    WIN_RATE_FIELD_NUMBER: _ClassVar[int]
    DRAW_RATE_FIELD_NUMBER: _ClassVar[int]
    ACPL_FIELD_NUMBER: _ClassVar[int]
    BLUNDER_RATE_FIELD_NUMBER: _ClassVar[int]
    TACTICAL_ACCURACY_FIELD_NUMBER: _ClassVar[int]
    HUMAN_TOP1_FIELD_NUMBER: _ClassVar[int]
    HUMAN_SIMILARITY_FIELD_NUMBER: _ClassVar[int]
    CONSISTENCY_FIELD_NUMBER: _ClassVar[int]
    tournament_elo: float
    benchmark_score: float
    win_rate: float
    draw_rate: float
    acpl: float
    blunder_rate: float
    tactical_accuracy: float
    human_top1: float
    human_similarity: float
    consistency: float
    def __init__(self, tournament_elo: _Optional[float] = ..., benchmark_score: _Optional[float] = ..., win_rate: _Optional[float] = ..., draw_rate: _Optional[float] = ..., acpl: _Optional[float] = ..., blunder_rate: _Optional[float] = ..., tactical_accuracy: _Optional[float] = ..., human_top1: _Optional[float] = ..., human_similarity: _Optional[float] = ..., consistency: _Optional[float] = ...) -> None: ...

class EvolutionConfig(_message.Message):
    __slots__ = ("run_name", "population_size", "generations", "tournament_games", "selfplay_games_per_member", "benchmark_games", "elite_count", "tournament_size", "mutation_strength", "weight_noise_std", "learning_rate", "human_loss_weight", "kl_anchor_weight", "enable_crossover", "architecture", "seed_model_id", "patience", "max_plies", "parallel_games", "search_simulations", "use_stockfish_metrics", "device", "seed", "fitness_weights", "min_promotion_margin", "gating_games")
    RUN_NAME_FIELD_NUMBER: _ClassVar[int]
    POPULATION_SIZE_FIELD_NUMBER: _ClassVar[int]
    GENERATIONS_FIELD_NUMBER: _ClassVar[int]
    TOURNAMENT_GAMES_FIELD_NUMBER: _ClassVar[int]
    SELFPLAY_GAMES_PER_MEMBER_FIELD_NUMBER: _ClassVar[int]
    BENCHMARK_GAMES_FIELD_NUMBER: _ClassVar[int]
    ELITE_COUNT_FIELD_NUMBER: _ClassVar[int]
    TOURNAMENT_SIZE_FIELD_NUMBER: _ClassVar[int]
    MUTATION_STRENGTH_FIELD_NUMBER: _ClassVar[int]
    WEIGHT_NOISE_STD_FIELD_NUMBER: _ClassVar[int]
    LEARNING_RATE_FIELD_NUMBER: _ClassVar[int]
    HUMAN_LOSS_WEIGHT_FIELD_NUMBER: _ClassVar[int]
    KL_ANCHOR_WEIGHT_FIELD_NUMBER: _ClassVar[int]
    ENABLE_CROSSOVER_FIELD_NUMBER: _ClassVar[int]
    ARCHITECTURE_FIELD_NUMBER: _ClassVar[int]
    SEED_MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    PATIENCE_FIELD_NUMBER: _ClassVar[int]
    MAX_PLIES_FIELD_NUMBER: _ClassVar[int]
    PARALLEL_GAMES_FIELD_NUMBER: _ClassVar[int]
    SEARCH_SIMULATIONS_FIELD_NUMBER: _ClassVar[int]
    USE_STOCKFISH_METRICS_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    FITNESS_WEIGHTS_FIELD_NUMBER: _ClassVar[int]
    MIN_PROMOTION_MARGIN_FIELD_NUMBER: _ClassVar[int]
    GATING_GAMES_FIELD_NUMBER: _ClassVar[int]
    run_name: str
    population_size: int
    generations: int
    tournament_games: int
    selfplay_games_per_member: int
    benchmark_games: int
    elite_count: int
    tournament_size: int
    mutation_strength: float
    weight_noise_std: float
    learning_rate: float
    human_loss_weight: float
    kl_anchor_weight: float
    enable_crossover: bool
    architecture: str
    seed_model_id: str
    patience: int
    max_plies: int
    parallel_games: int
    search_simulations: int
    use_stockfish_metrics: bool
    device: str
    seed: int
    fitness_weights: FitnessWeights
    min_promotion_margin: float
    gating_games: int
    def __init__(self, run_name: _Optional[str] = ..., population_size: _Optional[int] = ..., generations: _Optional[int] = ..., tournament_games: _Optional[int] = ..., selfplay_games_per_member: _Optional[int] = ..., benchmark_games: _Optional[int] = ..., elite_count: _Optional[int] = ..., tournament_size: _Optional[int] = ..., mutation_strength: _Optional[float] = ..., weight_noise_std: _Optional[float] = ..., learning_rate: _Optional[float] = ..., human_loss_weight: _Optional[float] = ..., kl_anchor_weight: _Optional[float] = ..., enable_crossover: _Optional[bool] = ..., architecture: _Optional[str] = ..., seed_model_id: _Optional[str] = ..., patience: _Optional[int] = ..., max_plies: _Optional[int] = ..., parallel_games: _Optional[int] = ..., search_simulations: _Optional[int] = ..., use_stockfish_metrics: _Optional[bool] = ..., device: _Optional[str] = ..., seed: _Optional[int] = ..., fitness_weights: _Optional[_Union[FitnessWeights, _Mapping]] = ..., min_promotion_margin: _Optional[float] = ..., gating_games: _Optional[int] = ...) -> None: ...

class RunRef(_message.Message):
    __slots__ = ("run_id",)
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    def __init__(self, run_id: _Optional[str] = ...) -> None: ...

class RunStatus(_message.Message):
    __slots__ = ("run_id", "name", "state", "current_generation", "total_generations", "phase", "phase_progress", "games_completed", "models_trained", "champion_id", "champion_elo", "started_at_ms", "updated_at_ms", "elapsed_sec", "message", "config", "active_members")
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    CURRENT_GENERATION_FIELD_NUMBER: _ClassVar[int]
    TOTAL_GENERATIONS_FIELD_NUMBER: _ClassVar[int]
    PHASE_FIELD_NUMBER: _ClassVar[int]
    PHASE_PROGRESS_FIELD_NUMBER: _ClassVar[int]
    GAMES_COMPLETED_FIELD_NUMBER: _ClassVar[int]
    MODELS_TRAINED_FIELD_NUMBER: _ClassVar[int]
    CHAMPION_ID_FIELD_NUMBER: _ClassVar[int]
    CHAMPION_ELO_FIELD_NUMBER: _ClassVar[int]
    STARTED_AT_MS_FIELD_NUMBER: _ClassVar[int]
    UPDATED_AT_MS_FIELD_NUMBER: _ClassVar[int]
    ELAPSED_SEC_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    CONFIG_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_MEMBERS_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    name: str
    state: str
    current_generation: int
    total_generations: int
    phase: str
    phase_progress: float
    games_completed: int
    models_trained: int
    champion_id: str
    champion_elo: float
    started_at_ms: int
    updated_at_ms: int
    elapsed_sec: float
    message: str
    config: EvolutionConfig
    active_members: int
    def __init__(self, run_id: _Optional[str] = ..., name: _Optional[str] = ..., state: _Optional[str] = ..., current_generation: _Optional[int] = ..., total_generations: _Optional[int] = ..., phase: _Optional[str] = ..., phase_progress: _Optional[float] = ..., games_completed: _Optional[int] = ..., models_trained: _Optional[int] = ..., champion_id: _Optional[str] = ..., champion_elo: _Optional[float] = ..., started_at_ms: _Optional[int] = ..., updated_at_ms: _Optional[int] = ..., elapsed_sec: _Optional[float] = ..., message: _Optional[str] = ..., config: _Optional[_Union[EvolutionConfig, _Mapping]] = ..., active_members: _Optional[int] = ...) -> None: ...

class Hyperparams(_message.Message):
    __slots__ = ("learning_rate", "weight_decay", "temperature", "dirichlet_alpha", "exploration_fraction", "human_loss_weight", "kl_anchor_weight", "value_loss_weight", "search_simulations", "batch_size")
    LEARNING_RATE_FIELD_NUMBER: _ClassVar[int]
    WEIGHT_DECAY_FIELD_NUMBER: _ClassVar[int]
    TEMPERATURE_FIELD_NUMBER: _ClassVar[int]
    DIRICHLET_ALPHA_FIELD_NUMBER: _ClassVar[int]
    EXPLORATION_FRACTION_FIELD_NUMBER: _ClassVar[int]
    HUMAN_LOSS_WEIGHT_FIELD_NUMBER: _ClassVar[int]
    KL_ANCHOR_WEIGHT_FIELD_NUMBER: _ClassVar[int]
    VALUE_LOSS_WEIGHT_FIELD_NUMBER: _ClassVar[int]
    SEARCH_SIMULATIONS_FIELD_NUMBER: _ClassVar[int]
    BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    learning_rate: float
    weight_decay: float
    temperature: float
    dirichlet_alpha: float
    exploration_fraction: float
    human_loss_weight: float
    kl_anchor_weight: float
    value_loss_weight: float
    search_simulations: int
    batch_size: int
    def __init__(self, learning_rate: _Optional[float] = ..., weight_decay: _Optional[float] = ..., temperature: _Optional[float] = ..., dirichlet_alpha: _Optional[float] = ..., exploration_fraction: _Optional[float] = ..., human_loss_weight: _Optional[float] = ..., kl_anchor_weight: _Optional[float] = ..., value_loss_weight: _Optional[float] = ..., search_simulations: _Optional[int] = ..., batch_size: _Optional[int] = ...) -> None: ...

class MemberSummary(_message.Message):
    __slots__ = ("member_id", "generation", "parent_ids", "origin", "hyperparams", "fitness", "elo", "elo_ci_low", "elo_ci_high", "wins", "draws", "losses", "benchmark_score", "acpl", "blunder_rate", "tactical_accuracy", "human_top1", "human_similarity", "train_loss", "is_elite", "is_champion", "alive", "checkpoint_path", "mutations", "created_at_ms")
    MEMBER_ID_FIELD_NUMBER: _ClassVar[int]
    GENERATION_FIELD_NUMBER: _ClassVar[int]
    PARENT_IDS_FIELD_NUMBER: _ClassVar[int]
    ORIGIN_FIELD_NUMBER: _ClassVar[int]
    HYPERPARAMS_FIELD_NUMBER: _ClassVar[int]
    FITNESS_FIELD_NUMBER: _ClassVar[int]
    ELO_FIELD_NUMBER: _ClassVar[int]
    ELO_CI_LOW_FIELD_NUMBER: _ClassVar[int]
    ELO_CI_HIGH_FIELD_NUMBER: _ClassVar[int]
    WINS_FIELD_NUMBER: _ClassVar[int]
    DRAWS_FIELD_NUMBER: _ClassVar[int]
    LOSSES_FIELD_NUMBER: _ClassVar[int]
    BENCHMARK_SCORE_FIELD_NUMBER: _ClassVar[int]
    ACPL_FIELD_NUMBER: _ClassVar[int]
    BLUNDER_RATE_FIELD_NUMBER: _ClassVar[int]
    TACTICAL_ACCURACY_FIELD_NUMBER: _ClassVar[int]
    HUMAN_TOP1_FIELD_NUMBER: _ClassVar[int]
    HUMAN_SIMILARITY_FIELD_NUMBER: _ClassVar[int]
    TRAIN_LOSS_FIELD_NUMBER: _ClassVar[int]
    IS_ELITE_FIELD_NUMBER: _ClassVar[int]
    IS_CHAMPION_FIELD_NUMBER: _ClassVar[int]
    ALIVE_FIELD_NUMBER: _ClassVar[int]
    CHECKPOINT_PATH_FIELD_NUMBER: _ClassVar[int]
    MUTATIONS_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_MS_FIELD_NUMBER: _ClassVar[int]
    member_id: str
    generation: int
    parent_ids: _containers.RepeatedScalarFieldContainer[str]
    origin: str
    hyperparams: Hyperparams
    fitness: float
    elo: float
    elo_ci_low: float
    elo_ci_high: float
    wins: int
    draws: int
    losses: int
    benchmark_score: float
    acpl: float
    blunder_rate: float
    tactical_accuracy: float
    human_top1: float
    human_similarity: float
    train_loss: float
    is_elite: bool
    is_champion: bool
    alive: bool
    checkpoint_path: str
    mutations: _containers.RepeatedScalarFieldContainer[str]
    created_at_ms: int
    def __init__(self, member_id: _Optional[str] = ..., generation: _Optional[int] = ..., parent_ids: _Optional[_Iterable[str]] = ..., origin: _Optional[str] = ..., hyperparams: _Optional[_Union[Hyperparams, _Mapping]] = ..., fitness: _Optional[float] = ..., elo: _Optional[float] = ..., elo_ci_low: _Optional[float] = ..., elo_ci_high: _Optional[float] = ..., wins: _Optional[int] = ..., draws: _Optional[int] = ..., losses: _Optional[int] = ..., benchmark_score: _Optional[float] = ..., acpl: _Optional[float] = ..., blunder_rate: _Optional[float] = ..., tactical_accuracy: _Optional[float] = ..., human_top1: _Optional[float] = ..., human_similarity: _Optional[float] = ..., train_loss: _Optional[float] = ..., is_elite: _Optional[bool] = ..., is_champion: _Optional[bool] = ..., alive: _Optional[bool] = ..., checkpoint_path: _Optional[str] = ..., mutations: _Optional[_Iterable[str]] = ..., created_at_ms: _Optional[int] = ...) -> None: ...

class GenerationSummary(_message.Message):
    __slots__ = ("generation", "best_fitness", "mean_fitness", "best_elo", "mean_elo", "champion_elo", "champion_benchmark_score", "mean_benchmark_score", "mean_human_top1", "mean_train_loss", "mean_win_rate", "games_played", "duration_sec", "champion_id", "champion_changed", "improved")
    GENERATION_FIELD_NUMBER: _ClassVar[int]
    BEST_FITNESS_FIELD_NUMBER: _ClassVar[int]
    MEAN_FITNESS_FIELD_NUMBER: _ClassVar[int]
    BEST_ELO_FIELD_NUMBER: _ClassVar[int]
    MEAN_ELO_FIELD_NUMBER: _ClassVar[int]
    CHAMPION_ELO_FIELD_NUMBER: _ClassVar[int]
    CHAMPION_BENCHMARK_SCORE_FIELD_NUMBER: _ClassVar[int]
    MEAN_BENCHMARK_SCORE_FIELD_NUMBER: _ClassVar[int]
    MEAN_HUMAN_TOP1_FIELD_NUMBER: _ClassVar[int]
    MEAN_TRAIN_LOSS_FIELD_NUMBER: _ClassVar[int]
    MEAN_WIN_RATE_FIELD_NUMBER: _ClassVar[int]
    GAMES_PLAYED_FIELD_NUMBER: _ClassVar[int]
    DURATION_SEC_FIELD_NUMBER: _ClassVar[int]
    CHAMPION_ID_FIELD_NUMBER: _ClassVar[int]
    CHAMPION_CHANGED_FIELD_NUMBER: _ClassVar[int]
    IMPROVED_FIELD_NUMBER: _ClassVar[int]
    generation: int
    best_fitness: float
    mean_fitness: float
    best_elo: float
    mean_elo: float
    champion_elo: float
    champion_benchmark_score: float
    mean_benchmark_score: float
    mean_human_top1: float
    mean_train_loss: float
    mean_win_rate: float
    games_played: int
    duration_sec: float
    champion_id: str
    champion_changed: bool
    improved: bool
    def __init__(self, generation: _Optional[int] = ..., best_fitness: _Optional[float] = ..., mean_fitness: _Optional[float] = ..., best_elo: _Optional[float] = ..., mean_elo: _Optional[float] = ..., champion_elo: _Optional[float] = ..., champion_benchmark_score: _Optional[float] = ..., mean_benchmark_score: _Optional[float] = ..., mean_human_top1: _Optional[float] = ..., mean_train_loss: _Optional[float] = ..., mean_win_rate: _Optional[float] = ..., games_played: _Optional[int] = ..., duration_sec: _Optional[float] = ..., champion_id: _Optional[str] = ..., champion_changed: _Optional[bool] = ..., improved: _Optional[bool] = ...) -> None: ...

class MutationEvent(_message.Message):
    __slots__ = ("member_id", "parent_id", "generation", "kind", "detail", "magnitude")
    MEMBER_ID_FIELD_NUMBER: _ClassVar[int]
    PARENT_ID_FIELD_NUMBER: _ClassVar[int]
    GENERATION_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    DETAIL_FIELD_NUMBER: _ClassVar[int]
    MAGNITUDE_FIELD_NUMBER: _ClassVar[int]
    member_id: str
    parent_id: str
    generation: int
    kind: str
    detail: str
    magnitude: float
    def __init__(self, member_id: _Optional[str] = ..., parent_id: _Optional[str] = ..., generation: _Optional[int] = ..., kind: _Optional[str] = ..., detail: _Optional[str] = ..., magnitude: _Optional[float] = ...) -> None: ...

class PairwiseResult(_message.Message):
    __slots__ = ("a", "b", "a_wins", "draws", "b_wins")
    A_FIELD_NUMBER: _ClassVar[int]
    B_FIELD_NUMBER: _ClassVar[int]
    A_WINS_FIELD_NUMBER: _ClassVar[int]
    DRAWS_FIELD_NUMBER: _ClassVar[int]
    B_WINS_FIELD_NUMBER: _ClassVar[int]
    a: str
    b: str
    a_wins: int
    draws: int
    b_wins: int
    def __init__(self, a: _Optional[str] = ..., b: _Optional[str] = ..., a_wins: _Optional[int] = ..., draws: _Optional[int] = ..., b_wins: _Optional[int] = ...) -> None: ...

class CheckpointRecord(_message.Message):
    __slots__ = ("checkpoint_id", "member_id", "generation", "path", "kind", "created_at_ms", "elo")
    CHECKPOINT_ID_FIELD_NUMBER: _ClassVar[int]
    MEMBER_ID_FIELD_NUMBER: _ClassVar[int]
    GENERATION_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_MS_FIELD_NUMBER: _ClassVar[int]
    ELO_FIELD_NUMBER: _ClassVar[int]
    checkpoint_id: str
    member_id: str
    generation: int
    path: str
    kind: str
    created_at_ms: int
    elo: float
    def __init__(self, checkpoint_id: _Optional[str] = ..., member_id: _Optional[str] = ..., generation: _Optional[int] = ..., path: _Optional[str] = ..., kind: _Optional[str] = ..., created_at_ms: _Optional[int] = ..., elo: _Optional[float] = ...) -> None: ...

class HardwareStats(_message.Message):
    __slots__ = ("device", "cpu_percent", "memory_used_mb", "memory_total_mb", "process_rss_mb", "torch_threads", "accelerator_memory_mb", "positions_per_sec", "games_per_sec", "cpu_count")
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    CPU_PERCENT_FIELD_NUMBER: _ClassVar[int]
    MEMORY_USED_MB_FIELD_NUMBER: _ClassVar[int]
    MEMORY_TOTAL_MB_FIELD_NUMBER: _ClassVar[int]
    PROCESS_RSS_MB_FIELD_NUMBER: _ClassVar[int]
    TORCH_THREADS_FIELD_NUMBER: _ClassVar[int]
    ACCELERATOR_MEMORY_MB_FIELD_NUMBER: _ClassVar[int]
    POSITIONS_PER_SEC_FIELD_NUMBER: _ClassVar[int]
    GAMES_PER_SEC_FIELD_NUMBER: _ClassVar[int]
    CPU_COUNT_FIELD_NUMBER: _ClassVar[int]
    device: str
    cpu_percent: float
    memory_used_mb: float
    memory_total_mb: float
    process_rss_mb: float
    torch_threads: int
    accelerator_memory_mb: float
    positions_per_sec: float
    games_per_sec: float
    cpu_count: int
    def __init__(self, device: _Optional[str] = ..., cpu_percent: _Optional[float] = ..., memory_used_mb: _Optional[float] = ..., memory_total_mb: _Optional[float] = ..., process_rss_mb: _Optional[float] = ..., torch_threads: _Optional[int] = ..., accelerator_memory_mb: _Optional[float] = ..., positions_per_sec: _Optional[float] = ..., games_per_sec: _Optional[float] = ..., cpu_count: _Optional[int] = ...) -> None: ...

class RunDetail(_message.Message):
    __slots__ = ("status", "members", "generations", "mutations", "latest_pairings", "checkpoints", "hardware", "champion_history")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    MEMBERS_FIELD_NUMBER: _ClassVar[int]
    GENERATIONS_FIELD_NUMBER: _ClassVar[int]
    MUTATIONS_FIELD_NUMBER: _ClassVar[int]
    LATEST_PAIRINGS_FIELD_NUMBER: _ClassVar[int]
    CHECKPOINTS_FIELD_NUMBER: _ClassVar[int]
    HARDWARE_FIELD_NUMBER: _ClassVar[int]
    CHAMPION_HISTORY_FIELD_NUMBER: _ClassVar[int]
    status: RunStatus
    members: _containers.RepeatedCompositeFieldContainer[MemberSummary]
    generations: _containers.RepeatedCompositeFieldContainer[GenerationSummary]
    mutations: _containers.RepeatedCompositeFieldContainer[MutationEvent]
    latest_pairings: _containers.RepeatedCompositeFieldContainer[PairwiseResult]
    checkpoints: _containers.RepeatedCompositeFieldContainer[CheckpointRecord]
    hardware: HardwareStats
    champion_history: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, status: _Optional[_Union[RunStatus, _Mapping]] = ..., members: _Optional[_Iterable[_Union[MemberSummary, _Mapping]]] = ..., generations: _Optional[_Iterable[_Union[GenerationSummary, _Mapping]]] = ..., mutations: _Optional[_Iterable[_Union[MutationEvent, _Mapping]]] = ..., latest_pairings: _Optional[_Iterable[_Union[PairwiseResult, _Mapping]]] = ..., checkpoints: _Optional[_Iterable[_Union[CheckpointRecord, _Mapping]]] = ..., hardware: _Optional[_Union[HardwareStats, _Mapping]] = ..., champion_history: _Optional[_Iterable[str]] = ...) -> None: ...

class ListRunsResponse(_message.Message):
    __slots__ = ("runs",)
    RUNS_FIELD_NUMBER: _ClassVar[int]
    runs: _containers.RepeatedCompositeFieldContainer[RunStatus]
    def __init__(self, runs: _Optional[_Iterable[_Union[RunStatus, _Mapping]]] = ...) -> None: ...

class RunEvent(_message.Message):
    __slots__ = ("run_id", "kind", "ts_ms", "message", "status", "generation", "member")
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    TS_MS_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    GENERATION_FIELD_NUMBER: _ClassVar[int]
    MEMBER_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    kind: str
    ts_ms: int
    message: str
    status: RunStatus
    generation: GenerationSummary
    member: MemberSummary
    def __init__(self, run_id: _Optional[str] = ..., kind: _Optional[str] = ..., ts_ms: _Optional[int] = ..., message: _Optional[str] = ..., status: _Optional[_Union[RunStatus, _Mapping]] = ..., generation: _Optional[_Union[GenerationSummary, _Mapping]] = ..., member: _Optional[_Union[MemberSummary, _Mapping]] = ...) -> None: ...

class HumanTrainingConfig(_message.Message):
    __slots__ = ("architecture", "compact", "epochs", "batch_size", "learning_rate", "max_positions", "device", "init_model_id", "display_name")
    ARCHITECTURE_FIELD_NUMBER: _ClassVar[int]
    COMPACT_FIELD_NUMBER: _ClassVar[int]
    EPOCHS_FIELD_NUMBER: _ClassVar[int]
    BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    LEARNING_RATE_FIELD_NUMBER: _ClassVar[int]
    MAX_POSITIONS_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    INIT_MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    DISPLAY_NAME_FIELD_NUMBER: _ClassVar[int]
    architecture: str
    compact: bool
    epochs: int
    batch_size: int
    learning_rate: float
    max_positions: int
    device: str
    init_model_id: str
    display_name: str
    def __init__(self, architecture: _Optional[str] = ..., compact: _Optional[bool] = ..., epochs: _Optional[int] = ..., batch_size: _Optional[int] = ..., learning_rate: _Optional[float] = ..., max_positions: _Optional[int] = ..., device: _Optional[str] = ..., init_model_id: _Optional[str] = ..., display_name: _Optional[str] = ...) -> None: ...

class JobRef(_message.Message):
    __slots__ = ("job_id",)
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    def __init__(self, job_id: _Optional[str] = ...) -> None: ...

class MetricPoint(_message.Message):
    __slots__ = ("step", "values")
    class ValuesEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    STEP_FIELD_NUMBER: _ClassVar[int]
    VALUES_FIELD_NUMBER: _ClassVar[int]
    step: int
    values: _containers.ScalarMap[str, float]
    def __init__(self, step: _Optional[int] = ..., values: _Optional[_Mapping[str, float]] = ...) -> None: ...

class JobStatus(_message.Message):
    __slots__ = ("job_id", "kind", "state", "progress", "message", "metrics", "history", "started_at_ms", "updated_at_ms", "result_model_id")
    class MetricsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    PROGRESS_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    METRICS_FIELD_NUMBER: _ClassVar[int]
    HISTORY_FIELD_NUMBER: _ClassVar[int]
    STARTED_AT_MS_FIELD_NUMBER: _ClassVar[int]
    UPDATED_AT_MS_FIELD_NUMBER: _ClassVar[int]
    RESULT_MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    kind: str
    state: str
    progress: float
    message: str
    metrics: _containers.ScalarMap[str, float]
    history: _containers.RepeatedCompositeFieldContainer[MetricPoint]
    started_at_ms: int
    updated_at_ms: int
    result_model_id: str
    def __init__(self, job_id: _Optional[str] = ..., kind: _Optional[str] = ..., state: _Optional[str] = ..., progress: _Optional[float] = ..., message: _Optional[str] = ..., metrics: _Optional[_Mapping[str, float]] = ..., history: _Optional[_Iterable[_Union[MetricPoint, _Mapping]]] = ..., started_at_ms: _Optional[int] = ..., updated_at_ms: _Optional[int] = ..., result_model_id: _Optional[str] = ...) -> None: ...

class ListJobsResponse(_message.Message):
    __slots__ = ("jobs",)
    JOBS_FIELD_NUMBER: _ClassVar[int]
    jobs: _containers.RepeatedCompositeFieldContainer[JobStatus]
    def __init__(self, jobs: _Optional[_Iterable[_Union[JobStatus, _Mapping]]] = ...) -> None: ...
