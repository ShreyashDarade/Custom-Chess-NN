/**
 * Hand-written TypeScript mirrors of proto/chess/ml/v1/ml_service.proto as serialised to JSON
 * by the Rust server: snake_case names, every scalar present (proto3 defaults), repeated -> arrays,
 * maps -> objects, nested messages may be null. 64-bit integers are typed as number.
 */

// ── Inference / catalog ─────────────────────────────────────────────

export interface ModelInfo {
  model_id: string;
  display_name: string;
  /** resnet | transformer | hybrid */
  architecture: string;
  parameters: number;
  /** human_supervised | evolution_champion | evolution_member | imported */
  source: string;
  run_id: string;
  generation: number;
  /** 0 = unknown */
  elo: number;
  /** 0 = unknown */
  human_top1: number;
  is_default: boolean;
  created_at_ms: number;
  parent_ids: string[];
}

export interface ListModelsResponse {
  models: ModelInfo[];
  default_model_id: string;
}

export interface SkillTier {
  id: string;
  label: string;
  elo_min: number;
  elo_max: number;
  default_elo: number;
  /** 0 = not enough data */
  calibrated_elo: number;
  calibrated_elo_ci: number;
  calibration_games: number;
  search_simulations: number;
  temperature: number;
  conditioning_elo: number;
}

export interface Personality {
  id: string;
  label: string;
  description: string;
}

export interface OpponentCatalog {
  tiers: SkillTier[];
  personalities: Personality[];
}

// ── Training ────────────────────────────────────────────────────────

export interface FitnessWeights {
  tournament_elo: number;
  benchmark_score: number;
  win_rate: number;
  draw_rate: number;
  acpl: number;
  blunder_rate: number;
  tactical_accuracy: number;
  human_top1: number;
  human_similarity: number;
  consistency: number;
}

export interface EvolutionConfig {
  run_name: string;
  population_size: number;
  generations: number;
  tournament_games: number;
  selfplay_games_per_member: number;
  benchmark_games: number;
  elite_count: number;
  tournament_size: number;
  mutation_strength: number;
  weight_noise_std: number;
  learning_rate: number;
  human_loss_weight: number;
  kl_anchor_weight: number;
  enable_crossover: boolean;
  architecture: string;
  seed_model_id: string;
  patience: number;
  max_plies: number;
  parallel_games: number;
  search_simulations: number;
  use_stockfish_metrics: boolean;
  /** auto | cpu | mps | cuda */
  device: string;
  seed: number;
  fitness_weights: FitnessWeights | null;
  min_promotion_margin: number;
  gating_games: number;
}

export type RunState =
  | "pending"
  | "running"
  | "paused"
  | "stopping"
  | "stopped"
  | "completed"
  | "failed"
  | "interrupted";

export type RunPhase =
  | "init"
  | "selfplay"
  | "training"
  | "tournament"
  | "benchmark"
  | "gating"
  | "selection"
  | "reproduction"
  | "idle";

export interface RunStatus {
  run_id: string;
  name: string;
  state: RunState | string;
  current_generation: number;
  /** 0 = open-ended */
  total_generations: number;
  phase: RunPhase | string;
  /** 0..1 */
  phase_progress: number;
  games_completed: number;
  models_trained: number;
  champion_id: string;
  champion_elo: number;
  started_at_ms: number;
  updated_at_ms: number;
  elapsed_sec: number;
  message: string;
  config: EvolutionConfig | null;
  active_members: number;
}

export interface Hyperparams {
  learning_rate: number;
  weight_decay: number;
  temperature: number;
  dirichlet_alpha: number;
  exploration_fraction: number;
  human_loss_weight: number;
  kl_anchor_weight: number;
  value_loss_weight: number;
  search_simulations: number;
  batch_size: number;
}

export type MemberOrigin = "seed" | "elite" | "mutation" | "crossover";

export interface MemberSummary {
  member_id: string;
  generation: number;
  parent_ids: string[];
  origin: MemberOrigin | string;
  hyperparams: Hyperparams | null;
  fitness: number;
  elo: number;
  elo_ci_low: number;
  elo_ci_high: number;
  wins: number;
  draws: number;
  losses: number;
  benchmark_score: number;
  acpl: number;
  blunder_rate: number;
  tactical_accuracy: number;
  human_top1: number;
  human_similarity: number;
  train_loss: number;
  is_elite: boolean;
  is_champion: boolean;
  alive: boolean;
  checkpoint_path: string;
  mutations: string[];
  created_at_ms: number;
}

export interface GenerationSummary {
  generation: number;
  best_fitness: number;
  mean_fitness: number;
  best_elo: number;
  mean_elo: number;
  champion_elo: number;
  champion_benchmark_score: number;
  mean_benchmark_score: number;
  mean_human_top1: number;
  mean_train_loss: number;
  mean_win_rate: number;
  games_played: number;
  duration_sec: number;
  champion_id: string;
  champion_changed: boolean;
  improved: boolean;
}

export interface MutationEvent {
  member_id: string;
  parent_id: string;
  generation: number;
  kind: string;
  detail: string;
  magnitude: number;
}

export interface PairwiseResult {
  a: string;
  b: string;
  a_wins: number;
  draws: number;
  b_wins: number;
}

export interface CheckpointRecord {
  checkpoint_id: string;
  member_id: string;
  generation: number;
  path: string;
  /** member | champion | run_state */
  kind: string;
  created_at_ms: number;
  elo: number;
}

export interface HardwareStats {
  device: string;
  cpu_percent: number;
  memory_used_mb: number;
  memory_total_mb: number;
  process_rss_mb: number;
  torch_threads: number;
  accelerator_memory_mb: number;
  positions_per_sec: number;
  games_per_sec: number;
  cpu_count: number;
}

export interface RunDetail {
  status: RunStatus | null;
  members: MemberSummary[];
  generations: GenerationSummary[];
  mutations: MutationEvent[];
  latest_pairings: PairwiseResult[];
  checkpoints: CheckpointRecord[];
  hardware: HardwareStats | null;
  champion_history: string[];
}

export interface ListRunsResponse {
  runs: RunStatus[];
}

export type RunEventKind =
  | "status"
  | "generation_complete"
  | "member_updated"
  | "champion_changed"
  | "match_batch"
  | "log";

export interface RunEvent {
  run_id: string;
  kind: RunEventKind | string;
  ts_ms: number;
  message: string;
  status: RunStatus | null;
  generation: GenerationSummary | null;
  member: MemberSummary | null;
}

export interface HumanTrainingConfig {
  architecture: string;
  compact: boolean;
  epochs: number;
  batch_size: number;
  learning_rate: number;
  max_positions: number;
  device: string;
  init_model_id: string;
  display_name: string;
}

export interface MetricPoint {
  step: number;
  values: Record<string, number>;
}

export interface JobStatus {
  job_id: string;
  kind: string;
  /** pending | running | completed | failed */
  state: string;
  progress: number;
  message: string;
  metrics: Record<string, number>;
  history: MetricPoint[];
  started_at_ms: number;
  updated_at_ms: number;
  result_model_id: string;
}

export interface ListJobsResponse {
  jobs: JobStatus[];
}
