import type { GenerationSummary, MemberSummary, RunDetail, RunStatus } from "@/api/types";

export function member(over: Partial<MemberSummary> & { member_id: string }): MemberSummary {
  return {
    generation: 0,
    parent_ids: [],
    origin: "seed",
    hyperparams: null,
    fitness: 0,
    elo: 1000,
    elo_ci_low: 950,
    elo_ci_high: 1050,
    wins: 0,
    draws: 0,
    losses: 0,
    benchmark_score: 0,
    acpl: 0,
    blunder_rate: 0,
    tactical_accuracy: 0,
    human_top1: 0,
    human_similarity: 0,
    train_loss: 0,
    is_elite: false,
    is_champion: false,
    alive: true,
    checkpoint_path: "",
    mutations: [],
    created_at_ms: 0,
    ...over,
  };
}

export function generation(over: Partial<GenerationSummary> & { generation: number }): GenerationSummary {
  return {
    best_fitness: 0,
    mean_fitness: 0,
    best_elo: 0,
    mean_elo: 0,
    champion_elo: 0,
    champion_benchmark_score: 0,
    mean_benchmark_score: 0,
    mean_human_top1: 0,
    mean_train_loss: 0,
    mean_win_rate: 0,
    games_played: 0,
    duration_sec: 0,
    champion_id: "",
    champion_changed: false,
    improved: false,
    ...over,
  };
}

export function status(over: Partial<RunStatus> = {}): RunStatus {
  return {
    run_id: "run1",
    name: "Run",
    state: "running",
    current_generation: 0,
    total_generations: 10,
    phase: "selfplay",
    phase_progress: 0,
    games_completed: 0,
    models_trained: 0,
    champion_id: "",
    champion_elo: 0,
    started_at_ms: 0,
    updated_at_ms: 0,
    elapsed_sec: 0,
    message: "",
    config: null,
    active_members: 0,
    ...over,
  };
}

export function detail(over: Partial<RunDetail> = {}): RunDetail {
  return {
    status: status(),
    members: [],
    generations: [],
    mutations: [],
    latest_pairings: [],
    checkpoints: [],
    hardware: null,
    champion_history: [],
    ...over,
  };
}
