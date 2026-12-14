import type { EpochMs } from "./common";

export interface Participant {
  label: string;
  profile_id: string;
  personality?: string;
  model_id?: string;
  elo?: number;
}

export interface TournamentConfig {
  name: string;
  /** 2..16 */
  participants: Participant[];
  /** Even number; colors balanced. */
  games_per_pair: number;
  max_concurrency: number;
  opening_variety: boolean;
  max_plies: number;
}

export interface Standing {
  /** Index into config.participants. */
  participant: number;
  label: string;
  played: number;
  wins: number;
  draws: number;
  losses: number;
  points: number;
  score: number;
  /** Relative Elo. */
  elo: number;
  /** 95% CI half-width. */
  elo_ci: number;
}

export interface CrosstableEntry {
  white: number;
  black: number;
  result: "1-0" | "0-1" | "1/2-1/2";
  game_id: string;
  plies: number;
  opening: string | null;
}

export type TournamentStatus = "running" | "finished" | "cancelled" | "failed";

export interface Tournament {
  id: string;
  name: string;
  status: TournamentStatus;
  config: TournamentConfig;
  games_total: number;
  games_finished: number;
  games_running: number;
  standings: Standing[];
  /** Absent in list responses. */
  crosstable?: CrosstableEntry[];
  avg_game_ms: number;
  moves_per_sec: number;
  created_at: EpochMs;
  updated_at: EpochMs;
}
