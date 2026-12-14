import type { EpochMs } from "./common";

export interface Player {
  id: string;
  name: string;
  /** Glicko-2 rating used for matchmaking/calibration. */
  rating: number;
  rating_deviation: number;
  puzzle_rating: number;
  games_played: number;
  created_at: EpochMs;
}

export type FormResult = "win" | "draw" | "loss";

export interface PlayerStats {
  player: Player;
  games: number;
  wins: number;
  draws: number;
  losses: number;
  win_rate: number;
  draw_rate: number;
  loss_rate: number;
  as_white: { games: number; score: number };
  as_black: { games: number; score: number };
  /** From analysed games only. */
  avg_acpl: number | null;
  /** 0..100 */
  accuracy: number | null;
  /** Blunders per analysed move. */
  blunder_rate: number | null;
  puzzles: { attempted: number; solved: number; rating: number };
  by_profile: { profile_id: string; games: number; score: number }[];
  by_personality: { personality: string; games: number; score: number }[];
  /** Last 10, newest first. */
  recent_form: FormResult[];
}

export interface RatingPoint {
  ts: EpochMs;
  rating: number;
  game_id: string | null;
  kind: "game" | "puzzle" | "initial";
}

export interface CreatePlayerRequest {
  name: string;
}
