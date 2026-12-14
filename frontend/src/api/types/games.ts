import type { Color, EpochMs } from "./common";

export type GameMode = "human_vs_ai" | "ai_vs_ai" | "human_vs_human" | "imported";
export type GameStatus = "active" | "finished" | "aborted";
export type GameResult = "1-0" | "0-1" | "1/2-1/2" | "*";
export type Termination =
  | "checkmate"
  | "stalemate"
  | "resignation"
  | "timeout"
  | "threefold_repetition"
  | "fifty_move_rule"
  | "insufficient_material"
  | "agreement"
  | "aborted"
  | "max_plies";

export interface Side {
  kind: "human" | "ai";
  name: string;
  /** Human only. */
  player_id: string | null;
  /** AI only: beginner|casual|intermediate|advanced|expert|master. */
  profile_id: string | null;
  /** AI only. */
  personality: string | null;
  /** AI only ("" / null = default model). */
  model_id: string | null;
  /** Human rating or AI conditioning Elo. */
  elo: number;
}

export interface MoveRecord {
  /** 1-based. */
  ply: number;
  uci: string;
  san: string;
  fen_after: string;
  color: Color;
  /** Mover's remaining clock after the move. */
  clock_ms: number | null;
  /** Wall time spent on the move. */
  think_ms: number;
}

export interface WdlEval {
  win: number;
  draw: number;
  loss: number;
  expected_score: number;
}

export interface AiCandidate {
  uci: string;
  san: string;
  probability: number;
  prior: number;
  q_value: number;
  visits: number;
}

/** Last AI decision, straight from SelectMoveResponse. */
export interface AiInsight {
  candidates: AiCandidate[];
  /** Side-to-move POV of the AI at decision time (proto WdlEval convention). */
  eval: WdlEval;
  think_time_ms: number;
  decision_source: string;
  model_id: string;
  inference_ms: number;
}

export interface GameClock {
  base_ms: number;
  increment_ms: number;
  white_ms: number;
  black_ms: number;
  running: Color | null;
  server_ts: EpochMs;
}

export interface Opening {
  eco: string;
  name: string;
}

export interface GameState {
  id: string;
  mode: GameMode;
  status: GameStatus;
  result: GameResult;
  termination: Termination | null;
  white: Side;
  black: Side;
  start_fen: string;
  fen: string;
  turn: Color;
  in_check: boolean;
  /** UCI; empty when not active. */
  legal_moves: string[];
  moves: MoveRecord[];
  clock: GameClock | null;
  ai_thinking: boolean;
  last_ai: AiInsight | null;
  opening: Opening | null;
  tournament_id: string | null;
  has_analysis: boolean;
  created_at: EpochMs;
  updated_at: EpochMs;
}

export type GameSummary = Pick<
  GameState,
  "id" | "mode" | "status" | "result" | "termination" | "white" | "black" | "opening" | "created_at" | "updated_at"
> & { ply_count: number; has_analysis: boolean };

export interface GameList {
  games: GameSummary[];
  total: number;
}

export interface AiSpec {
  profile_id: string;
  personality?: string;
  model_id?: string;
  elo?: number;
}

export interface TimeControl {
  base_ms: number;
  increment_ms: number;
}

export interface CreateGameRequest {
  mode: "human_vs_ai" | "ai_vs_ai" | "human_vs_human";
  player_id?: string;
  human_color?: Color | "random";
  ai?: AiSpec;
  white_ai?: AiSpec;
  black_ai?: AiSpec;
  time_control?: TimeControl | null;
  start_fen?: string;
}

export interface GameListQuery {
  player_id?: string;
  status?: GameStatus;
  mode?: GameMode;
  limit?: number;
  offset?: number;
}

export interface ImportPgnRequest {
  pgn: string;
  player_id?: string;
}
