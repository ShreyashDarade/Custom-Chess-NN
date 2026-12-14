import type { Color, EpochMs } from "./common";
import type { AiInsight, WdlEval } from "./games";

export interface StockfishLine {
  multipv: number;
  /** White's point of view. */
  cp: number | null;
  /** White's point of view. */
  mate: number | null;
  pv_uci: string[];
  pv_san: string[];
}

export interface PositionAnalysis {
  fen: string;
  stockfish: null | {
    depth: number;
    best_move: string;
    best_move_san: string;
    lines: StockfishLine[];
  };
  neural: null | {
    top_moves: { uci: string; san: string; probability: number }[];
    /** Side to move. */
    eval: WdlEval;
    predicted_elo: number;
    model_id: string;
  };
}

/** POST /api/analysis/suggest: the move a skill tier's move selector would play (two-player coach). */
export interface MoveSuggestionRequest {
  fen: string;
  profile_id?: string;
  personality?: string;
  model_id?: string;
  elo?: number;
  start_fen?: string;
  uci_history?: string[];
}

export interface MoveSuggestion {
  fen: string;
  uci: string;
  san: string;
  profile_id: string;
  insight: AiInsight;
}

export interface PositionAnalysisRequest {
  fen: string;
  depth?: number;
  multipv?: number;
  elo?: number;
  personality?: string;
  model_id?: string;
}

export type MoveClass = "book" | "best" | "excellent" | "good" | "inaccuracy" | "mistake" | "blunder";

export interface AnalysedMove {
  ply: number;
  color: Color;
  san: string;
  uci: string;
  /** White POV, mate mapped to ±10000. */
  cp_before: number | null;
  cp_after: number | null;
  cp_loss: number;
  classification: MoveClass;
  best_move_uci: string;
  best_move_san: string;
  human_probability: number | null;
  human_rank: number | null;
}

export interface SideSummary {
  acpl: number;
  accuracy: number;
  blunders: number;
  mistakes: number;
  inaccuracies: number;
  human_likeness: number | null;
}

export interface GameAnalysis {
  game_id: string;
  depth: number;
  created_at: EpochMs;
  moves: AnalysedMove[];
  summary: Record<Color, SideSummary>;
}
