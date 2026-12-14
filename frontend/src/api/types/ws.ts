import type { GameState } from "./games";
import type { Tournament } from "./arena";
import type { RunEvent } from "./ml";

export type PongMessage = { type: "pong" };

export type GameSocketMessage =
  | { type: "state"; game: GameState }
  | { type: "ai_thinking"; game_id: string }
  | { type: "error"; message: string }
  | PongMessage;

export type ArenaSocketMessage =
  | { type: "tournament"; tournament: Tournament }
  | { type: "move"; game_id: string; fen: string; uci: string; san: string; ply: number }
  | PongMessage;

export type TrainingSocketMessage = { type: "run_event"; event: RunEvent } | PongMessage;
