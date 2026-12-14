/** Shared primitives used across the REST/WS contract (docs/API.md). */
export type Color = "white" | "black";
/** Unix epoch milliseconds. */
export type EpochMs = number;

export type ApiErrorCode =
  | "bad_request"
  | "not_found"
  | "illegal_move"
  | "not_your_turn"
  | "game_over"
  | "ml_unavailable"
  | "stockfish_unavailable"
  | "conflict"
  | "internal";

export interface ApiErrorBody {
  error: { code: ApiErrorCode | string; message: string };
}
