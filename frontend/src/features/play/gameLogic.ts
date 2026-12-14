import type { AiInsight, Color, CreateGameRequest, GameState, MoveRecord, Side } from "@/api/types";
import { START_FEN, turnFromFen } from "@/lib/chess";

/**
 * Merge an incoming game snapshot with the cached one, ignoring stale snapshots
 * (e.g. a REST response that arrives after a newer WebSocket push).
 */
export function mergeGameState(prev: GameState | undefined, next: GameState): GameState {
  if (!prev || prev.id !== next.id) return next;
  if (next.moves.length < prev.moves.length) return prev;
  if (next.moves.length === prev.moves.length && next.updated_at < prev.updated_at) return prev;
  return next;
}

/** FEN shown for a history ply (0 = start position). */
export function fenAtPly(game: Pick<GameState, "start_fen" | "moves" | "fen">, ply: number): string {
  if (ply <= 0) return game.start_fen || START_FEN;
  const m: MoveRecord | undefined = game.moves[ply - 1];
  return m ? m.fen_after : game.fen;
}

/** The AI's colour for insight purposes: the only AI side, or the colour of the last mover. */
export function insightColor(game: Pick<GameState, "white" | "black" | "moves" | "fen">): Color {
  const wAi = game.white.kind === "ai";
  const bAi = game.black.kind === "ai";
  if (wAi && !bAi) return "white";
  if (bAi && !wAi) return "black";
  const last = game.moves[game.moves.length - 1];
  if (last) return last.color;
  return turnFromFen(game.fen) === "white" ? "black" : "white";
}

/** Convert the AI's side-to-move eval into White's point of view. */
export function insightWhitePov(insight: AiInsight, aiColor: Color): { win: number; draw: number; loss: number; expected: number } {
  const e = insight.eval;
  if (aiColor === "white") return { win: e.win, draw: e.draw, loss: e.loss, expected: e.expected_score };
  return { win: e.loss, draw: e.draw, loss: e.win, expected: 1 - e.expected_score };
}

/** Whether a human may move right now (the human-to-move check for human_vs_ai and hotseat games). */
export function humanCanMove(game: GameState): boolean {
  if (game.status !== "active" || game.ai_thinking) return false;
  const side: Side = game.turn === "white" ? game.white : game.black;
  return side.kind === "human";
}

/** Orientation that puts the human at the bottom (white for AI-vs-AI). */
export function defaultOrientation(game: Pick<GameState, "white" | "black">): Color {
  if (game.black.kind === "human" && game.white.kind !== "human") return "black";
  return "white";
}

/** Build the CreateGame body for a rematch: same settings, colours swapped. */
export function rematchRequest(game: GameState): CreateGameRequest {
  const tc = game.clock ? { base_ms: game.clock.base_ms, increment_ms: game.clock.increment_ms } : null;
  const startFen = game.start_fen && game.start_fen !== START_FEN ? game.start_fen : undefined;
  const spec = (s: Side) => ({
    profile_id: s.profile_id ?? "intermediate",
    personality: s.personality ?? undefined,
    model_id: s.model_id || undefined,
    elo: s.elo || undefined,
  });
  if (game.mode === "ai_vs_ai") {
    return { mode: "ai_vs_ai", white_ai: spec(game.black), black_ai: spec(game.white), time_control: tc, start_fen: startFen };
  }
  if (game.mode === "human_vs_human") {
    return { mode: "human_vs_human", time_control: tc, start_fen: startFen };
  }
  const humanIsWhite = game.white.kind === "human";
  const human = humanIsWhite ? game.white : game.black;
  const ai = humanIsWhite ? game.black : game.white;
  return {
    mode: "human_vs_ai",
    player_id: human.player_id ?? undefined,
    human_color: humanIsWhite ? "black" : "white",
    ai: spec(ai),
    time_control: tc,
    start_fen: startFen,
  };
}

/** Abort is only allowed before ply 2. */
export function canAbort(game: GameState): boolean {
  return game.status === "active" && game.moves.length < 2;
}
