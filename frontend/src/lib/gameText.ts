import type { Color, GameResult, GameState, GameSummary, Side, Termination } from "@/api/types";
import { humanize } from "./format";

export const TERMINATION_TEXT: Record<Termination, string> = {
  checkmate: "checkmate",
  stalemate: "stalemate",
  resignation: "resignation",
  timeout: "time forfeit",
  threefold_repetition: "threefold repetition",
  fifty_move_rule: "fifty-move rule",
  insufficient_material: "insufficient material",
  agreement: "agreement",
  aborted: "aborted",
  max_plies: "move limit (adjudicated)",
};

export function winnerOf(result: GameResult): Color | "draw" | null {
  if (result === "1-0") return "white";
  if (result === "0-1") return "black";
  if (result === "1/2-1/2") return "draw";
  return null;
}

/** "White wins by checkmate", "Draw by stalemate", "Game aborted". */
export function resultHeadline(result: GameResult, termination: Termination | null, status?: string): string {
  if (status === "aborted" || termination === "aborted") return "Game aborted";
  const w = winnerOf(result);
  const by = termination ? ` by ${TERMINATION_TEXT[termination]}` : "";
  if (w === "white") return `White wins${by}`;
  if (w === "black") return `Black wins${by}`;
  if (w === "draw") return `Draw${by}`;
  return "In progress";
}

/** A real player name, or null for missing ones and PGN's "?" placeholder. */
export function knownName(name: string | null | undefined): string | null {
  const n = (name ?? "").trim();
  return n && !/^\?+$/.test(n) ? n : null;
}

/** Display name of one side; unnamed humans fall back to their colour when it is known. */
export function sideLabel(side: Side, color?: Color): string {
  const name = knownName(side.name);
  if (side.kind === "human") return name ?? (color ? (color === "white" ? "White" : "Black") : "Player");
  return name ?? `${humanize(side.profile_id)} AI`;
}

/** Result from the point of view of a given player id ("win" | "draw" | "loss" | null). */
export function outcomeFor(
  game: Pick<GameState | GameSummary, "result" | "white" | "black">,
  playerId: string,
): "win" | "draw" | "loss" | null {
  const w = winnerOf(game.result);
  if (!w) return null;
  const color: Color | null =
    game.white.player_id === playerId ? "white" : game.black.player_id === playerId ? "black" : null;
  if (!color) return null;
  if (w === "draw") return "draw";
  return w === color ? "win" : "loss";
}

export function humanColor(game: Pick<GameState, "white" | "black">): Color | null {
  if (game.white.kind === "human" && game.black.kind !== "human") return "white";
  if (game.black.kind === "human" && game.white.kind !== "human") return "black";
  if (game.white.kind === "human") return "white";
  return null;
}

export const MODE_LABEL: Record<string, string> = {
  human_vs_ai: "vs AI",
  ai_vs_ai: "AI vs AI",
  human_vs_human: "Two players",
  imported: "Imported",
};
