/**
 * Pure data transforms for the player dashboard (tested in dashboardTransforms.test.ts).
 */
import type { Color, GameSummary, PlayerStats, RatingPoint, Side } from "@/api/types";
import { humanize } from "@/lib/format";
import { outcomeFor } from "@/lib/gameText";

export interface RatingRow {
  [key: string]: number | string | null;
  ts: number;
  /** Game (Glicko-2) rating at this point, else null. */
  game: number | null;
  /** Puzzle rating at this point, else null. */
  puzzle: number | null;
  game_id: string | null;
  kind: RatingPoint["kind"];
}

/**
 * Rating history → chart rows sorted by time. Game and puzzle ratings become separate series;
 * "initial" points seed the game series (the account's starting rating).
 */
export function ratingRows(points: readonly RatingPoint[]): RatingRow[] {
  return [...points]
    .filter((p) => Number.isFinite(p.ts) && Number.isFinite(p.rating))
    .sort((a, b) => a.ts - b.ts)
    .map((p) => ({
      ts: p.ts,
      game: p.kind === "puzzle" ? null : Math.round(p.rating),
      puzzle: p.kind === "puzzle" ? Math.round(p.rating) : null,
      game_id: p.game_id,
      kind: p.kind,
    }));
}

/** Net change of a rating series over the history (last − first), null when < 2 points. */
export function ratingDelta(rows: readonly RatingRow[], key: "game" | "puzzle" = "game"): number | null {
  const vals = rows.map((r) => r[key]).filter((v): v is number => typeof v === "number");
  if (vals.length < 2) return null;
  return vals[vals.length - 1] - vals[0];
}

/** Score fraction 0..1. The API's `score` is a fraction; tolerate point totals (score > 1) too. */
export function scoreFraction(score: number, games: number): number | null {
  if (!games || !Number.isFinite(score)) return null;
  if (score > 1) return Math.min(1, score / games);
  return Math.max(0, score);
}

export interface BarDatum {
  id: string;
  label: string;
  games: number;
  /** 0..1 */
  score: number;
}

/** by_profile / by_personality → bars sorted by games played (desc), then score. */
export function performanceBars(
  rows: readonly { id: string; games: number; score: number }[],
  labelOf: (id: string) => string = humanize,
): BarDatum[] {
  return rows
    .map((r) => {
      const id = r.id || "default";
      return { id, label: labelOf(id), games: r.games, score: scoreFraction(r.score, r.games) ?? 0 };
    })
    .filter((b) => b.games > 0)
    .sort((a, b) => b.games - a.games || b.score - a.score || a.label.localeCompare(b.label));
}

export function profileBars(stats: Pick<PlayerStats, "by_profile">, labelOf?: (id: string) => string): BarDatum[] {
  return performanceBars(
    stats.by_profile.map((r) => ({ id: r.profile_id, games: r.games, score: r.score })),
    labelOf,
  );
}

export function personalityBars(stats: Pick<PlayerStats, "by_personality">, labelOf?: (id: string) => string): BarDatum[] {
  return performanceBars(
    stats.by_personality.map((r) => ({ id: r.personality, games: r.games, score: r.score })),
    labelOf ?? ((id) => (id === "default" ? "Balanced" : humanize(id))),
  );
}

/** Which colour the player had in a game (null if they didn't play it). */
export function playerColor(game: Pick<GameSummary, "white" | "black">, playerId: string): Color | null {
  if (game.white.player_id === playerId) return "white";
  if (game.black.player_id === playerId) return "black";
  return null;
}

export function opponentOf(game: Pick<GameSummary, "white" | "black">, playerId: string): Side {
  return playerColor(game, playerId) === "black" ? game.white : game.black;
}

export interface HistoryRow {
  id: string;
  createdAt: number;
  color: Color | null;
  opponent: Side;
  outcome: "win" | "draw" | "loss" | null;
  game: GameSummary;
}

export function historyRows(games: readonly GameSummary[], playerId: string): HistoryRow[] {
  return games.map((g) => ({
    id: g.id,
    createdAt: g.created_at,
    color: playerColor(g, playerId),
    opponent: opponentOf(g, playerId),
    outcome: g.status === "finished" ? outcomeFor(g, playerId) : null,
    game: g,
  }));
}

export interface PageInfo {
  page: number;
  pages: number;
  from: number;
  to: number;
}

/** 0-based page math for limit/offset pagination. */
export function pageInfo(offset: number, limit: number, total: number, shown: number): PageInfo {
  const pages = Math.max(1, Math.ceil(total / limit));
  const page = Math.min(pages - 1, Math.floor(offset / limit));
  return { page, pages, from: total === 0 ? 0 : offset + 1, to: offset + shown };
}
