/** Pure helpers for the opening explorer: URL line encoding, line replay, breadcrumbs, table rows. */
import type { ExplorerMove, OpeningExplorer } from "@/api/types";
import { applyUci, fullmoveFromFen, parseUci, START_FEN, turnFromFen } from "@/lib/chess";

/** Parse "e2e4,e7e5" (from ?line=) into UCI moves, dropping malformed tokens. */
export function parseLine(param: string | null | undefined): string[] {
  if (!param) return [];
  return param
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter((s) => parseUci(s) !== null);
}

export function serializeLine(line: readonly string[]): string {
  return line.join(",");
}

export interface ReplayedLine {
  /** Legal prefix of the requested line. */
  line: string[];
  sans: string[];
  /** fens[0] = start, fens[i] = after i moves. */
  fens: string[];
}

/** Replay a UCI line from a start FEN, stopping at the first illegal move. */
export function replayLine(line: readonly string[], startFen: string = START_FEN): ReplayedLine {
  const fens = [startFen];
  const sans: string[] = [];
  const legal: string[] = [];
  let cur = startFen;
  for (const u of line) {
    const r = applyUci(cur, u);
    if (!r) break;
    legal.push(u);
    sans.push(r.san);
    fens.push(r.fen);
    cur = r.fen;
  }
  return { line: legal, sans, fens };
}

export interface Crumb {
  /** Number of moves in the line up to and including this crumb. */
  depth: number;
  label: string;
}

/** Breadcrumb labels "1. e4", "1… e5", "2. Nf3" for a SAN line. */
export function breadcrumbs(sans: readonly string[], startFen: string = START_FEN): Crumb[] {
  const blackFirst = turnFromFen(startFen) === "black";
  const base = fullmoveFromFen(startFen);
  return sans.map((san, i) => {
    const offset = i + (blackFirst ? 1 : 0);
    const num = base + Math.floor(offset / 2);
    return { depth: i + 1, label: `${num}${offset % 2 === 0 ? "." : "…"} ${san}` };
  });
}

export interface ExplorerRow extends ExplorerMove {
  /** Share of games at this position that continued with this move (0..1). */
  share: number;
}

/** Table rows sorted by popularity, with each move's share of the position's games. */
export function explorerRows(explorer: OpeningExplorer | undefined): ExplorerRow[] {
  if (!explorer) return [];
  const sum = explorer.moves.reduce((s, m) => s + m.games, 0);
  const total = Math.max(explorer.total_games, sum) || 1;
  return [...explorer.moves].sort((a, b) => b.games - a.games).map((m) => ({ ...m, share: m.games / total }));
}

/** Aggregate W/D/L over all moves weighted by games (for the position summary). */
export function positionWdl(rows: readonly ExplorerRow[]): { white: number; draw: number; black: number } | null {
  const games = rows.reduce((s, r) => s + r.games, 0);
  if (!games) return null;
  const acc = rows.reduce(
    (s, r) => ({
      white: s.white + r.white_win_rate * r.games,
      draw: s.draw + r.draw_rate * r.games,
      black: s.black + r.black_win_rate * r.games,
    }),
    { white: 0, draw: 0, black: 0 },
  );
  return { white: acc.white / games, draw: acc.draw / games, black: acc.black / games };
}
