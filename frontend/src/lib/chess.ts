import { Chess } from "chess.js";
import type { Color } from "@/api/types";

export const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

export interface UciMove {
  from: string;
  to: string;
  promotion?: "q" | "r" | "b" | "n";
}

const SQ = /^[a-h][1-8]$/;

export function parseUci(uci: string): UciMove | null {
  if (uci.length < 4 || uci.length > 5) return null;
  const from = uci.slice(0, 2);
  const to = uci.slice(2, 4);
  if (!SQ.test(from) || !SQ.test(to)) return null;
  const p = uci[4];
  if (p !== undefined && !"qrbn".includes(p)) return null;
  return p ? { from, to, promotion: p as UciMove["promotion"] } : { from, to };
}

/** Validate a FEN with chess.js. Returns an error message or null when valid. */
export function validateFen(fen: string): string | null {
  const trimmed = fen.trim();
  if (!trimmed) return "Enter a FEN";
  try {
    new Chess(trimmed);
    return null;
  } catch (e) {
    return e instanceof Error ? e.message.replace(/^Invalid FEN: /i, "") : "Invalid FEN";
  }
}

export function turnFromFen(fen: string): Color {
  return fen.split(" ")[1] === "b" ? "black" : "white";
}

/** Fullmove number from FEN, used to number move lists that start mid-game. */
export function fullmoveFromFen(fen: string): number {
  const n = Number(fen.split(" ")[5]);
  return Number.isFinite(n) && n > 0 ? n : 1;
}

/** Legal moves (UCI) for a FEN, client-side. Used where the server provides no legal_moves list. */
export function legalMovesUci(fen: string): string[] {
  try {
    const c = new Chess(fen);
    return c.moves({ verbose: true }).map((m) => `${m.from}${m.to}${m.promotion ?? ""}`);
  } catch {
    return [];
  }
}

export interface AppliedMove {
  fen: string;
  san: string;
  uci: string;
  inCheck: boolean;
}

/** Apply a UCI move client-side; null if illegal. */
export function applyUci(fen: string, uci: string): AppliedMove | null {
  const m = parseUci(uci);
  if (!m) return null;
  try {
    const c = new Chess(fen);
    const res = c.move({ from: m.from, to: m.to, promotion: m.promotion });
    return { fen: c.fen(), san: res.san, uci, inCheck: c.inCheck() };
  } catch {
    return null;
  }
}

/** Convert a UCI line to SAN from a FEN; stops at the first illegal move. */
export function uciLineToSan(fen: string, line: string[]): string[] {
  const out: string[] = [];
  let cur = fen;
  for (const u of line) {
    const r = applyUci(cur, u);
    if (!r) break;
    out.push(r.san);
    cur = r.fen;
  }
  return out;
}

export function isCheckFen(fen: string): boolean {
  try {
    return new Chess(fen).inCheck();
  } catch {
    return false;
  }
}

/** Square of the king of `color` in a FEN placement. */
export function kingSquare(fen: string, color: Color): string | null {
  const rows = fen.split(" ")[0]?.split("/") ?? [];
  const target = color === "white" ? "K" : "k";
  for (let r = 0; r < rows.length; r++) {
    let file = 0;
    for (const ch of rows[r]) {
      if (/\d/.test(ch)) file += Number(ch);
      else {
        if (ch === target) return `${"abcdefgh"[file]}${8 - r}`;
        file++;
      }
    }
  }
  return null;
}

/** Format SAN moves as numbered pairs given the starting fullmove and color. */
export interface MovePair {
  number: number;
  white?: { san: string; ply: number };
  black?: { san: string; ply: number };
}

export function pairMoves(sans: string[], startFen: string = START_FEN): MovePair[] {
  const startNum = fullmoveFromFen(startFen);
  const blackFirst = turnFromFen(startFen) === "black";
  const pairs: MovePair[] = [];
  let ply = 1;
  let idx = 0;
  let num = startNum;
  if (blackFirst && sans.length > 0) {
    pairs.push({ number: num, black: { san: sans[0], ply: 1 } });
    idx = 1;
    ply = 2;
    num++;
  }
  for (; idx < sans.length; idx += 2) {
    const pair: MovePair = { number: num++, white: { san: sans[idx], ply } };
    ply++;
    if (idx + 1 < sans.length) {
      pair.black = { san: sans[idx + 1], ply };
      ply++;
    }
    pairs.push(pair);
  }
  return pairs;
}

export function opposite(c: Color): Color {
  return c === "white" ? "black" : "white";
}
