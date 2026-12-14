/**
 * Pure transforms from analysis payloads (GameAnalysis / PositionAnalysis) to what the UI renders:
 * eval-graph rows, move-list annotations, classification counts, board arrows and badges.
 */
import type { AnalysedMove, Color, GameAnalysis, MoveClass, PositionAnalysis } from "@/api/types";
import type { BoardArrow, SquareBadge } from "@/components/board";
import type { MoveAnnotation } from "@/components/game";
import { fullmoveFromFen, START_FEN, turnFromFen } from "@/lib/chess";
import { fmtEval } from "@/lib/format";

/** Mates are mapped to ±10000 centipawns by the server. */
export const MATE_CP = 10000;
/** Centipawn clamp used for display (±10 pawns). */
export const CP_CLAMP = 1000;

export const MOVE_CLASSES: MoveClass[] = ["book", "best", "excellent", "good", "inaccuracy", "mistake", "blunder"];

export const CLASS_LABEL: Record<MoveClass, string> = {
  book: "Book",
  best: "Best",
  excellent: "Excellent",
  good: "Good",
  inaccuracy: "Inaccuracy",
  mistake: "Mistake",
  blunder: "Blunder",
};

export const CLASS_GLYPH: Partial<Record<MoveClass, string>> = {
  best: "!",
  inaccuracy: "?!",
  mistake: "?",
  blunder: "??",
};

/** Classes that count as errors (the played move gets a danger arrow). */
export function isError(cls: MoveClass): boolean {
  return cls === "inaccuracy" || cls === "mistake" || cls === "blunder";
}

/**
 * White's expected score (0..1) from a White-POV centipawn value, using Lichess's win% logistic.
 * Mate values (|cp| ≥ 10000) map to 1/0. Null stays null.
 */
export function cpToWhiteScore(cp: number | null | undefined): number | null {
  if (cp === null || cp === undefined || !Number.isFinite(cp)) return null;
  if (cp >= MATE_CP) return 1;
  if (cp <= -MATE_CP) return 0;
  const c = Math.max(-CP_CLAMP, Math.min(CP_CLAMP, cp));
  return 1 / (1 + Math.exp(-0.00368208 * c));
}

export function clampCp(cp: number | null | undefined): number | null {
  if (cp === null || cp === undefined || !Number.isFinite(cp)) return null;
  return Math.max(-CP_CLAMP, Math.min(CP_CLAMP, cp));
}

/** "12." for White's ply, "12…" for Black's, honouring a start FEN that is mid-game or Black to move. */
export function moveNumberLabel(ply: number, startFen: string = START_FEN): string {
  const blackFirst = turnFromFen(startFen) === "black";
  const offset = ply - 1 + (blackFirst ? 1 : 0);
  const num = fullmoveFromFen(startFen) + Math.floor(offset / 2);
  return offset % 2 === 0 ? `${num}.` : `${num}…`;
}

export interface EvalRow {
  ply: number;
  /** "12. Nf3" (empty label for the start position). */
  label: string;
  /** White expected score in percent (0..100). */
  win: number | null;
  /** Clamped White-POV centipawns. */
  cp: number | null;
  /** Raw cp for formatting (mate keeps ±10000). */
  rawCp: number | null;
  cls: MoveClass | null;
  color: Color | null;
  /** Win% duplicated for marker series (null when not that class). */
  blunder: number | null;
  mistake: number | null;
}

/** Rows for the eval graph: ply 0 is the start position, then one per analysed move. */
export function evalGraphRows(analysis: GameAnalysis, startFen: string = START_FEN): EvalRow[] {
  const moves = [...analysis.moves].sort((a, b) => a.ply - b.ply);
  const pct = (cp: number | null) => {
    const s = cpToWhiteScore(cp);
    return s === null ? null : Math.round(s * 1000) / 10;
  };
  const rows: EvalRow[] = [];
  const first = moves[0];
  rows.push({
    ply: 0,
    label: "Start",
    win: pct(first?.cp_before ?? null),
    cp: clampCp(first?.cp_before ?? null),
    rawCp: first?.cp_before ?? null,
    cls: null,
    color: null,
    blunder: null,
    mistake: null,
  });
  for (const m of moves) {
    const win = pct(m.cp_after);
    rows.push({
      ply: m.ply,
      label: `${moveNumberLabel(m.ply, startFen)} ${m.san}`,
      win,
      cp: clampCp(m.cp_after),
      rawCp: m.cp_after,
      cls: m.classification,
      color: m.color,
      blunder: m.classification === "blunder" ? win : null,
      mistake: m.classification === "mistake" ? win : null,
    });
  }
  return rows;
}

/** Signed eval text for a White-POV cp value (mates shown as "#"). */
export function evalText(cp: number | null): string {
  if (cp === null) return "—";
  if (cp >= MATE_CP) return "+M";
  if (cp <= -MATE_CP) return "−M";
  return fmtEval(cp);
}

/** Move-list annotations keyed by ply. */
export function annotationsFor(analysis: GameAnalysis): Record<number, MoveAnnotation> {
  const out: Record<number, MoveAnnotation> = {};
  for (const m of analysis.moves) {
    const parts = [CLASS_LABEL[m.classification]];
    if (m.cp_loss > 0 && m.classification !== "book") parts.push(`−${(m.cp_loss / 100).toFixed(2)}`);
    if (m.best_move_san && m.best_move_uci !== m.uci) parts.push(`best ${m.best_move_san}`);
    out[m.ply] = { cls: m.classification, glyph: CLASS_GLYPH[m.classification], title: parts.join(" · ") };
  }
  return out;
}

export type ClassCounts = Record<MoveClass, number>;

export function emptyCounts(): ClassCounts {
  return { book: 0, best: 0, excellent: 0, good: 0, inaccuracy: 0, mistake: 0, blunder: 0 };
}

/** Count classifications, optionally for one side only. */
export function classificationCounts(analysis: GameAnalysis, color?: Color): ClassCounts {
  const c = emptyCounts();
  for (const m of analysis.moves) if (!color || m.color === color) c[m.classification] += 1;
  return c;
}

export function moveAtPly(analysis: GameAnalysis | undefined, ply: number): AnalysedMove | undefined {
  if (!analysis || ply <= 0) return undefined;
  return analysis.moves.find((m) => m.ply === ply);
}

/**
 * Arrows for the position reached after `ply`: the engine's best move from the position
 * before it (primary) and the played move (danger) when it was an error and differs from best.
 */
export function arrowsForPly(analysis: GameAnalysis | undefined, ply: number): BoardArrow[] {
  const m = moveAtPly(analysis, ply);
  if (!m) return [];
  const arrows: BoardArrow[] = [];
  const best = m.best_move_uci;
  if (best && best.length >= 4 && best !== m.uci) {
    arrows.push({ from: best.slice(0, 2), to: best.slice(2, 4), tone: "primary" });
  }
  if (isError(m.classification) && best !== m.uci && m.uci.length >= 4) {
    arrows.push({ from: m.uci.slice(0, 2), to: m.uci.slice(2, 4), tone: "danger" });
  }
  return arrows;
}

/** Classification badge on the destination square of the move that produced `ply`. */
export function badgesForPly(analysis: GameAnalysis | undefined, ply: number): SquareBadge[] {
  const m = moveAtPly(analysis, ply);
  if (!m || m.uci.length < 4) return [];
  const glyph = CLASS_GLYPH[m.classification] ?? (m.classification === "book" ? "B" : m.classification === "excellent" ? "!" : null);
  if (!glyph) return [];
  return [{ square: m.uci.slice(2, 4), label: glyph, tone: m.classification }];
}

// ─────────────── Position analysis ───────────────

/** White expected score for a position analysis: Stockfish line 1 first, else the neural WDL. */
export function positionWhiteScore(a: PositionAnalysis | undefined, fen: string): number | null {
  if (!a) return null;
  const top = a.stockfish?.lines[0];
  if (top) {
    if (top.mate !== null && top.mate !== undefined) return top.mate > 0 ? 1 : 0;
    const s = cpToWhiteScore(top.cp);
    if (s !== null) return s;
  }
  if (a.neural) {
    const es = a.neural.eval.expected_score;
    return turnFromFen(fen) === "white" ? es : 1 - es;
  }
  return null;
}

export function positionEvalLabel(a: PositionAnalysis | undefined): string | undefined {
  const top = a?.stockfish?.lines[0];
  if (!top) return undefined;
  if (top.mate !== null && top.mate !== undefined) return top.mate > 0 ? `M${top.mate}` : `M${Math.abs(top.mate)}`;
  if (top.cp === null) return undefined;
  return (Math.abs(top.cp) / 100).toFixed(1);
}

/** Neural WDL (side-to-move POV) converted to White / Draw / Black fractions. */
export function neuralWhitePov(a: PositionAnalysis | undefined, fen: string): { white: number; draw: number; black: number } | null {
  const ev = a?.neural?.eval;
  if (!ev) return null;
  return turnFromFen(fen) === "white"
    ? { white: ev.win, draw: ev.draw, black: ev.loss }
    : { white: ev.loss, draw: ev.draw, black: ev.win };
}

/** Board arrows for a position analysis: Stockfish best (primary) + neural top moves (alt, weighted). */
export function positionArrows(a: PositionAnalysis | undefined, maxNeural = 3): BoardArrow[] {
  if (!a) return [];
  const out: BoardArrow[] = [];
  const seen = new Set<string>();
  const best = a.stockfish?.best_move;
  if (best && best.length >= 4) {
    out.push({ from: best.slice(0, 2), to: best.slice(2, 4), tone: "primary" });
    seen.add(best.slice(0, 4));
  }
  const top = a.neural?.top_moves ?? [];
  const maxP = Math.max(0.0001, ...top.map((m) => m.probability));
  for (const m of top.slice(0, maxNeural)) {
    const key = m.uci.slice(0, 4);
    if (seen.has(key) || m.uci.length < 4) continue;
    seen.add(key);
    out.push({ from: m.uci.slice(0, 2), to: m.uci.slice(2, 4), tone: "alt", weight: m.probability / maxP });
  }
  return out;
}

/** Same position? Compares the first four FEN fields (placement, turn, castling, en passant). */
export function sameFenPosition(a: string, b: string): boolean {
  const k = (f: string) => f.trim().split(/\s+/).slice(0, 4).join(" ");
  return k(a) === k(b);
}
