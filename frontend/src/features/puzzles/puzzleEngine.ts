/**
 * Puzzle state machine (pure). Lichess convention: moves[0] is the opponent's setup move,
 * the solver plays moves[1], moves[3], …; the opponent replies with moves[2], moves[4], ….
 *
 * setup ──applySetup──▶ solving ──correct──▶ opponent ──applyReply──▶ solving … ──▶ solved
 *                          └──wrong──▶ failed ──revealNext…──▶ (solution shown)
 */
import { Chess } from "chess.js";
import type { Color, Puzzle } from "@/api/types";
import { applyUci, legalMovesUci, opposite, parseUci, turnFromFen } from "@/lib/chess";

export type PuzzleStatus = "setup" | "solving" | "opponent" | "solved" | "failed";

export interface PlayedMove {
  uci: string;
  san: string;
  by: "solver" | "opponent";
}

export interface PuzzleState {
  puzzle: Puzzle;
  /** fens[0] = puzzle.fen; one more per applied move. */
  fens: string[];
  played: PlayedMove[];
  /** Index of the next expected move in puzzle.moves. */
  index: number;
  status: PuzzleStatus;
  hintLevel: 0 | 1 | 2;
  /** Last rejected solver move (for feedback). */
  wrongMove: string | null;
  /** True once the solution is being revealed after a failure. */
  revealing: boolean;
}

export type MoveVerdict = "correct" | "solved" | "wrong" | "illegal" | "ignored";

export function createPuzzleState(puzzle: Puzzle): PuzzleState {
  return { puzzle, fens: [puzzle.fen], played: [], index: 0, status: "setup", hintLevel: 0, wrongMove: null, revealing: false };
}

/** The solver plays the side to move after the setup move, i.e. the opposite of the FEN's side to move. */
export function solverColor(puzzle: Puzzle): Color {
  return opposite(turnFromFen(puzzle.fen));
}

export function currentFen(s: PuzzleState): string {
  return s.fens[s.fens.length - 1];
}

export function lastMove(s: PuzzleState): { from: string; to: string } | null {
  const m = s.played[s.played.length - 1];
  const p = m ? parseUci(m.uci) : null;
  return p ? { from: p.from, to: p.to } : null;
}

/** Solver moves the player has to find (moves[1], moves[3], …). */
export function solverMoveCount(puzzle: Puzzle): number {
  return Math.floor(puzzle.moves.length / 2);
}

export function solverMovesFound(s: PuzzleState): number {
  return s.played.filter((m) => m.by === "solver").length;
}

function push(s: PuzzleState, uci: string, by: PlayedMove["by"]): PuzzleState | null {
  const r = applyUci(currentFen(s), uci);
  if (!r) return null;
  return { ...s, fens: [...s.fens, r.fen], played: [...s.played, { uci, san: r.san, by }], index: s.index + 1 };
}

/** Apply the opponent's setup move (moves[0]). */
export function applySetup(s: PuzzleState): PuzzleState {
  if (s.status !== "setup") return s;
  const first = s.puzzle.moves[0];
  if (!first) return { ...s, status: "solved" };
  const next = push(s, first, "opponent");
  if (!next) return { ...s, status: "failed" };
  return { ...next, status: next.index >= s.puzzle.moves.length ? "solved" : "solving" };
}

/** True when `uci` from `fen` gives checkmate (puzzles accept any mating move). */
export function isMatingMove(fen: string, uci: string): boolean {
  const m = parseUci(uci);
  if (!m) return false;
  try {
    const c = new Chess(fen);
    c.move({ from: m.from, to: m.to, promotion: m.promotion });
    return c.isCheckmate();
  } catch {
    return false;
  }
}

/** Evaluate a solver move. Wrong moves are not applied; the state becomes "failed". */
export function submitMove(s: PuzzleState, uci: string): { state: PuzzleState; verdict: MoveVerdict } {
  if (s.status !== "solving") return { state: s, verdict: "ignored" };
  const fen = currentFen(s);
  if (!legalMovesUci(fen).includes(uci)) return { state: s, verdict: "illegal" };
  const expected = s.puzzle.moves[s.index];
  const correct = uci === expected || isMatingMove(fen, uci);
  if (!correct) {
    return { state: { ...s, status: "failed", wrongMove: uci }, verdict: "wrong" };
  }
  const next = push(s, uci, "solver")!;
  // A mating alternative ends the puzzle immediately; otherwise continue the main line.
  if (uci !== expected || next.index >= s.puzzle.moves.length) {
    return { state: { ...next, status: "solved", hintLevel: 0, wrongMove: null }, verdict: "solved" };
  }
  return { state: { ...next, status: "opponent", hintLevel: 0, wrongMove: null }, verdict: "correct" };
}

/** Play the opponent's scripted reply. */
export function applyReply(s: PuzzleState): PuzzleState {
  if (s.status !== "opponent") return s;
  const reply = s.puzzle.moves[s.index];
  const next = reply ? push(s, reply, "opponent") : null;
  if (!next) return { ...s, status: "solved" };
  return { ...next, status: next.index >= s.puzzle.moves.length ? "solved" : "solving" };
}

/** Next hint level (1 = piece to move, 2 = full move). */
export function requestHint(s: PuzzleState): PuzzleState {
  if (s.status !== "solving" || s.hintLevel >= 2) return s;
  return { ...s, hintLevel: (s.hintLevel + 1) as 1 | 2 };
}

/** The expected move right now (for hints), if any. */
export function expectedMove(s: PuzzleState): { from: string; to: string; uci: string } | null {
  const u = s.puzzle.moves[s.index];
  const p = u ? parseUci(u) : null;
  return p && u ? { from: p.from, to: p.to, uci: u } : null;
}

/** Give up: the attempt counts as failed and the solution can be stepped through. */
export function giveUp(s: PuzzleState): PuzzleState {
  if (s.status === "solved" || s.status === "setup") return s;
  return { ...s, status: "failed", revealing: true };
}

export function startReveal(s: PuzzleState): PuzzleState {
  return s.status === "failed" ? { ...s, revealing: true } : s;
}

/** Apply the next move of the solution while revealing; returns the same state when done. */
export function revealNext(s: PuzzleState): PuzzleState {
  if (!s.revealing || s.index >= s.puzzle.moves.length) return s;
  const solverTurn = s.index % 2 === 1;
  return push(s, s.puzzle.moves[s.index], solverTurn ? "solver" : "opponent") ?? s;
}

export function revealDone(s: PuzzleState): boolean {
  return s.index >= s.puzzle.moves.length;
}

export function isFinished(s: PuzzleState): boolean {
  return s.status === "solved" || s.status === "failed";
}
