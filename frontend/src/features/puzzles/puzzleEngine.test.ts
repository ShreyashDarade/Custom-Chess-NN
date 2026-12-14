import { describe, expect, it } from "vitest";
import type { Puzzle } from "@/api/types";
import {
  applyReply,
  applySetup,
  createPuzzleState,
  currentFen,
  expectedMove,
  giveUp,
  isMatingMove,
  lastMove,
  requestHint,
  revealDone,
  revealNext,
  solverColor,
  solverMoveCount,
  submitMove,
} from "./puzzleEngine";

// White to move first (setup), Black solves: 1.Qh5?? (setup) then ...g6?? no — use a forced line:
// Position: scholar-ish. Setup: white plays Bc4->f7+?? Keep it simple with a two-solver-move puzzle.
const puzzle: Puzzle = {
  id: "p1",
  // After 1.e4 e5 2.Qh5 Nc6 3.Bc4, Black to move. Setup move: ...Nf6?? (g8f6), solver (White): Qxf7#.
  fen: "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3",
  moves: ["g8f6", "h5f7"],
  rating: 900,
  themes: ["mateIn1"],
};

// Longer line: White to move in FEN, Black solves with two moves.
const longer: Puzzle = {
  id: "p2",
  fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  moves: ["e2e4", "e7e5", "g1f3", "b8c6"],
  rating: 1200,
  themes: ["opening"],
};

describe("puzzle engine", () => {
  it("derives the solver colour from the side to move after setup", () => {
    expect(solverColor(puzzle)).toBe("white");
    expect(solverColor(longer)).toBe("black");
    expect(solverMoveCount(longer)).toBe(2);
  });

  it("plays the setup move then accepts the solution", () => {
    let s = applySetup(createPuzzleState(puzzle));
    expect(s.status).toBe("solving");
    expect(lastMove(s)).toEqual({ from: "g8", to: "f6" });
    const r = submitMove(s, "h5f7");
    expect(r.verdict).toBe("solved");
    s = r.state;
    expect(s.status).toBe("solved");
    expect(s.played.map((m) => m.san)).toEqual(["Nf6", "Qxf7#"]);
  });

  it("walks a multi-move line with opponent replies", () => {
    let s = applySetup(createPuzzleState(longer));
    let r = submitMove(s, "e7e5");
    expect(r.verdict).toBe("correct");
    expect(r.state.status).toBe("opponent");
    s = applyReply(r.state);
    expect(s.status).toBe("solving");
    r = submitMove(s, "b8c6");
    expect(r.verdict).toBe("solved");
  });

  it("rejects wrong moves without applying them and fails the puzzle", () => {
    const s = applySetup(createPuzzleState(longer));
    const fen = currentFen(s);
    const r = submitMove(s, "d7d5");
    expect(r.verdict).toBe("wrong");
    expect(r.state.status).toBe("failed");
    expect(r.state.wrongMove).toBe("d7d5");
    expect(currentFen(r.state)).toBe(fen);
  });

  it("reports illegal moves and ignores moves outside the solver's turn", () => {
    const s = applySetup(createPuzzleState(longer));
    expect(submitMove(s, "e7e4").verdict).toBe("illegal");
    expect(submitMove(createPuzzleState(longer), "e7e5").verdict).toBe("ignored");
  });

  it("accepts an alternative mating move", () => {
    // Both Rd8# (main line) and Re8# mate; the alternative must be accepted.
    const alt: Puzzle = {
      id: "p3",
      // Black king h8 boxed in; setup: ...a6. White mates with Rd8# or Re8# (two rooks on d1/e1).
      fen: "7k/p5pp/8/8/8/8/8/3RR1K1 b - - 0 1",
      moves: ["a7a6", "d1d8"],
      rating: 800,
      themes: ["mateIn1", "backRankMate"],
    };
    const s = applySetup(createPuzzleState(alt));
    expect(isMatingMove(currentFen(s), "e1e8")).toBe(true);
    const r = submitMove(s, "e1e8");
    expect(r.verdict).toBe("solved");
  });

  it("handles promotions exactly", () => {
    const promo: Puzzle = {
      id: "p4",
      fen: "8/P6k/8/8/8/8/8/K7 b - - 0 1",
      moves: ["h7g7", "a7a8q"],
      rating: 1000,
      themes: ["promotion"],
    };
    const s = applySetup(createPuzzleState(promo));
    expect(submitMove(s, "a7a8n").verdict).toBe("wrong");
    expect(submitMove(s, "a7a8q").verdict).toBe("solved");
  });

  it("escalates hints up to the full move", () => {
    let s = applySetup(createPuzzleState(longer));
    expect(expectedMove(s)).toEqual({ from: "e7", to: "e5", uci: "e7e5" });
    s = requestHint(s);
    expect(s.hintLevel).toBe(1);
    s = requestHint(requestHint(s));
    expect(s.hintLevel).toBe(2);
  });

  it("reveals the remaining solution after giving up", () => {
    let s = giveUp(applySetup(createPuzzleState(longer)));
    expect(s.status).toBe("failed");
    expect(s.revealing).toBe(true);
    while (!revealDone(s)) s = revealNext(s);
    expect(s.played.map((m) => m.uci)).toEqual(longer.moves);
    expect(revealNext(s)).toBe(s);
  });
});
