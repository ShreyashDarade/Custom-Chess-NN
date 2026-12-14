import { describe, expect, it } from "vitest";
import type { AnalysedMove, GameAnalysis, PositionAnalysis } from "@/api/types";
import { START_FEN } from "@/lib/chess";
import {
  annotationsFor,
  arrowsForPly,
  badgesForPly,
  classificationCounts,
  cpToWhiteScore,
  evalGraphRows,
  moveNumberLabel,
  neuralWhitePov,
  positionArrows,
  positionWhiteScore,
  sameFenPosition,
} from "./analysisTransforms";

function mv(p: Partial<AnalysedMove> & Pick<AnalysedMove, "ply" | "uci" | "san">): AnalysedMove {
  return {
    color: p.ply % 2 === 1 ? "white" : "black",
    cp_before: 20,
    cp_after: 20,
    cp_loss: 0,
    classification: "good",
    best_move_uci: p.uci,
    best_move_san: p.san,
    human_probability: 0.3,
    human_rank: 1,
    ...p,
  };
}

const analysis: GameAnalysis = {
  game_id: "g1",
  depth: 12,
  created_at: 0,
  moves: [
    mv({ ply: 1, uci: "e2e4", san: "e4", cp_before: 15, cp_after: 30, classification: "book" }),
    mv({ ply: 2, uci: "f7f6", san: "f6", cp_before: 30, cp_after: 120, cp_loss: 90, classification: "inaccuracy", best_move_uci: "e7e5", best_move_san: "e5" }),
    mv({ ply: 3, uci: "d2d4", san: "d4", cp_before: 120, cp_after: 110, classification: "best" }),
    mv({ ply: 4, uci: "g7g5", san: "g5", cp_before: 110, cp_after: 10000, cp_loss: 9000, classification: "blunder", best_move_uci: "e7e6", best_move_san: "e6" }),
  ],
  summary: {
    white: { acpl: 5, accuracy: 98, blunders: 0, mistakes: 0, inaccuracies: 0, human_likeness: 0.5 },
    black: { acpl: 400, accuracy: 20, blunders: 1, mistakes: 0, inaccuracies: 1, human_likeness: 0.2 },
  },
};

describe("cpToWhiteScore", () => {
  it("is 0.5 at equality and monotonic", () => {
    expect(cpToWhiteScore(0)).toBeCloseTo(0.5);
    expect(cpToWhiteScore(100)!).toBeGreaterThan(0.5);
    expect(cpToWhiteScore(-100)!).toBeLessThan(0.5);
    expect(cpToWhiteScore(300)!).toBeGreaterThan(cpToWhiteScore(100)!);
  });
  it("maps mates to the extremes and keeps null", () => {
    expect(cpToWhiteScore(10000)).toBe(1);
    expect(cpToWhiteScore(-10000)).toBe(0);
    expect(cpToWhiteScore(null)).toBeNull();
  });
});

describe("moveNumberLabel", () => {
  it("numbers from the standard start", () => {
    expect(moveNumberLabel(1)).toBe("1.");
    expect(moveNumberLabel(2)).toBe("1…");
    expect(moveNumberLabel(3)).toBe("2.");
  });
  it("handles a black-to-move start FEN", () => {
    const fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
    expect(moveNumberLabel(1, fen)).toBe("1…");
    expect(moveNumberLabel(2, fen)).toBe("2.");
  });
});

describe("evalGraphRows", () => {
  const rows = evalGraphRows(analysis, START_FEN);
  it("adds a start row and one row per move", () => {
    expect(rows).toHaveLength(5);
    expect(rows[0].ply).toBe(0);
    expect(rows[0].cp).toBe(15);
    expect(rows[2].label).toBe("1… f6");
  });
  it("clamps cp and maps mates to 100%", () => {
    expect(rows[4].cp).toBe(1000);
    expect(rows[4].rawCp).toBe(10000);
    expect(rows[4].win).toBe(100);
  });
  it("puts marker values only on blunders and mistakes", () => {
    expect(rows[4].blunder).toBe(100);
    expect(rows[2].blunder).toBeNull();
    expect(rows[2].mistake).toBeNull();
  });
});

describe("annotations and counts", () => {
  it("builds glyphs per ply", () => {
    const a = annotationsFor(analysis);
    expect(a[2].glyph).toBe("?!");
    expect(a[4].glyph).toBe("??");
    expect(a[3].glyph).toBe("!");
    expect(a[1].glyph).toBeUndefined();
    expect(a[2].title).toContain("best e5");
  });
  it("counts classifications per side", () => {
    expect(classificationCounts(analysis).blunder).toBe(1);
    expect(classificationCounts(analysis, "white").blunder).toBe(0);
    expect(classificationCounts(analysis, "black").inaccuracy).toBe(1);
  });
});

describe("arrows and badges", () => {
  it("shows best (primary) and played (danger) arrows for errors", () => {
    const arrows = arrowsForPly(analysis, 4);
    expect(arrows).toEqual([
      { from: "e7", to: "e6", tone: "primary" },
      { from: "g7", to: "g5", tone: "danger" },
    ]);
  });
  it("shows nothing extra when the best move was played", () => {
    expect(arrowsForPly(analysis, 3)).toEqual([]);
    expect(arrowsForPly(analysis, 0)).toEqual([]);
  });
  it("puts a badge on the destination square", () => {
    expect(badgesForPly(analysis, 4)).toEqual([{ square: "g5", label: "??", tone: "blunder" }]);
    expect(badgesForPly(analysis, 1)).toEqual([{ square: "e4", label: "B", tone: "book" }]);
  });
});

describe("position analysis helpers", () => {
  const fenBlack = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
  const pa: PositionAnalysis = {
    fen: fenBlack,
    stockfish: {
      depth: 14,
      best_move: "e7e5",
      best_move_san: "e5",
      lines: [{ multipv: 1, cp: 30, mate: null, pv_uci: ["e7e5"], pv_san: ["e5"] }],
    },
    neural: {
      top_moves: [
        { uci: "e7e5", san: "e5", probability: 0.4 },
        { uci: "c7c5", san: "c5", probability: 0.2 },
      ],
      eval: { win: 0.3, draw: 0.3, loss: 0.4, expected_score: 0.45 },
      predicted_elo: 1500,
      model_id: "m",
    },
  };
  it("prefers stockfish for the white score", () => {
    expect(positionWhiteScore(pa, fenBlack)).toBeCloseTo(cpToWhiteScore(30)!);
  });
  it("falls back to neural, converted to White POV", () => {
    expect(positionWhiteScore({ ...pa, stockfish: null }, fenBlack)).toBeCloseTo(0.55);
    expect(neuralWhitePov(pa, fenBlack)).toEqual({ white: 0.4, draw: 0.3, black: 0.3 });
  });
  it("deduplicates arrows and weights neural ones", () => {
    const arrows = positionArrows(pa);
    expect(arrows).toHaveLength(2);
    expect(arrows[0].tone).toBe("primary");
    expect(arrows[1]).toMatchObject({ from: "c7", to: "c5", tone: "alt", weight: 0.5 });
  });
  it("compares positions ignoring move counters", () => {
    expect(sameFenPosition(`${fenBlack}`, fenBlack.replace(" 0 1", " 3 9"))).toBe(true);
    expect(sameFenPosition(fenBlack, START_FEN)).toBe(false);
  });
});
