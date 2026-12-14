import { describe, expect, it } from "vitest";
import type { OpeningExplorer } from "@/api/types";
import { breadcrumbs, explorerRows, parseLine, positionWdl, replayLine, serializeLine } from "./explorerTransforms";

describe("line param", () => {
  it("round-trips and drops junk", () => {
    expect(parseLine("e2e4,e7e5,zz,g1f3")).toEqual(["e2e4", "e7e5", "g1f3"]);
    expect(parseLine(null)).toEqual([]);
    expect(parseLine("")).toEqual([]);
    expect(serializeLine(["e2e4", "e7e5"])).toBe("e2e4,e7e5");
    expect(parseLine("e7e8q")).toEqual(["e7e8q"]);
  });
});

describe("replayLine", () => {
  it("replays legal moves and stops at the first illegal one", () => {
    const r = replayLine(["e2e4", "e7e5", "e1e3", "g1f3"]);
    expect(r.line).toEqual(["e2e4", "e7e5"]);
    expect(r.sans).toEqual(["e4", "e5"]);
    expect(r.fens).toHaveLength(3);
  });
});

describe("breadcrumbs", () => {
  it("numbers white and black moves", () => {
    expect(breadcrumbs(["e4", "e5", "Nf3"]).map((c) => c.label)).toEqual(["1. e4", "1… e5", "2. Nf3"]);
    expect(breadcrumbs(["e4"])[0].depth).toBe(1);
  });
});

describe("explorerRows", () => {
  const ex: OpeningExplorer = {
    fen: "x",
    opening: null,
    total_games: 100,
    moves: [
      { uci: "d2d4", san: "d4", games: 30, white_win_rate: 0.4, draw_rate: 0.3, black_win_rate: 0.3, avg_elo: 1800 },
      { uci: "e2e4", san: "e4", games: 70, white_win_rate: 0.5, draw_rate: 0.2, black_win_rate: 0.3, avg_elo: 1700 },
    ],
  };
  it("sorts by games and computes share", () => {
    const rows = explorerRows(ex);
    expect(rows.map((r) => r.san)).toEqual(["e4", "d4"]);
    expect(rows[0].share).toBeCloseTo(0.7);
  });
  it("aggregates a weighted W/D/L", () => {
    const w = positionWdl(explorerRows(ex))!;
    expect(w.white).toBeCloseTo(0.47);
    expect(w.draw).toBeCloseTo(0.23);
    expect(positionWdl([])).toBeNull();
  });
  it("handles a missing explorer", () => {
    expect(explorerRows(undefined)).toEqual([]);
  });
});
