import { describe, expect, it } from "vitest";
import type { GameSummary, RatingPoint, Side } from "@/api/types";
import {
  historyRows,
  opponentOf,
  pageInfo,
  personalityBars,
  playerColor,
  profileBars,
  ratingDelta,
  ratingRows,
  scoreFraction,
} from "./dashboardTransforms";

describe("ratingRows", () => {
  it("sorts by time and splits game / puzzle series", () => {
    const pts: RatingPoint[] = [
      { ts: 300, rating: 1210.4, game_id: "g2", kind: "game" },
      { ts: 100, rating: 1500, game_id: null, kind: "initial" },
      { ts: 200, rating: 1480, game_id: null, kind: "puzzle" },
    ];
    const rows = ratingRows(pts);
    expect(rows.map((r) => r.ts)).toEqual([100, 200, 300]);
    expect(rows[0]).toMatchObject({ game: 1500, puzzle: null, kind: "initial" });
    expect(rows[1]).toMatchObject({ game: null, puzzle: 1480 });
    expect(rows[2]).toMatchObject({ game: 1210, game_id: "g2" });
  });

  it("computes the net game-rating change", () => {
    const rows = ratingRows([
      { ts: 1, rating: 1500, game_id: null, kind: "initial" },
      { ts: 2, rating: 1400, game_id: null, kind: "puzzle" },
      { ts: 3, rating: 1532, game_id: "g", kind: "game" },
    ]);
    expect(ratingDelta(rows)).toBe(32);
    expect(ratingDelta(rows, "puzzle")).toBeNull();
    expect(ratingDelta([])).toBeNull();
  });
});

describe("performance bars", () => {
  it("normalises scores and sorts by games played", () => {
    const bars = profileBars({
      by_profile: [
        { profile_id: "casual", games: 2, score: 0.75 },
        { profile_id: "master", games: 5, score: 0.2 },
        { profile_id: "expert", games: 0, score: 0 },
      ],
    });
    expect(bars.map((b) => b.id)).toEqual(["master", "casual"]);
    expect(bars[1]).toMatchObject({ label: "Casual", score: 0.75 });
  });

  it("labels the empty personality as balanced and tolerates point totals", () => {
    const bars = personalityBars({ by_personality: [{ personality: "", games: 4, score: 3 }] });
    expect(bars[0]).toMatchObject({ id: "default", label: "Balanced", score: 0.75 });
  });

  it("scoreFraction handles edge cases", () => {
    expect(scoreFraction(0.5, 0)).toBeNull();
    expect(scoreFraction(0.4, 10)).toBe(0.4);
    expect(scoreFraction(7, 10)).toBe(0.7);
  });
});

const side = (p: Partial<Side>): Side => ({
  kind: "ai",
  name: "AI",
  player_id: null,
  profile_id: "casual",
  personality: null,
  model_id: null,
  elo: 1200,
  ...p,
});

const game = (p: Partial<GameSummary>): GameSummary => ({
  id: "g",
  mode: "human_vs_ai",
  status: "finished",
  result: "1-0",
  termination: "checkmate",
  white: side({ kind: "human", name: "Me", player_id: "me", profile_id: null }),
  black: side({}),
  opening: null,
  created_at: 1,
  updated_at: 2,
  ply_count: 40,
  has_analysis: false,
  ...p,
});

describe("game history", () => {
  it("finds the player's colour, opponent and outcome", () => {
    const g = game({ result: "0-1", white: side({}), black: side({ kind: "human", player_id: "me", name: "Me" }) });
    expect(playerColor(g, "me")).toBe("black");
    expect(opponentOf(g, "me").kind).toBe("ai");
    const rows = historyRows([g, game({ id: "a", status: "active", result: "*" })], "me");
    expect(rows[0]).toMatchObject({ color: "black", outcome: "win" });
    expect(rows[1].outcome).toBeNull();
    expect(historyRows([game({ result: "1/2-1/2" })], "me")[0].outcome).toBe("draw");
    expect(historyRows([game({ result: "0-1" })], "me")[0].outcome).toBe("loss");
  });

  it("computes pagination info", () => {
    expect(pageInfo(0, 20, 45, 20)).toEqual({ page: 0, pages: 3, from: 1, to: 20 });
    expect(pageInfo(40, 20, 45, 5)).toEqual({ page: 2, pages: 3, from: 41, to: 45 });
    expect(pageInfo(0, 20, 0, 0)).toEqual({ page: 0, pages: 1, from: 0, to: 0 });
  });
});
