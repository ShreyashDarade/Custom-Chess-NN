import { describe, expect, it } from "vitest";
import type { MoveSuggestion } from "@/api/types";
import { DEFAULT_COACH, isCoachSettings, suggestionArrows, suggestionKey, suggestionRequest } from "./coach";

const FEN = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";

function suggestion(over: Partial<MoveSuggestion> = {}): MoveSuggestion {
  return {
    fen: FEN,
    uci: "e7e5",
    san: "e5",
    profile_id: "advanced",
    insight: {
      candidates: [
        { uci: "e7e5", san: "e5", probability: 0.5, prior: 0.4, q_value: 0, visits: 10 },
        { uci: "c7c5", san: "c5", probability: 0.3, prior: 0.3, q_value: 0, visits: 6 },
        { uci: "e7e6", san: "e6", probability: 0.15, prior: 0.1, q_value: 0, visits: 3 },
        { uci: "a7a6", san: "a6", probability: 0.01, prior: 0.01, q_value: 0, visits: 0 },
      ],
      eval: { win: 0.4, draw: 0.2, loss: 0.4, expected_score: 0.5 },
      think_time_ms: 1200,
      decision_source: "policy+search",
      model_id: "m",
      inference_ms: 30,
    },
    ...over,
  };
}

describe("coach", () => {
  it("builds a request from the coach settings and game history", () => {
    const req = suggestionRequest(FEN, { ...DEFAULT_COACH, personality: "tactical_specialist", elo: 1900 }, null, ["e2e4"]);
    expect(req).toMatchObject({ fen: FEN, profile_id: "advanced", personality: "tactical_specialist", elo: 1900, uci_history: ["e2e4"] });
    expect(req.start_fen).toBeUndefined();
    expect(req.model_id).toBeUndefined();
  });

  it("keys suggestions by position and every setting that changes the answer", () => {
    const a = suggestionKey(suggestionRequest(FEN, DEFAULT_COACH, null, []));
    expect(suggestionKey(suggestionRequest(FEN, DEFAULT_COACH, null, ["e2e4"]))).toBe(a);
    expect(suggestionKey(suggestionRequest(FEN, { ...DEFAULT_COACH, profile_id: "master" }, null, []))).not.toBe(a);
    expect(suggestionKey(suggestionRequest(FEN, { ...DEFAULT_COACH, personality: "aggressive_attacker" }, null, []))).not.toBe(a);
  });

  it("draws the suggested move first, then up to two meaningful alternatives", () => {
    const arrows = suggestionArrows(suggestion());
    expect(arrows.map((a) => `${a.from}${a.to}`)).toEqual(["e7e5", "c7c5", "e7e6"]);
    expect(arrows[0].tone).toBe("primary");
    expect(arrows.slice(1).every((a) => a.tone === "alt")).toBe(true);
    expect(arrows[1].weight).toBeCloseTo(0.6);
    expect(suggestionArrows(undefined)).toEqual([]);
  });

  it("validates stored settings", () => {
    expect(isCoachSettings(DEFAULT_COACH)).toBe(true);
    expect(isCoachSettings({ enabled: "yes" })).toBe(false);
    expect(isCoachSettings(null)).toBe(false);
  });
});
