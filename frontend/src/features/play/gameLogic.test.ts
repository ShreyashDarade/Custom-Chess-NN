import { describe, expect, it } from "vitest";
import type { GameState, Side } from "@/api/types";
import { canAbort, defaultOrientation, fenAtPly, humanCanMove, insightColor, insightWhitePov, mergeGameState, rematchRequest } from "./gameLogic";
import { materialBalance } from "@/lib/material";
import { pairMoves } from "@/lib/chess";

const human: Side = { kind: "human", name: "Ana", player_id: "p1", profile_id: null, personality: null, model_id: null, elo: 1500 };
const ai: Side = { kind: "ai", name: "AI", player_id: null, profile_id: "expert", personality: "aggressive_attacker", model_id: "", elo: 1900 };
const START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

function game(over: Partial<GameState> = {}): GameState {
  return {
    id: "g1",
    mode: "human_vs_ai",
    status: "active",
    result: "*",
    termination: null,
    white: human,
    black: ai,
    start_fen: START,
    fen: START,
    turn: "white",
    in_check: false,
    legal_moves: ["e2e4"],
    moves: [],
    clock: { base_ms: 300000, increment_ms: 3000, white_ms: 300000, black_ms: 300000, running: "white", server_ts: 0 },
    ai_thinking: false,
    last_ai: null,
    opening: null,
    tournament_id: null,
    has_analysis: false,
    created_at: 1,
    updated_at: 1,
    ...over,
  };
}

const mv = (ply: number, color: "white" | "black") => ({
  ply,
  uci: "e2e4",
  san: "e4",
  fen_after: `fen${ply}`,
  color,
  clock_ms: null,
  think_ms: 0,
});

describe("game logic", () => {
  it("ignores stale snapshots", () => {
    const newer = game({ moves: [mv(1, "white")], updated_at: 5 });
    const older = game({ updated_at: 9 });
    expect(mergeGameState(newer, older)).toBe(newer);
    expect(mergeGameState(newer, game({ moves: [mv(1, "white")], updated_at: 4 }))).toBe(newer);
    const next = game({ moves: [mv(1, "white"), mv(2, "black")], updated_at: 6 });
    expect(mergeGameState(newer, next)).toBe(next);
    expect(mergeGameState(undefined, older)).toBe(older);
  });

  it("finds the fen at a history ply", () => {
    const g = game({ moves: [mv(1, "white"), mv(2, "black")], fen: "live" });
    expect(fenAtPly(g, 0)).toBe(START);
    expect(fenAtPly(g, 2)).toBe("fen2");
    expect(fenAtPly(g, 9)).toBe("live");
  });

  it("knows when the human may move", () => {
    expect(humanCanMove(game())).toBe(true);
    expect(humanCanMove(game({ turn: "black" }))).toBe(false);
    expect(humanCanMove(game({ ai_thinking: true }))).toBe(false);
    expect(humanCanMove(game({ status: "finished" }))).toBe(false);
  });

  it("orients the board towards the human", () => {
    expect(defaultOrientation(game())).toBe("white");
    expect(defaultOrientation(game({ white: ai, black: human }))).toBe("black");
    expect(defaultOrientation(game({ white: ai, black: ai }))).toBe("white");
  });

  it("converts AI eval to White's POV", () => {
    const ins = {
      candidates: [],
      eval: { win: 0.6, draw: 0.3, loss: 0.1, expected_score: 0.75 },
      think_time_ms: 0,
      decision_source: "policy",
      model_id: "m",
      inference_ms: 1,
    };
    expect(insightColor(game())).toBe("black");
    expect(insightWhitePov(ins, "black")).toEqual({ win: 0.1, draw: 0.3, loss: 0.6, expected: 0.25 });
    expect(insightWhitePov(ins, "white").expected).toBe(0.75);
    expect(insightColor(game({ white: ai, black: ai, moves: [mv(1, "white")] }))).toBe("white");
  });

  it("builds a colour-swapped rematch", () => {
    const r = rematchRequest(game({ status: "finished" }));
    expect(r).toMatchObject({
      mode: "human_vs_ai",
      player_id: "p1",
      human_color: "black",
      ai: { profile_id: "expert", personality: "aggressive_attacker", elo: 1900 },
      time_control: { base_ms: 300000, increment_ms: 3000 },
    });
    expect(r.start_fen).toBeUndefined();
    expect(r.ai?.model_id).toBeUndefined();
    const aa = rematchRequest(game({ mode: "ai_vs_ai", white: { ...ai, profile_id: "master" }, black: ai, clock: null }));
    expect(aa.white_ai?.profile_id).toBe("expert");
    expect(aa.black_ai?.profile_id).toBe("master");
    expect(aa.time_control).toBeNull();
  });

  it("allows abort only before ply 2", () => {
    expect(canAbort(game({ moves: [mv(1, "white")] }))).toBe(true);
    expect(canAbort(game({ moves: [mv(1, "white"), mv(2, "black")] }))).toBe(false);
  });
});

describe("material and move pairing", () => {
  it("computes captured pieces and balance", () => {
    const m = materialBalance("4k3/8/8/8/8/8/8/R3K3 w - - 0 1");
    expect(m.diff).toBe(5);
    expect(m.capturedByWhite.filter((t) => t === "p")).toHaveLength(8);
    expect(m.capturedByBlack).toEqual(["q", "r", "b", "b", "n", "n", "p", "p", "p", "p", "p", "p", "p", "p"]);
  });
  it("numbers moves from a black-to-move start", () => {
    const pairs = pairMoves(["e5", "Nf3", "Nc6"], "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
    expect(pairs[0]).toEqual({ number: 1, black: { san: "e5", ply: 1 } });
    expect(pairs[1]).toEqual({ number: 2, white: { san: "Nf3", ply: 2 }, black: { san: "Nc6", ply: 3 } });
  });
});
