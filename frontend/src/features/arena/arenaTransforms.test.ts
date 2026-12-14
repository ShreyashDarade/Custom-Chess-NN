import { describe, expect, it } from "vitest";
import type { CrosstableEntry, Standing } from "@/api/types";
import {
  applyLiveMove,
  autoLabel,
  axisPct,
  ciAxisBounds,
  crosstableMatrix,
  draftLabel,
  hasErrors,
  leaderOf,
  pairCellText,
  pruneLiveBoards,
  sortStandings,
  toConfig,
  totalGames,
  uniquifyLabels,
  validateForm,
  visibleBoards,
  type FormDraft,
  type LabelContext,
  type ParticipantDraft,
} from "./arenaTransforms";

const entry = (white: number, black: number, result: CrosstableEntry["result"], id = `${white}-${black}-${result}`): CrosstableEntry => ({
  white,
  black,
  result,
  game_id: id,
  plies: 60,
  opening: null,
});

describe("crosstableMatrix", () => {
  it("aggregates both colours from the row player's perspective", () => {
    const m = crosstableMatrix([entry(0, 1, "1-0"), entry(1, 0, "1/2-1/2"), entry(1, 0, "1-0")], 3);
    expect(m[0][1]).toMatchObject({ games: 3, wins: 1, draws: 1, losses: 1, points: 1.5, score: 0.5 });
    expect(m[1][0]).toMatchObject({ games: 3, wins: 1, draws: 1, losses: 1, points: 1.5, score: 0.5 });
    expect(m[0][0]).toBeNull();
    expect(m[0][2]).toBeNull();
  });

  it("scores asymmetric results correctly and ignores out-of-range indices", () => {
    const m = crosstableMatrix([entry(0, 1, "0-1"), entry(1, 0, "1-0"), entry(0, 9, "1-0")], 2);
    expect(m[1][0]?.score).toBe(1);
    expect(m[0][1]?.score).toBe(0);
    expect(m[0][1]?.games).toBe(2);
    expect(pairCellText(m[1][0]!)).toBe("2/2");
  });

  it("formats half points", () => {
    expect(pairCellText({ games: 2, wins: 1, draws: 1, losses: 0, points: 1.5, score: 0.75 })).toBe("1.5/2");
  });
});

const st = (p: Partial<Standing> & { label: string }): Standing => ({
  participant: 0,
  played: 2,
  wins: 0,
  draws: 0,
  losses: 0,
  points: 0,
  score: 0,
  elo: 0,
  elo_ci: 50,
  ...p,
});

describe("standings", () => {
  it("sorts by points, then Elo", () => {
    const s = sortStandings([st({ label: "a", points: 1, elo: 10 }), st({ label: "b", points: 2 }), st({ label: "c", points: 1, elo: 30 })]);
    expect(s.map((x) => x.label)).toEqual(["b", "c", "a"]);
  });

  it("leader ignores participants that haven't played", () => {
    expect(leaderOf({ standings: [st({ label: "x", played: 0, points: 0, elo: 99 }), st({ label: "y", points: 0.5 })] })?.label).toBe("y");
    expect(leaderOf({ standings: [] })).toBeNull();
  });

  it("CI axis covers every interval and zero, rounded to 50", () => {
    const [lo, hi] = ciAxisBounds([st({ label: "a", elo: 120, elo_ci: 40 }), st({ label: "b", elo: -80, elo_ci: 60 })]);
    expect(lo).toBeLessThanOrEqual(-140);
    expect(hi).toBeGreaterThanOrEqual(160);
    expect(Math.abs(lo % 50)).toBe(0);
    expect(hi % 50).toBe(0);
    expect(ciAxisBounds([])).toEqual([-100, 100]);
  });

  it("axisPct clamps to 0..100", () => {
    expect(axisPct(0, [-100, 100])).toBe(50);
    expect(axisPct(500, [-100, 100])).toBe(100);
    expect(axisPct(-500, [-100, 100])).toBe(0);
  });
});

describe("live boards", () => {
  it("applies moves and ignores stale plies", () => {
    let s = applyLiveMove({}, { game_id: "g1", fen: "f1", uci: "e2e4", san: "e4", ply: 1 }, 100);
    s = applyLiveMove(s, { game_id: "g1", fen: "f2", uci: "e7e5", san: "e5", ply: 2 }, 200);
    const same = applyLiveMove(s, { game_id: "g1", fen: "old", uci: "e2e4", san: "e4", ply: 1 }, 300);
    expect(same).toBe(s);
    expect(s.g1).toMatchObject({ fen: "f2", ply: 2, seenAt: 200 });
  });

  it("prunes finished and stale games, returning the same object when unchanged", () => {
    let s = applyLiveMove({}, { game_id: "a", fen: "x", uci: "e2e4", san: "e4", ply: 1 }, 1000);
    s = applyLiveMove(s, { game_id: "b", fen: "x", uci: "e2e4", san: "e4", ply: 1 }, 1000);
    s = applyLiveMove(s, { game_id: "c", fen: "x", uci: "e2e4", san: "e4", ply: 1 }, 50000);
    const pruned = pruneLiveBoards(s, new Set(["a"]), 50000, 30000);
    expect(Object.keys(pruned)).toEqual(["c"]);
    expect(pruneLiveBoards(pruned, new Set(), 50001)).toBe(pruned);
  });

  it("shows the most recent boards up to the limit in stable order", () => {
    let s = {};
    for (let i = 0; i < 10; i++) s = applyLiveMove(s, { game_id: `g${i}`, fen: "x", uci: "e2e4", san: "e4", ply: 1 }, i);
    const v = visibleBoards(s, 3);
    expect(v.map((b) => b.gameId)).toEqual(["g7", "g8", "g9"]);
  });
});

const ctx: LabelContext = {
  tiers: [
    { id: "casual", label: "Casual" },
    { id: "master", label: "Master" },
  ],
  personalities: [{ id: "aggressive_attacker", label: "Aggressive attacker" }],
  models: [{ model_id: "m1", display_name: "Champion g3" }],
};

const draft = (p: Partial<ParticipantDraft>): ParticipantDraft => ({
  key: 0,
  label: "",
  labelEdited: false,
  profile_id: "casual",
  personality: "",
  model_id: "",
  elo: "",
  ...p,
});

describe("participants", () => {
  it("auto-labels from tier, personality, elo and model", () => {
    expect(autoLabel(draft({}), ctx)).toBe("Casual");
    expect(autoLabel(draft({ personality: "aggressive_attacker", elo: "1500", model_id: "m1" }), ctx)).toBe(
      "Casual · Aggressive attacker · 1500 · Champion g3",
    );
    expect(draftLabel(draft({ label: "Mine", labelEdited: true }), ctx)).toBe("Mine");
  });

  it("uniquifies duplicate labels", () => {
    expect(uniquifyLabels(["A", "B", "A", "A "])).toEqual(["A", "B", "A #2", "A #3"]);
  });

  const form = (p: Partial<FormDraft>): FormDraft => ({
    name: "Cup",
    participants: [draft({ key: 1, profile_id: "casual" }), draft({ key: 2, profile_id: "master" })],
    games_per_pair: 2,
    max_concurrency: 8,
    opening_variety: true,
    max_plies: 300,
    ...p,
  });

  it("validates participant count, even games per pair and duplicates", () => {
    expect(hasErrors(validateForm(form({}), ctx))).toBe(false);
    expect(validateForm(form({ participants: [draft({ key: 1 })] }), ctx).participants).toMatch(/at least 2/i);
    const many = Array.from({ length: 17 }, (_, i) => draft({ key: i, label: `p${i}`, labelEdited: true }));
    expect(validateForm(form({ participants: many }), ctx).participants).toMatch(/at most 16/i);
    expect(validateForm(form({ games_per_pair: 3 }), ctx).games_per_pair).toMatch(/even/i);
    expect(validateForm(form({ name: " " }), ctx).name).toBeTruthy();
    const dup = validateForm(form({ participants: [draft({ key: 1 }), draft({ key: 2 })] }), ctx);
    expect(dup.rows[1]).toMatch(/unique/i);
    expect(validateForm(form({ participants: [draft({ key: 1, elo: "99" }), draft({ key: 2, profile_id: "master" })] }), ctx).rows[1]).toMatch(
      /400/,
    );
  });

  it("builds a TournamentConfig omitting empty optional fields", () => {
    const cfg = toConfig(form({ participants: [draft({ key: 1, elo: "1612.4" }), draft({ key: 2, profile_id: "master", personality: "aggressive_attacker" })] }), ctx);
    expect(cfg.participants[0]).toEqual({ label: "Casual · 1612", profile_id: "casual", elo: 1612 });
    expect(cfg.participants[1]).toEqual({ label: "Master · Aggressive attacker", profile_id: "master", personality: "aggressive_attacker" });
    expect(cfg.games_per_pair).toBe(2);
  });

  it("counts round-robin games", () => {
    expect(totalGames(4, 2)).toBe(12);
    expect(totalGames(1, 2)).toBe(0);
  });
});
