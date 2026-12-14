import { describe, expect, it } from "vitest";
import type { MetricPoint, RunEvent } from "@/api/types";
import {
  allowedActions,
  applyRunEvent,
  ciExtent,
  generationRows,
  groupMetricKeys,
  isRunActive,
  liveElapsedSec,
  metricRows,
  normaliseConfig,
  pairingsToMatrix,
  rankedAlive,
  standingsView,
  upsertGeneration,
  upsertMember,
  validateConfig,
  weightShares,
  EMPTY_WEIGHTS,
} from "./transforms";
import { detail, generation, member, status } from "./testFixtures";
import type { EvolutionConfig } from "@/api/types";

describe("generationRows", () => {
  it("sorts, dedupes and maps proto zeros to gaps for unknown metrics", () => {
    const rows = generationRows([
      generation({ generation: 1, best_elo: 1200, mean_human_top1: 0.41, mean_train_loss: 2.1 }),
      generation({ generation: 0, best_elo: 1000 }),
      generation({ generation: 1, best_elo: 1250, mean_human_top1: 0.42 }),
    ]);
    expect(rows.map((r) => r.generation)).toEqual([0, 1]);
    expect(rows[1].best_elo).toBe(1250);
    expect(rows[0].mean_human_top1).toBeNull();
    expect(rows[1].mean_train_loss).toBeNull();
    expect(rows[1].mean_human_top1).toBe(0.42);
  });
});

describe("event merging", () => {
  it("upserts generations by number and members by id", () => {
    const g = upsertGeneration([generation({ generation: 0 }), generation({ generation: 2 })], generation({ generation: 1 }));
    expect(g.map((x) => x.generation)).toEqual([0, 1, 2]);
    const g2 = upsertGeneration(g, generation({ generation: 1, best_elo: 5 }));
    expect(g2).toHaveLength(3);
    expect(g2[1].best_elo).toBe(5);
    const m = upsertMember([member({ member_id: "a" })], member({ member_id: "a", elo: 1500 }));
    expect(m).toHaveLength(1);
    expect(m[0].elo).toBe(1500);
    expect(upsertMember(m, member({ member_id: "b" }))).toHaveLength(2);
  });

  const ev = (over: Partial<RunEvent>): RunEvent => ({
    run_id: "run1",
    kind: "status",
    ts_ms: 1,
    message: "",
    status: null,
    generation: null,
    member: null,
    ...over,
  });

  it("applies status, generation and member payloads", () => {
    let d = detail({ members: [member({ member_id: "a", is_champion: true })] });
    d = applyRunEvent(d, ev({ status: status({ phase: "tournament" }) }));
    expect(d.status?.phase).toBe("tournament");
    d = applyRunEvent(d, ev({ kind: "generation_complete", generation: generation({ generation: 3 }) }));
    expect(d.generations.map((g) => g.generation)).toEqual([3]);
    d = applyRunEvent(
      d,
      ev({ kind: "champion_changed", member: member({ member_id: "b", is_champion: true }), status: status({ champion_id: "b" }) }),
    );
    expect(d.members.find((m) => m.member_id === "a")!.is_champion).toBe(false);
    expect(d.members.find((m) => m.member_id === "b")!.is_champion).toBe(true);
    expect(d.champion_history).toEqual(["b"]);
    // repeated champion event doesn't duplicate history
    d = applyRunEvent(d, ev({ kind: "champion_changed", status: status({ champion_id: "b" }) }));
    expect(d.champion_history).toEqual(["b"]);
  });

  it("ignores empty log events", () => {
    const d = detail();
    expect(applyRunEvent(d, ev({ kind: "log", message: "hi" }))).toBe(d);
  });
});

describe("pairingsToMatrix", () => {
  it("builds a symmetric score matrix summing duplicate pairs", () => {
    const { ids, cells } = pairingsToMatrix(
      [
        { a: "x", b: "y", a_wins: 3, draws: 2, b_wins: 1 },
        { a: "y", b: "x", a_wins: 0, draws: 0, b_wins: 2 },
        { a: "x", b: "z", a_wins: 0, draws: 0, b_wins: 0 },
      ],
      ["z", "y"],
    );
    expect(ids).toEqual(["z", "y", "x"]);
    const xi = ids.indexOf("x");
    const yi = ids.indexOf("y");
    // x vs y: wins 5, draws 2, losses 1 → (5 + 1) / 8
    expect(cells[xi][yi]!.score).toBeCloseTo(0.75);
    expect(cells[yi][xi]!.score).toBeCloseTo(0.25);
    expect(cells[xi][xi]).toBeNull();
    // zero-game pairing renders as empty
    expect(cells[xi][ids.indexOf("z")]).toBeNull();
    expect(cells[xi][yi]!.detail).toContain("5W 2D 1L");
  });
});

describe("job metrics", () => {
  const history: MetricPoint[] = [
    { step: 2, values: { train_loss: 1.5, val_loss: 1.7, top1: 0.4, lr: 0.001, positions: 52000 } },
    { step: 1, values: { train_loss: 2.5, val_loss: 2.6, top1: 0.3, lr: 0.001, positions: 26000 } },
  ];
  it("produces step-sorted rows", () => {
    const rows = metricRows(history);
    expect(rows.map((r) => r.step)).toEqual([1, 2]);
    expect(rows[0].train_loss).toBe(2.5);
  });
  it("groups keys by scale for small multiples", () => {
    const g = groupMetricKeys(history);
    expect(g[0]).toMatchObject({ id: "loss", keys: ["train_loss", "val_loss"] });
    expect(g[1]).toMatchObject({ id: "ratio", keys: ["top1"] });
    expect(g.find((x) => x.id === "lr")!.keys).toEqual(["lr"]);
    expect(g.find((x) => x.id === "mag4")!.keys).toEqual(["positions"]);
  });
  it("handles empty history", () => {
    expect(groupMetricKeys([])).toEqual([]);
  });
});

describe("run state rules", () => {
  it("maps states to allowed actions", () => {
    expect(allowedActions("running")).toEqual(["pause", "save", "stop"]);
    expect(allowedActions("paused")).toEqual(["resume", "save", "stop"]);
    expect(allowedActions("interrupted")).toEqual(["resume"]);
    expect(allowedActions("stopped")).toEqual(["resume"]);
    expect(allowedActions("completed")).toEqual([]);
    expect(allowedActions("stopping")).toEqual([]);
    expect(allowedActions(undefined)).toEqual([]);
  });
  it("detects active runs and ticks elapsed time only while active", () => {
    expect(isRunActive("running")).toBe(true);
    expect(isRunActive("paused")).toBe(false);
    expect(liveElapsedSec(100, 1000, true, 6000)).toBe(105);
    expect(liveElapsedSec(100, 1000, false, 6000)).toBe(100);
    expect(liveElapsedSec(100, 9000, true, 6000)).toBe(100);
  });
});

describe("config", () => {
  const base: EvolutionConfig = {
    run_name: "",
    population_size: 8,
    generations: 10,
    tournament_games: 224,
    selfplay_games_per_member: 64,
    benchmark_games: 40,
    elite_count: 2,
    tournament_size: 3,
    mutation_strength: 0.5,
    weight_noise_std: 0.01,
    learning_rate: 0.001,
    human_loss_weight: 0.5,
    kl_anchor_weight: 0.1,
    enable_crossover: true,
    architecture: "transformer",
    seed_model_id: "",
    patience: 5,
    max_plies: 300,
    parallel_games: 64,
    search_simulations: 0,
    use_stockfish_metrics: false,
    device: "auto",
    seed: 0,
    fitness_weights: null,
    min_promotion_margin: 0.02,
    gating_games: 40,
  };
  it("fills null fitness weights", () => {
    expect(normaliseConfig(base).fitness_weights).toEqual(EMPTY_WEIGHTS);
  });
  it("validates structural constraints", () => {
    const c = normaliseConfig({ ...base, elite_count: 8, tournament_size: 9 });
    const e = validateConfig(c);
    expect(e.elite_count).toBeDefined();
    expect(e.tournament_size).toBeDefined();
    expect(e.fitness_weights).toMatch(/non-zero/);
    const ok = validateConfig({ ...base, fitness_weights: { ...EMPTY_WEIGHTS, tournament_elo: 1 } });
    expect(ok).toEqual({});
  });
  it("normalises weight shares", () => {
    const s = weightShares({ ...EMPTY_WEIGHTS, tournament_elo: 3, human_top1: 1 });
    expect(s.tournament_elo).toBeCloseTo(0.75);
    expect(s.human_top1).toBeCloseTo(0.25);
    expect(weightShares(EMPTY_WEIGHTS).acpl).toBe(0);
  });
});

describe("members", () => {
  it("ranks alive members by Elo and computes a CI extent", () => {
    const ms = [
      member({ member_id: "a", elo: 1000, elo_ci_low: 900, elo_ci_high: 1100 }),
      member({ member_id: "b", elo: 1200, elo_ci_low: 1150, elo_ci_high: 1300 }),
      member({ member_id: "dead", elo: 2000, alive: false }),
    ];
    expect(rankedAlive(ms).map((m) => m.member_id)).toEqual(["b", "a"]);
    expect(ciExtent(rankedAlive(ms))).toEqual([900, 1300]);
    expect(ciExtent([])).toEqual([0, 1]);
  });

  it("falls back to the last evaluated generation when the new population has not played", () => {
    const ms = [
      member({ member_id: "g1-a", generation: 1, alive: false, elo: 1010, wins: 3, draws: 1, losses: 2 }),
      member({ member_id: "g1-b", generation: 1, alive: false, elo: 1040, wins: 4, draws: 0, losses: 2 }),
      member({ member_id: "g0-a", generation: 0, alive: false, elo: 1100, wins: 5 }),
      member({ member_id: "g2-a", generation: 2, alive: true }),
      member({ member_id: "g2-b", generation: 2, alive: true }),
    ];
    const v = standingsView(ms);
    expect(v.evaluatedGeneration).toBe(1);
    expect(v.ranked.map((m) => m.member_id)).toEqual(["g1-b", "g1-a"]);
    // once the current population has results it is shown as usual
    ms[3] = member({ member_id: "g2-a", generation: 2, alive: true, wins: 1 });
    expect(standingsView(ms).evaluatedGeneration).toBeNull();
    expect(standingsView(ms).ranked).toHaveLength(2);
  });
});
