/**
 * Pure data transforms for the training dashboard: chart rows, live-event merging,
 * crosstable matrices, metric grouping, run-state rules and config validation.
 */
import type {
  EvolutionConfig,
  FitnessWeights,
  GenerationSummary,
  MemberSummary,
  MetricPoint,
  PairwiseResult,
  RunDetail,
  RunEvent,
} from "@/api/types";
import type { HeatCell } from "@/components/charts";
import type { Tone } from "@/components/ui";

// ─────────────── Chart rows ───────────────

export interface GenerationRow {
  [key: string]: number | null;
  generation: number;
  best_elo: number | null;
  mean_elo: number | null;
  champion_elo: number | null;
  mean_win_rate: number | null;
  best_fitness: number | null;
  mean_fitness: number | null;
  mean_human_top1: number | null;
  mean_train_loss: number | null;
  champion_benchmark_score: number | null;
  mean_benchmark_score: number | null;
  games_played: number;
  duration_sec: number;
}

/** Proto3 sends 0 for "unknown"; for metrics where 0 is implausible we chart a gap instead. */
const zeroAsGap = (v: number | null | undefined): number | null =>
  v === null || v === undefined || !Number.isFinite(v) || v === 0 ? null : v;
const finiteOrNull = (v: number | null | undefined): number | null =>
  v === null || v === undefined || !Number.isFinite(v) ? null : v;

/** GenerationSummary[] → chart rows sorted by generation (deduplicated, last write wins). */
export function generationRows(gens: readonly GenerationSummary[]): GenerationRow[] {
  const byGen = new Map<number, GenerationSummary>();
  for (const g of gens) byGen.set(g.generation, g);
  return [...byGen.values()]
    .sort((a, b) => a.generation - b.generation)
    .map((g) => ({
      generation: g.generation,
      best_elo: finiteOrNull(g.best_elo),
      mean_elo: finiteOrNull(g.mean_elo),
      champion_elo: finiteOrNull(g.champion_elo),
      mean_win_rate: finiteOrNull(g.mean_win_rate),
      best_fitness: finiteOrNull(g.best_fitness),
      mean_fitness: finiteOrNull(g.mean_fitness),
      mean_human_top1: zeroAsGap(g.mean_human_top1),
      mean_train_loss: zeroAsGap(g.mean_train_loss),
      champion_benchmark_score: finiteOrNull(g.champion_benchmark_score),
      mean_benchmark_score: finiteOrNull(g.mean_benchmark_score),
      games_played: g.games_played,
      duration_sec: g.duration_sec,
    }));
}

/** True if any row has a non-null value for `key`. */
export function hasSeries(rows: readonly GenerationRow[], key: keyof GenerationRow): boolean {
  return rows.some((r) => r[key] !== null && r[key] !== undefined);
}

// ─────────────── Live event merging ───────────────

export function upsertGeneration(list: readonly GenerationSummary[], g: GenerationSummary): GenerationSummary[] {
  const out = list.filter((x) => x.generation !== g.generation);
  out.push(g);
  return out.sort((a, b) => a.generation - b.generation);
}

export function upsertMember(list: readonly MemberSummary[], m: MemberSummary): MemberSummary[] {
  const idx = list.findIndex((x) => x.member_id === m.member_id);
  if (idx < 0) return [...list, m];
  const out = list.slice();
  out[idx] = m;
  return out;
}

/** Merge one streamed RunEvent into a cached RunDetail (immutable). */
export function applyRunEvent(detail: RunDetail, ev: RunEvent): RunDetail {
  let next: RunDetail = detail;
  if (ev.status) next = { ...next, status: ev.status };
  if (ev.generation) next = { ...next, generations: upsertGeneration(next.generations ?? [], ev.generation) };
  if (ev.member) {
    let members = upsertMember(next.members ?? [], ev.member);
    if (ev.member.is_champion) {
      const champ = ev.member.member_id;
      members = members.map((m) => (m.is_champion && m.member_id !== champ ? { ...m, is_champion: false } : m));
    }
    next = { ...next, members };
  }
  if (ev.kind === "champion_changed") {
    const champ = ev.status?.champion_id || (ev.member?.is_champion ? ev.member.member_id : "");
    const hist = next.champion_history ?? [];
    if (champ && hist[hist.length - 1] !== champ) next = { ...next, champion_history: [...hist, champ] };
  }
  return next;
}

/** Event kinds that warrant re-fetching the full run detail (aggregates we can't recompute). */
export const STRUCTURAL_EVENTS = new Set(["generation_complete", "member_updated", "champion_changed"]);

// ─────────────── Crosstable ───────────────

export interface CrossMatrix {
  ids: string[];
  cells: (HeatCell | null)[][];
}

/**
 * PairwiseResult[] → square matrix. Cell [r][c] is r's score vs c: (wins + ½·draws) / games.
 * Multiple entries for the same pair (either orientation) are summed. `order` fixes row order.
 */
export function pairingsToMatrix(pairings: readonly PairwiseResult[], order?: readonly string[]): CrossMatrix {
  const ids: string[] = [];
  const seen = new Set<string>();
  const add = (id: string) => {
    if (!seen.has(id)) {
      seen.add(id);
      ids.push(id);
    }
  };
  for (const id of order ?? []) if (pairings.some((p) => p.a === id || p.b === id)) add(id);
  for (const p of pairings) {
    add(p.a);
    add(p.b);
  }
  const idx = new Map(ids.map((id, i) => [id, i]));
  const tally: { w: number; d: number; l: number }[][] = ids.map(() => ids.map(() => ({ w: 0, d: 0, l: 0 })));
  for (const p of pairings) {
    if (p.a === p.b) continue;
    const i = idx.get(p.a)!;
    const j = idx.get(p.b)!;
    tally[i][j].w += p.a_wins;
    tally[i][j].d += p.draws;
    tally[i][j].l += p.b_wins;
    tally[j][i].w += p.b_wins;
    tally[j][i].d += p.draws;
    tally[j][i].l += p.a_wins;
  }
  const cells = tally.map((row, i) =>
    row.map((t, j): HeatCell | null => {
      if (i === j) return null;
      const n = t.w + t.d + t.l;
      if (n === 0) return null;
      const score = (t.w + 0.5 * t.d) / n;
      return {
        score,
        text: `${Math.round(score * 100)}`,
        detail: `${t.w}W ${t.d}D ${t.l}L · ${(score * 100).toFixed(0)}% over ${n} game${n === 1 ? "" : "s"}`,
      };
    }),
  );
  return { ids, cells };
}

// ─────────────── Job metrics ───────────────

export interface MetricGroup {
  id: string;
  label: string;
  keys: string[];
}

export function metricKeys(history: readonly MetricPoint[]): string[] {
  const keys = new Set<string>();
  for (const p of history) for (const k of Object.keys(p.values ?? {})) keys.add(k);
  return [...keys].sort();
}

export function metricRows(history: readonly MetricPoint[]): Record<string, number | null>[] {
  return [...history]
    .sort((a, b) => a.step - b.step)
    .map((p) => {
      const row: Record<string, number | null> = { step: p.step };
      for (const [k, v] of Object.entries(p.values ?? {})) row[k] = Number.isFinite(v) ? v : null;
      return row;
    });
}

/**
 * Split metric keys into groups that share a scale so they can be charted on one axis
 * (small multiples instead of a dual axis): losses, 0..1 ratios, learning rates, then the rest
 * bucketed by order of magnitude.
 */
export function groupMetricKeys(history: readonly MetricPoint[]): MetricGroup[] {
  const keys = metricKeys(history);
  const values = (k: string) =>
    history.map((p) => p.values?.[k]).filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  const groups = new Map<string, MetricGroup>();
  const push = (id: string, label: string, key: string) => {
    const g = groups.get(id) ?? { id, label, keys: [] };
    g.keys.push(key);
    groups.set(id, g);
  };
  for (const k of keys) {
    const vs = values(k);
    if (/loss/i.test(k)) push("loss", "Loss", k);
    else if (/(^|_)(lr|learning_rate)($|_)/i.test(k)) push("lr", "Learning rate", k);
    else if (vs.length > 0 && vs.every((v) => v >= 0 && v <= 1)) push("ratio", "Accuracy & rates", k);
    else {
      const max = Math.max(1e-12, ...vs.map((v) => Math.abs(v)));
      const mag = Math.floor(Math.log10(max));
      push(`mag${mag}`, `Other (~1e${mag})`, k);
    }
  }
  const order = ["loss", "ratio", "lr"];
  return [...groups.values()].sort((a, b) => {
    const ia = order.indexOf(a.id);
    const ib = order.indexOf(b.id);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.id.localeCompare(b.id);
  });
}

// ─────────────── Run state rules ───────────────

export type RunAction = "pause" | "resume" | "stop" | "save";

/** Controls that make sense in a given run state. */
export function allowedActions(state: string | undefined | null): RunAction[] {
  switch (state) {
    case "running":
      return ["pause", "save", "stop"];
    case "paused":
      return ["resume", "save", "stop"];
    case "pending":
      return ["stop"];
    case "interrupted":
    case "stopped":
    case "failed":
      return ["resume"];
    default:
      return [];
  }
}

/** Run is doing (or about to do) work: poll fast and tick the clock. */
export function isRunActive(state: string | undefined | null): boolean {
  return state === "running" || state === "pending" || state === "stopping";
}

export function runStateTone(state: string | undefined | null): Tone {
  switch (state) {
    case "running":
      return "accent";
    case "completed":
      return "success";
    case "failed":
      return "danger";
    case "paused":
    case "interrupted":
    case "stopping":
      return "warning";
    default:
      return "neutral";
  }
}

export const PHASE_LABEL: Record<string, string> = {
  init: "Initialising",
  selfplay: "Self-play",
  training: "Gradient training",
  tournament: "Round-robin tournament",
  benchmark: "Benchmark vs fixed pool",
  gating: "Champion gating",
  selection: "Selection",
  reproduction: "Reproduction",
  idle: "Idle",
};

export const PHASES = ["selfplay", "training", "tournament", "benchmark", "gating", "selection", "reproduction"];

/** Elapsed seconds, ticking locally from the last server update while the run is active. */
export function liveElapsedSec(elapsedSec: number, updatedAtMs: number, active: boolean, now: number): number {
  if (!active || !updatedAtMs) return elapsedSec;
  return elapsedSec + Math.max(0, (now - updatedAtMs) / 1000);
}

// ─────────────── Config ───────────────

export const FITNESS_KEYS: (keyof FitnessWeights)[] = [
  "tournament_elo",
  "benchmark_score",
  "win_rate",
  "draw_rate",
  "acpl",
  "blunder_rate",
  "tactical_accuracy",
  "human_top1",
  "human_similarity",
  "consistency",
];

export const EMPTY_WEIGHTS: FitnessWeights = {
  tournament_elo: 0,
  benchmark_score: 0,
  win_rate: 0,
  draw_rate: 0,
  acpl: 0,
  blunder_rate: 0,
  tactical_accuracy: 0,
  human_top1: 0,
  human_similarity: 0,
  consistency: 0,
};

/** Fill a possibly-partial config (nested weights may be null) so every control has a value. */
export function normaliseConfig(c: EvolutionConfig): EvolutionConfig & { fitness_weights: FitnessWeights } {
  return { ...c, fitness_weights: { ...EMPTY_WEIGHTS, ...(c.fitness_weights ?? {}) } };
}

export type ConfigErrors = Partial<Record<keyof EvolutionConfig | "fitness_weights", string>>;

export function validateConfig(c: EvolutionConfig): ConfigErrors {
  const e: ConfigErrors = {};
  if (c.population_size < 2) e.population_size = "Needs at least 2 members";
  if (c.elite_count >= c.population_size) e.elite_count = "Must be smaller than the population";
  if (c.tournament_size < 1) e.tournament_size = "At least 1";
  else if (c.tournament_size > c.population_size) e.tournament_size = "Can't exceed the population";
  if (c.mutation_strength < 0 || c.mutation_strength > 1) e.mutation_strength = "Between 0 and 1";
  if (c.weight_noise_std < 0) e.weight_noise_std = "Can't be negative";
  if (!(c.learning_rate > 0)) e.learning_rate = "Must be positive";
  if (c.max_plies < 20) e.max_plies = "At least 20 plies";
  if (c.parallel_games < 1) e.parallel_games = "At least 1";
  if (c.gating_games < 0) e.gating_games = "Can't be negative";
  const w = c.fitness_weights;
  if (w && FITNESS_KEYS.every((k) => (w[k] ?? 0) === 0)) e.fitness_weights = "At least one fitness weight must be non-zero";
  if (w && FITNESS_KEYS.some((k) => (w[k] ?? 0) < 0)) e.fitness_weights = "Weights can't be negative";
  return e;
}

/** Normalised share of each fitness weight (sums to 1; zeros when all weights are zero). */
export function weightShares(w: FitnessWeights): Record<keyof FitnessWeights, number> {
  const total = FITNESS_KEYS.reduce((s, k) => s + Math.max(0, w[k] ?? 0), 0);
  const out = {} as Record<keyof FitnessWeights, number>;
  for (const k of FITNESS_KEYS) out[k] = total > 0 ? Math.max(0, w[k] ?? 0) / total : 0;
  return out;
}

// ─────────────── Members ───────────────

/** Current population ranked by Elo (desc), then fitness. */
export function rankedAlive(members: readonly MemberSummary[]): MemberSummary[] {
  return members.filter((m) => m.alive).sort((a, b) => b.elo - a.elo || b.fitness - a.fitness);
}

const gamesOf = (m: MemberSummary) => m.wins + m.draws + m.losses;

/**
 * Members to show in the standings table. Normally the current (alive) population; but right after
 * a generation is bred (or when a run ends) the new population has not played yet, so fall back to
 * the most recent generation that has tournament results. `evaluatedGeneration` is set in that case.
 */
export function standingsView(members: readonly MemberSummary[]): {
  ranked: MemberSummary[];
  evaluatedGeneration: number | null;
} {
  const alive = rankedAlive(members);
  if (alive.length === 0 || alive.some((m) => gamesOf(m) > 0)) return { ranked: alive, evaluatedGeneration: null };
  const played = members.filter((m) => gamesOf(m) > 0);
  if (played.length === 0) return { ranked: alive, evaluatedGeneration: null };
  const gen = Math.max(...played.map((m) => m.generation));
  const ranked = played
    .filter((m) => m.generation === gen)
    .sort((a, b) => b.elo - a.elo || b.fitness - a.fitness);
  return { ranked, evaluatedGeneration: gen };
}

/** Global [min, max] of CI bounds across members, for drawing CI bars on a shared scale. */
export function ciExtent(members: readonly MemberSummary[]): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const m of members) {
    const l = Math.min(m.elo_ci_low || m.elo, m.elo);
    const h = Math.max(m.elo_ci_high || m.elo, m.elo);
    lo = Math.min(lo, l);
    hi = Math.max(hi, h);
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
  if (hi - lo < 1) return [lo - 50, hi + 50];
  return [lo, hi];
}
