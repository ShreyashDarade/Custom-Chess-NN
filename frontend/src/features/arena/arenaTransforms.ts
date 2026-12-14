/**
 * Pure data transforms for the Arena feature (tested in arenaTransforms.test.ts).
 */
import type {
  CrosstableEntry,
  Participant,
  Personality,
  SkillTier,
  Standing,
  Tournament,
  TournamentConfig,
} from "@/api/types";
import { humanize } from "@/lib/format";

// ─────────────── Crosstable ───────────────

export interface PairCell {
  games: number;
  wins: number;
  draws: number;
  losses: number;
  /** Points scored by the row participant. */
  points: number;
  /** 0..1 score of the row participant, null when no games. */
  score: number | null;
}

/**
 * Aggregate crosstable entries (both colours) into an n×n matrix from the row participant's
 * point of view. cells[r][c] is null on the diagonal and when r/c never met.
 */
export function crosstableMatrix(entries: readonly CrosstableEntry[], n: number): (PairCell | null)[][] {
  const m: (PairCell | null)[][] = Array.from({ length: n }, () => Array.from({ length: n }, () => null));
  const bump = (r: number, c: number, res: "w" | "d" | "l") => {
    if (r < 0 || c < 0 || r >= n || c >= n || r === c) return;
    const cell = m[r][c] ?? { games: 0, wins: 0, draws: 0, losses: 0, points: 0, score: null };
    cell.games += 1;
    if (res === "w") cell.wins += 1;
    else if (res === "d") cell.draws += 1;
    else cell.losses += 1;
    cell.points = cell.wins + cell.draws / 2;
    cell.score = cell.points / cell.games;
    m[r][c] = cell;
  };
  for (const e of entries) {
    if (e.result === "1-0") {
      bump(e.white, e.black, "w");
      bump(e.black, e.white, "l");
    } else if (e.result === "0-1") {
      bump(e.white, e.black, "l");
      bump(e.black, e.white, "w");
    } else if (e.result === "1/2-1/2") {
      bump(e.white, e.black, "d");
      bump(e.black, e.white, "d");
    }
  }
  return m;
}

/** "1.5/2" style text for a heatmap cell. */
export function pairCellText(cell: PairCell): string {
  const pts = Number.isInteger(cell.points) ? String(cell.points) : cell.points.toFixed(1);
  return `${pts}/${cell.games}`;
}

// ─────────────── Standings ───────────────

/** Rank order: points desc, then Elo desc, then fewer games played, then label. */
export function sortStandings(standings: readonly Standing[]): Standing[] {
  return [...standings].sort(
    (a, b) => b.points - a.points || b.elo - a.elo || a.played - b.played || a.label.localeCompare(b.label),
  );
}

export function leaderOf(t: Pick<Tournament, "standings">): Standing | null {
  const s = sortStandings(t.standings).filter((x) => x.played > 0);
  return s[0] ?? null;
}

/**
 * Shared axis for Elo confidence intervals: covers every [elo − ci, elo + ci] and 0 (the reference),
 * padded by 8% and rounded outward to a multiple of 50.
 */
export function ciAxisBounds(standings: readonly Pick<Standing, "elo" | "elo_ci">[]): [number, number] {
  if (standings.length === 0) return [-100, 100];
  let lo = 0;
  let hi = 0;
  for (const s of standings) {
    const ci = Number.isFinite(s.elo_ci) ? Math.abs(s.elo_ci) : 0;
    lo = Math.min(lo, s.elo - ci);
    hi = Math.max(hi, s.elo + ci);
  }
  const pad = Math.max(10, (hi - lo) * 0.08);
  lo = Math.floor((lo - pad) / 50) * 50;
  hi = Math.ceil((hi + pad) / 50) * 50;
  if (hi - lo < 100) {
    lo -= 50;
    hi += 50;
  }
  return [lo, hi];
}

/** Position of a value on [lo, hi] as a 0..100 percentage, clamped. */
export function axisPct(v: number, [lo, hi]: [number, number]): number {
  if (hi <= lo) return 50;
  return Math.max(0, Math.min(100, ((v - lo) / (hi - lo)) * 100));
}

// ─────────────── Live boards ───────────────

export interface LiveBoard {
  gameId: string;
  fen: string;
  uci: string;
  san: string;
  ply: number;
  /** Local receive time (ms). */
  seenAt: number;
}

export type LiveBoards = Record<string, LiveBoard>;

export interface ArenaMoveMessage {
  game_id: string;
  fen: string;
  uci: string;
  san: string;
  ply: number;
}

/** Apply a live move. Out-of-order (older ply) messages are ignored. */
export function applyLiveMove(state: LiveBoards, msg: ArenaMoveMessage, now: number): LiveBoards {
  const prev = state[msg.game_id];
  if (prev && prev.ply > msg.ply) return state;
  return {
    ...state,
    [msg.game_id]: { gameId: msg.game_id, fen: msg.fen, uci: msg.uci, san: msg.san, ply: msg.ply, seenAt: now },
  };
}

/** Drop boards whose game is finished (in the crosstable) or that went quiet for `staleMs`. */
export function pruneLiveBoards(
  state: LiveBoards,
  finished: ReadonlySet<string>,
  now: number,
  staleMs = 30000,
): LiveBoards {
  let changed = false;
  const out: LiveBoards = {};
  for (const [id, b] of Object.entries(state)) {
    if (finished.has(id) || now - b.seenAt > staleMs) {
      changed = true;
      continue;
    }
    out[id] = b;
  }
  return changed ? out : state;
}

/** Boards to render: most recently active first, at most `limit`, stable by game id for ties. */
export function visibleBoards(state: LiveBoards, limit = 8): LiveBoard[] {
  return Object.values(state)
    .sort((a, b) => b.seenAt - a.seenAt || a.gameId.localeCompare(b.gameId))
    .slice(0, limit)
    .sort((a, b) => a.gameId.localeCompare(b.gameId));
}

// ─────────────── Participants / config ───────────────

export interface ParticipantDraft {
  key: number;
  label: string;
  /** User typed a label: stop auto-generating it. */
  labelEdited: boolean;
  profile_id: string;
  personality: string;
  model_id: string;
  /** Raw text of the optional Elo override. */
  elo: string;
}

export interface LabelContext {
  tiers: readonly Pick<SkillTier, "id" | "label">[];
  personalities: readonly Pick<Personality, "id" | "label">[];
  models?: readonly { model_id: string; display_name: string }[];
}

/** "Advanced · Aggressive attacker · 1850 · champion-g12" */
export function autoLabel(d: Omit<ParticipantDraft, "key" | "label" | "labelEdited">, ctx: LabelContext): string {
  const tier = ctx.tiers.find((t) => t.id === d.profile_id)?.label || humanize(d.profile_id);
  const parts = [tier];
  if (d.personality) parts.push(ctx.personalities.find((p) => p.id === d.personality)?.label || humanize(d.personality));
  const elo = d.elo.trim() ? Number(d.elo) : NaN;
  if (Number.isFinite(elo)) parts.push(String(Math.round(elo)));
  if (d.model_id) {
    const m = ctx.models?.find((x) => x.model_id === d.model_id);
    parts.push(m?.display_name || d.model_id);
  }
  return parts.join(" · ");
}

export function draftLabel(d: ParticipantDraft, ctx: LabelContext): string {
  return d.labelEdited ? d.label : autoLabel(d, ctx);
}

/** Make labels unique by suffixing duplicates with " #2", " #3", … (first occurrence untouched). */
export function uniquifyLabels(labels: readonly string[]): string[] {
  const seen = new Map<string, number>();
  return labels.map((raw) => {
    const l = raw.trim();
    const n = (seen.get(l) ?? 0) + 1;
    seen.set(l, n);
    return n === 1 ? l : `${l} #${n}`;
  });
}

export const MIN_PARTICIPANTS = 2;
export const MAX_PARTICIPANTS = 16;

export interface FormDraft {
  name: string;
  participants: ParticipantDraft[];
  games_per_pair: number;
  max_concurrency: number;
  opening_variety: boolean;
  max_plies: number;
}

export interface FormErrors {
  name?: string;
  participants?: string;
  games_per_pair?: string;
  max_concurrency?: string;
  max_plies?: string;
  /** Per-row errors keyed by draft key. */
  rows: Record<number, string>;
}

export function hasErrors(e: FormErrors): boolean {
  return !!(e.name || e.participants || e.games_per_pair || e.max_concurrency || e.max_plies) || Object.keys(e.rows).length > 0;
}

export function validateForm(f: FormDraft, ctx: LabelContext): FormErrors {
  const errors: FormErrors = { rows: {} };
  if (!f.name.trim()) errors.name = "Give the tournament a name";
  const n = f.participants.length;
  if (n < MIN_PARTICIPANTS) errors.participants = `Add at least ${MIN_PARTICIPANTS} participants`;
  else if (n > MAX_PARTICIPANTS) errors.participants = `At most ${MAX_PARTICIPANTS} participants`;
  const labels = f.participants.map((p) => draftLabel(p, ctx).trim());
  const counts = new Map<string, number>();
  for (const l of labels) counts.set(l, (counts.get(l) ?? 0) + 1);
  f.participants.forEach((p, i) => {
    if (!p.profile_id) errors.rows[p.key] = "Choose a skill tier";
    else if (!labels[i]) errors.rows[p.key] = "Label can't be empty";
    else if ((counts.get(labels[i]) ?? 0) > 1) errors.rows[p.key] = "Labels must be unique";
    else if (p.elo.trim()) {
      const e = Number(p.elo);
      if (!Number.isFinite(e) || e < 400 || e > 2800) errors.rows[p.key] = "Elo must be 400–2800";
    }
  });
  if (!Number.isInteger(f.games_per_pair) || f.games_per_pair < 2) errors.games_per_pair = "At least 2 games per pair";
  else if (f.games_per_pair % 2 !== 0) errors.games_per_pair = "Must be even so colours are balanced";
  if (!Number.isInteger(f.max_concurrency) || f.max_concurrency < 1 || f.max_concurrency > 64)
    errors.max_concurrency = "Between 1 and 64";
  if (!Number.isInteger(f.max_plies) || f.max_plies < 20 || f.max_plies > 1000) errors.max_plies = "Between 20 and 1000";
  return errors;
}

export function toConfig(f: FormDraft, ctx: LabelContext): TournamentConfig {
  const labels = uniquifyLabels(f.participants.map((p) => draftLabel(p, ctx)));
  const participants: Participant[] = f.participants.map((p, i) => {
    const out: Participant = { label: labels[i], profile_id: p.profile_id };
    if (p.personality) out.personality = p.personality;
    if (p.model_id) out.model_id = p.model_id;
    const elo = p.elo.trim() ? Number(p.elo) : NaN;
    if (Number.isFinite(elo)) out.elo = Math.round(elo);
    return out;
  });
  return {
    name: f.name.trim(),
    participants,
    games_per_pair: f.games_per_pair,
    max_concurrency: f.max_concurrency,
    opening_variety: f.opening_variety,
    max_plies: f.max_plies,
  };
}

/** Total games of a round robin with `n` participants. */
export function totalGames(n: number, gamesPerPair: number): number {
  return n < 2 ? 0 : ((n * (n - 1)) / 2) * gamesPerPair;
}
