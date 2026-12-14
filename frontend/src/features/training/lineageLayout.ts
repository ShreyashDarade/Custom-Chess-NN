/**
 * Layout for the evolutionary lineage graph: one column per generation, members ordered within a
 * column by the barycentre of their parents' positions (classic Sugiyama heuristic) to reduce edge
 * crossings, and cubic edges from parent to offspring.
 */
import type { MemberSummary } from "@/api/types";

export interface LineageOptions {
  colWidth?: number;
  rowHeight?: number;
  padX?: number;
  padY?: number;
  /** Extra space above nodes for column headers. */
  headerHeight?: number;
}

export interface LineageNode {
  id: string;
  member: MemberSummary;
  x: number;
  y: number;
  col: number;
  row: number;
  champion: boolean;
}

export interface LineageEdge {
  from: string;
  to: string;
  /** Origin of the child (drives edge colour). */
  origin: string;
  path: string;
  /** Child is alive in the current population. */
  alive: boolean;
}

export interface LineageLayout {
  nodes: LineageNode[];
  edges: LineageEdge[];
  columns: { generation: number; x: number }[];
  width: number;
  height: number;
  /** Parent ids referenced but not present among members. */
  missingParents: string[];
}

const DEFAULTS: Required<LineageOptions> = { colWidth: 76, rowHeight: 30, padX: 28, padY: 16, headerHeight: 22 };

export function layoutLineage(
  members: readonly MemberSummary[],
  championIds: Iterable<string> = [],
  opts: LineageOptions = {},
): LineageLayout {
  const o = { ...DEFAULTS, ...opts };
  const champs = new Set(championIds);
  if (members.length === 0) {
    return { nodes: [], edges: [], columns: [], width: 0, height: 0, missingParents: [] };
  }

  // Deduplicate by id (last wins) and bucket by generation.
  const byId = new Map<string, MemberSummary>();
  for (const m of members) byId.set(m.member_id, m);
  const gens = [...new Set([...byId.values()].map((m) => m.generation))].sort((a, b) => a - b);
  const colOf = new Map(gens.map((g, i) => [g, i]));
  const buckets: MemberSummary[][] = gens.map(() => []);
  for (const m of byId.values()) buckets[colOf.get(m.generation)!].push(m);

  const rowOf = new Map<string, number>();
  const maxRows = Math.max(...buckets.map((b) => b.length));

  buckets.forEach((bucket) => {
    const offset = (maxRows - bucket.length) / 2;
    const scored = bucket.map((m) => {
      const parentRows = m.parent_ids
        .map((p) => rowOf.get(p))
        .filter((r): r is number => r !== undefined);
      const bary = parentRows.length > 0 ? parentRows.reduce((s, r) => s + r, 0) / parentRows.length : Infinity;
      return { m, bary };
    });
    scored.sort(
      (a, b) =>
        (a.bary === b.bary ? 0 : a.bary < b.bary ? -1 : 1) ||
        b.m.fitness - a.m.fitness ||
        b.m.elo - a.m.elo ||
        a.m.member_id.localeCompare(b.m.member_id),
    );
    scored.forEach(({ m }, i) => rowOf.set(m.member_id, i + offset));
  });

  const nodes: LineageNode[] = [];
  const pos = new Map<string, { x: number; y: number }>();
  for (const m of byId.values()) {
    const col = colOf.get(m.generation)!;
    const row = rowOf.get(m.member_id)!;
    const x = o.padX + col * o.colWidth;
    const y = o.padY + o.headerHeight + row * o.rowHeight;
    pos.set(m.member_id, { x, y });
    nodes.push({ id: m.member_id, member: m, x, y, col, row, champion: m.is_champion || champs.has(m.member_id) });
  }
  nodes.sort((a, b) => a.col - b.col || a.row - b.row);

  const edges: LineageEdge[] = [];
  const missing = new Set<string>();
  for (const m of byId.values()) {
    const to = pos.get(m.member_id)!;
    for (const pid of new Set(m.parent_ids)) {
      const from = pos.get(pid);
      if (!from) {
        if (pid) missing.add(pid);
        continue;
      }
      const dx = Math.max(12, (to.x - from.x) / 2);
      edges.push({
        from: pid,
        to: m.member_id,
        origin: m.origin,
        alive: m.alive,
        path: `M${from.x},${from.y} C${from.x + dx},${from.y} ${to.x - dx},${to.y} ${to.x},${to.y}`,
      });
    }
  }

  return {
    nodes,
    edges,
    columns: gens.map((g, i) => ({ generation: g, x: o.padX + i * o.colWidth })),
    width: o.padX * 2 + (gens.length - 1) * o.colWidth,
    height: o.padY * 2 + o.headerHeight + (maxRows - 1) * o.rowHeight,
    missingParents: [...missing],
  };
}

/** All ancestors of `id` (excluding itself), walking parent_ids; cycle-safe. */
export function ancestorsOf(id: string, members: readonly MemberSummary[]): Set<string> {
  const byId = new Map(members.map((m) => [m.member_id, m]));
  const out = new Set<string>();
  const stack = [...(byId.get(id)?.parent_ids ?? [])];
  while (stack.length > 0) {
    const p = stack.pop()!;
    if (out.has(p) || p === id) continue;
    out.add(p);
    for (const pp of byId.get(p)?.parent_ids ?? []) stack.push(pp);
  }
  return out;
}

/** Edges whose endpoints both lie on the lineage of `id` (itself + ancestors). */
export function lineageEdgeKeys(id: string, members: readonly MemberSummary[], edges: readonly LineageEdge[]): Set<string> {
  const onPath = ancestorsOf(id, members);
  onPath.add(id);
  const out = new Set<string>();
  for (const e of edges) if (onPath.has(e.from) && onPath.has(e.to)) out.add(`${e.from}>${e.to}`);
  return out;
}
