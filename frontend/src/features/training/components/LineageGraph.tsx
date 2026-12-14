import { useMemo, useState } from "react";
import type { MemberSummary } from "@/api/types";
import { useChartTheme } from "@/components/charts";
import { EmptyState, Switch, cx } from "@/components/ui";
import { fmtDec, fmtInt, fmtPct, humanize, shortId } from "@/lib/format";
import { layoutLineage, lineageEdgeKeys } from "../lineageLayout";
import { NodeShape, ORIGIN_SLOT, ORIGINS, OriginGlyph } from "./badges";

const R = 7;

/**
 * Parent → offspring graph across generations. Colour and shape both encode origin; the champion
 * gets a brass ring; members no longer in the population are dimmed. Nodes are keyboard focusable.
 */
export function LineageGraph({
  members,
  championHistory,
  selected,
  onSelect,
}: {
  members: MemberSummary[];
  championHistory: string[];
  selected: string | null;
  onSelect: (id: string) => void;
}) {
  const t = useChartTheme();
  const [hover, setHover] = useState<string | null>(null);
  const [aliveOnly, setAliveOnly] = useState(false);
  const formerChamps = useMemo(() => new Set(championHistory), [championHistory]);

  const shown = useMemo(() => {
    if (!aliveOnly) return members;
    // keep alive members and their ancestry so the tree stays connected
    const byId = new Map(members.map((m) => [m.member_id, m]));
    const keep = new Set<string>();
    const stack = members.filter((m) => m.alive).map((m) => m.member_id);
    while (stack.length) {
      const id = stack.pop()!;
      if (keep.has(id)) continue;
      keep.add(id);
      for (const p of byId.get(id)?.parent_ids ?? []) stack.push(p);
    }
    return members.filter((m) => keep.has(m.member_id));
  }, [members, aliveOnly]);

  const layout = useMemo(() => layoutLineage(shown), [shown]);
  const focusId = hover ?? selected;
  const pathKeys = useMemo(
    () => (focusId ? lineageEdgeKeys(focusId, shown, layout.edges) : new Set<string>()),
    [focusId, shown, layout.edges],
  );
  const colorOf = (origin: string) => t.series[(ORIGIN_SLOT[origin] ?? 8) - 1];
  const hoverNode = hover ? layout.nodes.find((n) => n.id === hover) : null;

  if (members.length === 0)
    return (
      <EmptyState compact title="No lineage yet">
        Members appear here once generation 0 has been created.
      </EmptyState>
    );

  return (
    <div className="tr-lineage">
      <div className="tr-lineage__bar">
        <ul className="chart-legend" aria-label="Origin legend" style={{ margin: 0 }}>
          {ORIGINS.map((o) => (
            <li key={o}>
              <OriginGlyph origin={o} color={colorOf(o)} />
              {humanize(o)}
            </li>
          ))}
          <li>
            <svg width={14} height={14} viewBox="-7 -7 14 14" aria-hidden="true">
              <circle r={5} fill="none" stroke={t.brass} strokeWidth={2.5} />
            </svg>
            Champion
          </li>
          <li>
            <svg width={12} height={12} viewBox="-6 -6 12 12" aria-hidden="true">
              <circle r={5} fill={t.tick} opacity={0.35} />
            </svg>
            Retired
          </li>
        </ul>
        <Switch checked={aliveOnly} onChange={setAliveOnly} label="Current population's ancestry only" />
      </div>
      <div className="tr-lineage__scroll">
        <div className="tr-lineage__canvas" style={{ width: layout.width, height: layout.height }}>
          <svg
            width={layout.width}
            height={layout.height}
            role="group"
            aria-label={`Lineage graph: ${layout.nodes.length} members across ${layout.columns.length} generations`}
          >
            {layout.columns.map((c) => (
              <g key={c.generation}>
                <line x1={c.x} x2={c.x} y1={24} y2={layout.height - 6} stroke={t.grid} strokeWidth={1} />
                <text x={c.x} y={14} textAnchor="middle" fontSize={10.5} fill={t.tick} fontWeight={500}>
                  G{c.generation}
                </text>
              </g>
            ))}
            <g fill="none">
              {layout.edges.map((e) => {
                const key = `${e.from}>${e.to}`;
                const on = pathKeys.has(key);
                const dim = focusId && !on;
                return (
                  <path
                    key={key}
                    d={e.path}
                    stroke={on ? t.text1 : colorOf(e.origin)}
                    strokeWidth={on ? 2 : 1.25}
                    strokeDasharray={e.origin === "crossover" && !on ? "3 3" : undefined}
                    opacity={dim ? 0.12 : e.alive ? 0.7 : 0.3}
                  />
                );
              })}
            </g>
            {layout.nodes.map((n) => {
              const m = n.member;
              const fill = colorOf(m.origin);
              const isSel = selected === n.id;
              const onPath = focusId ? n.id === focusId || [...pathKeys].some((k) => k.startsWith(`${n.id}>`)) : true;
              const label = `${m.member_id}, generation ${m.generation}, ${m.origin}${n.champion ? ", current champion" : ""}${
                formerChamps.has(n.id) && !n.champion ? ", former champion" : ""
              }, Elo ${fmtInt(m.elo)}${m.alive ? "" : ", retired"}`;
              return (
                <g
                  key={n.id}
                  transform={`translate(${n.x},${n.y})`}
                  className={cx("tr-node", isSel && "is-selected")}
                  tabIndex={0}
                  role="button"
                  aria-label={label}
                  aria-pressed={isSel}
                  onClick={() => onSelect(n.id)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSelect(n.id);
                    }
                  }}
                  onMouseEnter={() => setHover(n.id)}
                  onMouseLeave={() => setHover(null)}
                  onFocus={() => setHover(n.id)}
                  onBlur={() => setHover(null)}
                  opacity={!m.alive && !n.champion ? (onPath ? 0.45 : 0.2) : onPath ? 1 : 0.35}
                >
                  <circle r={R + 6} fill="transparent" />
                  {(n.champion || formerChamps.has(n.id)) && (
                    <circle r={R + 3.5} fill="none" stroke={t.brass} strokeWidth={n.champion ? 2.5 : 1.25} strokeDasharray={n.champion ? undefined : "2 2"} />
                  )}
                  {isSel && <circle r={R + 6} fill="none" stroke={t.text1} strokeWidth={1.5} />}
                  <NodeShape origin={m.origin} r={R} fill={fill} stroke={t.surface} strokeWidth={2} />
                </g>
              );
            })}
          </svg>
          {hoverNode && (
            <div
              className="tr-lineage__tip chart-tip"
              style={{
                left: Math.min(hoverNode.x + 14, Math.max(0, layout.width - 220)),
                top: hoverNode.y + 12,
              }}
              role="tooltip"
            >
              <div className="chart-tip__title mono">{shortId(hoverNode.id, 18)}</div>
              <ul className="chart-tip__rows">
                <li className="chart-tip__row">
                  <span className="chart-tip__label">Generation · origin</span>
                  <span className="chart-tip__value">
                    G{hoverNode.member.generation} · {humanize(hoverNode.member.origin)}
                  </span>
                </li>
                <li className="chart-tip__row">
                  <span className="chart-tip__label">Elo</span>
                  <span className="chart-tip__value num">{fmtInt(hoverNode.member.elo)}</span>
                </li>
                <li className="chart-tip__row">
                  <span className="chart-tip__label">Fitness</span>
                  <span className="chart-tip__value num">{fmtDec(hoverNode.member.fitness, 3)}</span>
                </li>
                <li className="chart-tip__row">
                  <span className="chart-tip__label">Benchmark</span>
                  <span className="chart-tip__value num">{fmtPct(hoverNode.member.benchmark_score, 1)}</span>
                </li>
                <li className="chart-tip__row">
                  <span className="chart-tip__label">Parents</span>
                  <span className="chart-tip__value mono">
                    {hoverNode.member.parent_ids.length ? hoverNode.member.parent_ids.map((p) => shortId(p, 6)).join(", ") : "—"}
                  </span>
                </li>
              </ul>
              <div className="chart-tip__foot">
                {hoverNode.champion ? "Current champion · " : ""}
                {hoverNode.member.alive ? "In population" : "Retired"} · click for details
              </div>
            </div>
          )}
        </div>
      </div>
      {layout.missingParents.length > 0 && (
        <p className="faint tr-small">
          {layout.missingParents.length} parent{layout.missingParents.length === 1 ? "" : "s"} not in this run (e.g. the seed
          model) are omitted.
        </p>
      )}
    </div>
  );
}
