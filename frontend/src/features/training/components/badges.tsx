import { Badge, StatusDot } from "@/components/ui";
import { humanize } from "@/lib/format";
import { runStateTone } from "../transforms";

export function RunStateBadge({ state }: { state: string }) {
  const tone = runStateTone(state);
  return (
    <Badge tone={tone} dot={state !== "running"}>
      {state === "running" && <StatusDot tone="good" pulse />}
      {humanize(state || "unknown")}
    </Badge>
  );
}

/** Categorical slot (1-based) per member origin; shapes give a second, colour-independent channel. */
export const ORIGIN_SLOT: Record<string, number> = { seed: 1, elite: 3, mutation: 2, crossover: 5 };
export const ORIGINS = ["seed", "elite", "mutation", "crossover"] as const;

export function OriginBadge({ origin }: { origin: string }) {
  const slot = ORIGIN_SLOT[origin] ?? 8;
  return (
    <span className="tr-origin">
      <OriginGlyph origin={origin} color={`var(--series-${slot})`} />
      {humanize(origin)}
    </span>
  );
}

/** Small SVG glyph matching the lineage graph node shapes. */
export function OriginGlyph({ origin, color, size = 10 }: { origin: string; color: string; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="-6 -6 12 12" aria-hidden="true">
      <NodeShape origin={origin} r={5} fill={color} stroke="none" />
    </svg>
  );
}

export function NodeShape({
  origin,
  r,
  fill,
  stroke,
  strokeWidth = 0,
}: {
  origin: string;
  r: number;
  fill: string;
  stroke: string;
  strokeWidth?: number;
}) {
  if (origin === "seed") {
    const s = r * 0.9;
    return <rect x={-s} y={-s} width={s * 2} height={s * 2} rx={1.5} fill={fill} stroke={stroke} strokeWidth={strokeWidth} />;
  }
  if (origin === "crossover") {
    const s = r * 1.2;
    return <polygon points={`0,${-s} ${s},0 0,${s} ${-s},0`} fill={fill} stroke={stroke} strokeWidth={strokeWidth} />;
  }
  if (origin === "elite") {
    return (
      <>
        <circle r={r} fill={fill} stroke={stroke} strokeWidth={strokeWidth} />
        <circle r={r * 0.4} fill="var(--surface-1)" stroke="none" />
      </>
    );
  }
  return <circle r={r} fill={fill} stroke={stroke} strokeWidth={strokeWidth} />;
}
