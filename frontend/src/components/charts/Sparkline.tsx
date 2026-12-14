import { useMemo } from "react";

/** Tiny dependency-free sparkline (SVG polyline), de-emphasised with the last point accented. */
export function Sparkline({
  values,
  width = 120,
  height = 28,
  label,
}: {
  values: number[];
  width?: number;
  height?: number;
  label: string;
}) {
  const pts = useMemo(() => {
    const vs = values.filter((v) => Number.isFinite(v));
    if (vs.length < 2) return null;
    const min = Math.min(...vs);
    const max = Math.max(...vs);
    const span = max - min || 1;
    return vs.map((v, i) => [
      (i / (vs.length - 1)) * (width - 4) + 2,
      height - 3 - ((v - min) / span) * (height - 6),
    ]);
  }, [values, width, height]);
  if (!pts) return null;
  const last = pts[pts.length - 1];
  return (
    <svg className="sparkline" width="100%" height={height} viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role="img" aria-label={label}>
      <polyline
        points={pts.map((p) => p.join(",")).join(" ")}
        fill="none"
        stroke="var(--text-3)"
        strokeWidth={1.5}
        vectorEffect="non-scaling-stroke"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
      <circle cx={last[0]} cy={last[1]} r={2.5} fill="var(--accent)" />
    </svg>
  );
}
