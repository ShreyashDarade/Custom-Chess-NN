import { fmtPct } from "@/lib/format";
import type { BarDatum } from "./dashboardTransforms";

/**
 * Horizontal score bars (dataviz spec: ≤24px thick, 4px rounded data end, value at the tip,
 * text in text tokens, dashed 50% reference line).
 */
export function PerformanceBars({ bars, label }: { bars: BarDatum[]; label: string }) {
  return (
    <div className="db-bars" role="table" aria-label={label}>
      <div role="rowgroup" className="sr-only">
        <div role="row">
          <span role="columnheader">Opponent</span>
          <span role="columnheader">Score</span>
          <span role="columnheader">Games</span>
        </div>
      </div>
      <div role="rowgroup" className="db-bars__rows">
        {bars.map((b) => (
          <div role="row" key={b.id} className="db-bar" title={`${b.label}: ${fmtPct(b.score)} over ${b.games} games`}>
            <span role="rowheader" className="db-bar__label truncate">
              {b.label}
            </span>
            <span role="cell" className="db-bar__track">
              <span className="db-bar__ref" aria-hidden="true" />
              <span className="db-bar__fill" style={{ width: `${Math.max(0.5, b.score * 100)}%` }} />
              <span className="db-bar__value num" style={{ left: `${Math.max(0.5, b.score * 100)}%` }}>
                {fmtPct(b.score)}
              </span>
            </span>
            <span role="cell" className="db-bar__games num faint">
              {b.games}
            </span>
          </div>
        ))}
      </div>
      <div className="db-bars__axis" aria-hidden="true">
        <span />
        <span className="db-bars__axis-scale">
          <span>0%</span>
          <span>50%</span>
          <span>100%</span>
        </span>
        <span className="faint">games</span>
      </div>
    </div>
  );
}
