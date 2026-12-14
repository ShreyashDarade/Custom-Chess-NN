import { useState, type ReactNode } from "react";
import { divergingColor, useChartTheme } from "./chartTheme";

export interface HeatCell {
  /** 0..1 score of the row player vs the column player; null = no games. */
  score: number | null;
  /** Shown in the cell when it fits. */
  text?: string;
  detail?: ReactNode;
}

/** Crosstable heatmap with a diverging scale centred on 0.5. Hover/focus a cell for details. */
export function Heatmap({
  rows,
  cols,
  cells,
  label,
  highlight,
}: {
  rows: string[];
  cols: string[];
  /** cells[r][c] */
  cells: (HeatCell | null)[][];
  label: string;
  highlight?: string;
}) {
  const t = useChartTheme();
  const [hover, setHover] = useState<{ r: number; c: number } | null>(null);
  const active = hover ? cells[hover.r]?.[hover.c] : null;
  return (
    <div className="heatmap">
      <div className="heatmap__scroll">
        <table className="heatmap__table" aria-label={label}>
          <thead>
            <tr>
              <th scope="col" className="heatmap__corner">
                <span className="sr-only">Row vs column</span>
              </th>
              {cols.map((c, i) => (
                <th key={`${c}${i}`} scope="col" className="heatmap__col" title={c}>
                  <span>{c}</span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, ri) => (
              <tr key={`${r}${ri}`} className={highlight === r ? "is-highlight" : undefined}>
                <th scope="row" className="heatmap__row" title={r}>
                  {r}
                </th>
                {cols.map((_, ci) => {
                  const cell = cells[ri]?.[ci] ?? null;
                  if (ri === ci && !cell)
                    return <td key={ci} className="heatmap__cell heatmap__cell--self" aria-label="Same player" />;
                  const bg = cell && cell.score !== null ? divergingColor(cell.score, t) : "transparent";
                  const strong = cell && cell.score !== null && Math.abs(cell.score - 0.5) > 0.28;
                  return (
                    <td
                      key={ci}
                      tabIndex={cell ? 0 : -1}
                      className="heatmap__cell"
                      style={{ background: bg, color: strong ? "#fff" : undefined }}
                      onMouseEnter={() => setHover({ r: ri, c: ci })}
                      onMouseLeave={() => setHover(null)}
                      onFocus={() => setHover({ r: ri, c: ci })}
                      onBlur={() => setHover(null)}
                      aria-label={cell ? `${r} vs ${cols[ci]}: ${cell.text ?? ""}` : `${r} vs ${cols[ci]}: no games`}
                    >
                      {cell?.text ?? ""}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="heatmap__foot">
        <div className="heatmap__scale" aria-hidden="true">
          <span>Row loses</span>
          <span
            className="heatmap__ramp"
            style={{ background: `linear-gradient(90deg, ${t.divNeg}, ${t.divMid}, ${t.divPos})` }}
          />
          <span>Row wins</span>
        </div>
        <div className="heatmap__detail" aria-live="polite">
          {hover && active ? (
            <>
              <strong>{rows[hover.r]}</strong> vs <strong>{cols[hover.c]}</strong> · {active.detail ?? active.text}
            </>
          ) : (
            <span className="faint">Hover a cell for the head-to-head</span>
          )}
        </div>
      </div>
    </div>
  );
}
