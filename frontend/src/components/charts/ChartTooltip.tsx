import type { ReactNode } from "react";

export interface TooltipRow {
  color?: string;
  label: string;
  value: ReactNode;
  dashed?: boolean;
}

export function ChartTooltipBox({ title, rows, footer }: { title?: ReactNode; rows: TooltipRow[]; footer?: ReactNode }) {
  return (
    <div className="chart-tip">
      {title !== undefined && <div className="chart-tip__title">{title}</div>}
      <ul className="chart-tip__rows">
        {rows.map((r) => (
          <li key={r.label} className="chart-tip__row">
            {r.color && (
              <span
                className="chart-tip__key"
                style={{ background: r.dashed ? "transparent" : r.color, borderColor: r.color }}
                aria-hidden="true"
              />
            )}
            <span className="chart-tip__label">{r.label}</span>
            <span className="chart-tip__value num">{r.value}</span>
          </li>
        ))}
      </ul>
      {footer && <div className="chart-tip__foot">{footer}</div>}
    </div>
  );
}
