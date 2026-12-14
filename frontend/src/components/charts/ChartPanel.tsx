import { useId, useState, type ReactNode } from "react";
import { BarChart3, Table2 } from "lucide-react";
import { IconButton, Panel } from "@/components/ui";

export interface LegendItem {
  label: string;
  color: string;
  dashed?: boolean;
}

/**
 * Panel for a chart with a legend row and a chart/table toggle (accessible data view).
 */
export function ChartPanel({
  title,
  subtitle,
  legend,
  table,
  children,
  actions,
  height = 220,
  empty,
}: {
  title: ReactNode;
  subtitle?: ReactNode;
  legend?: LegendItem[];
  /** Table view of the same data. */
  table?: ReactNode;
  children: ReactNode;
  actions?: ReactNode;
  height?: number;
  /** When set, replaces the chart (e.g. "No generations yet"). */
  empty?: ReactNode;
}) {
  const [view, setView] = useState<"chart" | "table">("chart");
  const id = useId();
  return (
    <Panel
      title={title}
      subtitle={subtitle}
      actions={
        <>
          {actions}
          {table && !empty && (
            <IconButton
              size="sm"
              label={view === "chart" ? "Show as table" : "Show as chart"}
              icon={view === "chart" ? <Table2 size={14} /> : <BarChart3 size={14} />}
              onClick={() => setView(view === "chart" ? "table" : "chart")}
              aria-controls={id}
            />
          )}
        </>
      }
    >
      <div id={id}>
        {empty ? (
          <div className="chart-empty" style={{ height }}>
            {empty}
          </div>
        ) : view === "table" && table ? (
          <div className="chart-table" style={{ maxHeight: height + 40 }}>
            {table}
          </div>
        ) : (
          <>
            {legend && legend.length > 1 && (
              <ul className="chart-legend" aria-label="Legend">
                {legend.map((l) => (
                  <li key={l.label}>
                    <span
                      className={l.dashed ? "chart-legend__key chart-legend__key--dashed" : "chart-legend__key"}
                      style={{ background: l.dashed ? undefined : l.color, borderColor: l.color }}
                      aria-hidden="true"
                    />
                    {l.label}
                  </li>
                ))}
              </ul>
            )}
            <div className="chart-area" style={{ height }}>
              {children}
            </div>
          </>
        )}
      </div>
    </Panel>
  );
}
