import type { MetricPoint } from "@/api/types";
import { ChartPanel, LineChartView, type LineSeries } from "@/components/charts";
import { fmtDec, humanize } from "@/lib/format";
import { groupMetricKeys, metricRows } from "../transforms";
import { DataTable } from "./DataTable";

function fmtMetric(v: number): string {
  const a = Math.abs(v);
  if (a !== 0 && (a < 0.001 || a >= 1e5)) return v.toExponential(1);
  if (a < 1) return v.toFixed(3);
  return fmtDec(v, a < 100 ? 2 : 0);
}

/** Job metric history as small multiples: one chart per scale group, never a dual axis. */
export function MetricCharts({ history }: { history: MetricPoint[] }) {
  const groups = groupMetricKeys(history);
  const rows = metricRows(history);
  if (groups.length === 0) return null;
  return (
    <div className="grid-2">
      {groups.map((g) => {
        const series: LineSeries[] = g.keys.slice(0, 8).map((k, i) => ({ key: k, label: humanize(k), slot: i + 1 }));
        return (
          <ChartPanel
            key={g.id}
            title={g.label}
            height={180}
            legend={series.map((s) => ({ label: s.label, color: `var(--series-${s.slot})` }))}
            table={
              <DataTable
                caption={`${g.label} by step`}
                rows={rows}
                rowKey={(r) => String(r.step)}
                columns={[
                  { key: "step", label: "Step", align: "r", render: (r) => r.step },
                  ...g.keys.map((k) => ({
                    key: k,
                    label: humanize(k),
                    align: "r" as const,
                    render: (r: Record<string, number | null>) => (r[k] === null || r[k] === undefined ? "—" : fmtMetric(r[k]!)),
                  })),
                ]}
              />
            }
          >
            <LineChartView
              data={rows}
              xKey="step"
              series={series}
              yFormat={fmtMetric}
              xFormat={(v) => `${v}`}
              tooltipTitle={(x) => `Step ${x}`}
            />
          </ChartPanel>
        );
      })}
    </div>
  );
}
