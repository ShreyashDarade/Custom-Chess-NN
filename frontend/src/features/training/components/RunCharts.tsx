import type { GenerationSummary } from "@/api/types";
import { ChartPanel, LineChartView, type LineSeries } from "@/components/charts";
import { fmtDec, fmtInt, fmtPct } from "@/lib/format";
import { generationRows, hasSeries, type GenerationRow } from "../transforms";
import { DataTable } from "./DataTable";

interface ChartSpec {
  id: string;
  title: string;
  subtitle?: string;
  series: LineSeries[];
  fmt: (v: number) => string;
  yDomain?: [number, number];
}

const colorOf = (s: LineSeries) => (s.slot === "brass" ? "var(--brass)" : `var(--series-${s.slot})`);

const SPECS: ChartSpec[] = [
  {
    id: "elo",
    title: "Elo progression",
    subtitle: "Population tournament Elo per generation",
    series: [
      { key: "champion_elo", label: "Champion", slot: "brass" },
      { key: "best_elo", label: "Best", slot: 1 },
      { key: "mean_elo", label: "Mean", slot: 3, dashed: true },
    ],
    fmt: (v) => fmtInt(v),
  },
  {
    id: "winrate",
    title: "Win rate",
    subtitle: "Mean population win rate",
    series: [{ key: "mean_win_rate", label: "Mean win rate", slot: 1, area: true }],
    fmt: (v) => fmtPct(v),
    yDomain: [0, 1],
  },
  {
    id: "fitness",
    title: "Fitness",
    subtitle: "Rank-normalised multi-objective fitness",
    series: [
      { key: "best_fitness", label: "Best", slot: 1 },
      { key: "mean_fitness", label: "Mean", slot: 3, dashed: true },
    ],
    fmt: (v) => fmtDec(v, 2),
  },
  {
    id: "benchmark",
    title: "Benchmark score",
    subtitle: "Score vs the fixed, held-out opponent pool",
    series: [
      { key: "champion_benchmark_score", label: "Champion", slot: "brass" },
      { key: "mean_benchmark_score", label: "Mean", slot: 3, dashed: true },
    ],
    fmt: (v) => fmtPct(v),
    yDomain: [0, 1],
  },
  {
    id: "human",
    title: "Human top-1 accuracy",
    subtitle: "Held-out human move prediction (mean)",
    series: [{ key: "mean_human_top1", label: "Human top-1", slot: 1, area: true }],
    fmt: (v) => fmtPct(v, 1),
  },
  {
    id: "loss",
    title: "Training loss",
    subtitle: "Mean mixed-objective loss",
    series: [{ key: "mean_train_loss", label: "Train loss", slot: 1 }],
    fmt: (v) => fmtDec(v, 3),
  },
];

export function RunCharts({ generations }: { generations: GenerationSummary[] }) {
  const rows = generationRows(generations);
  return (
    <div className="grid-2 tr-charts">
      {SPECS.map((spec) => {
        const present = spec.series.filter((s) => hasSeries(rows, s.key as keyof GenerationRow));
        const empty =
          rows.length === 0
            ? "Charts fill in as generations complete"
            : present.length === 0
              ? "Not reported for this run yet"
              : undefined;
        return (
          <ChartPanel
            key={spec.id}
            title={spec.title}
            subtitle={spec.subtitle}
            height={200}
            empty={empty}
            legend={present.map((s) => ({ label: s.label, color: colorOf(s), dashed: s.dashed }))}
            table={
              <DataTable
                caption={`${spec.title} by generation`}
                rows={rows}
                rowKey={(r) => String(r.generation)}
                columns={[
                  { key: "g", label: "Gen", align: "r", render: (r) => r.generation },
                  ...present.map((s) => ({
                    key: s.key,
                    label: s.label,
                    align: "r" as const,
                    render: (r: GenerationRow) => {
                      const v = r[s.key];
                      return v === null || v === undefined ? "—" : spec.fmt(v);
                    },
                  })),
                ]}
              />
            }
          >
            <LineChartView
              data={rows}
              xKey="generation"
              series={present.map((s) => ({ ...s, dots: rows.length <= 12 }))}
              yFormat={spec.fmt}
              xFormat={(v) => `G${v}`}
              tooltipTitle={(x) => `Generation ${x}`}
              yDomain={spec.yDomain}
              syncId="run-charts"
            />
          </ChartPanel>
        );
      })}
    </div>
  );
}
