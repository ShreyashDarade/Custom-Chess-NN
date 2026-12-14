import { useNavigate } from "react-router";
import type { RatingPoint } from "@/api/types";
import { ChartPanel, LineChartView, useChartTheme, type LineSeries } from "@/components/charts";
import { Badge } from "@/components/ui";
import { fmtDateTime, fmtShortDate, fmtSigned, humanize } from "@/lib/format";
import { ratingDelta, ratingRows, type RatingRow } from "./dashboardTransforms";

const SERIES: LineSeries[] = [
  { key: "game", label: "Game rating", slot: 1, area: true },
  { key: "puzzle", label: "Puzzle rating", slot: 2, dashed: true },
];

export function RatingChart({ points, loading }: { points: RatingPoint[] | undefined; loading?: boolean }) {
  const theme = useChartTheme();
  const navigate = useNavigate();
  const rows = ratingRows(points ?? []);
  const hasPuzzle = rows.some((r) => r.puzzle !== null);
  const series = hasPuzzle ? SERIES : SERIES.slice(0, 1);
  const delta = ratingDelta(rows);
  const sparse = rows.length < 12;
  const tsByIndex = (x: number | string) => {
    const ts = typeof x === "number" ? x : Number(x);
    return Number.isFinite(ts) ? ts : 0;
  };
  return (
    <ChartPanel
      title="Rating progression"
      subtitle={rows.length > 0 ? `${rows.length} rating events` : undefined}
      actions={
        delta !== null ? (
          <Badge tone={delta >= 0 ? "success" : "danger"} title="Game rating change over this history">
            {fmtSigned(delta)}
          </Badge>
        ) : undefined
      }
      height={240}
      legend={series.map((s) => ({
        label: s.label,
        color: s.slot === "brass" ? theme.brass : theme.series[(s.slot as number) - 1],
        dashed: s.dashed,
      }))}
      empty={
        loading ? "Loading rating history…" : rows.length < 2 ? "Play rated games or puzzles to see your rating move." : undefined
      }
      table={
        <table className="table table--compact">
          <thead>
            <tr>
              <th>Date</th>
              <th>Event</th>
              <th className="r">Game</th>
              <th className="r">Puzzle</th>
            </tr>
          </thead>
          <tbody>
            {[...rows].reverse().map((r: RatingRow, i) => (
              <tr key={`${r.ts}-${i}`}>
                <td>{fmtDateTime(r.ts)}</td>
                <td>{humanize(r.kind)}</td>
                <td className="r">{r.game ?? "—"}</td>
                <td className="r">{r.puzzle ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      }
    >
      <LineChartView
        data={rows}
        xKey="ts"
        series={series.map((s) => ({ ...s, dots: sparse }))}
        xFormat={(x) => fmtShortDate(tsByIndex(x))}
        tooltipTitle={(x) => fmtDateTime(tsByIndex(x))}
        yFormat={(v) => String(Math.round(v))}
        onPointClick={(row) => {
          const id = row.game_id;
          if (typeof id === "string" && id) navigate(`/games/${id}`);
        }}
      />
    </ChartPanel>
  );
}
