import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { DotItemDotProps } from "recharts";
import { ChartPanel, ChartTooltipBox, useChartTheme } from "@/components/charts";
import { CLASS_LABEL, evalText, type EvalRow } from "./analysisTransforms";
import { ClassBadge } from "./ClassBadge";
import { useClassColors } from "./useClassColors";

/** Eval graph: White's win% per ply (50% = equal), blunder/mistake markers, click to jump. */
export function EvalGraph({
  rows,
  currentPly,
  onSelectPly,
}: {
  rows: EvalRow[];
  currentPly: number;
  onSelectPly: (ply: number) => void;
}) {
  const t = useChartTheme();
  const cls = useClassColors();
  const color = t.series[0];
  const table = (
    <div className="table-wrap">
      <table className="table table--compact">
        <thead>
          <tr>
            <th scope="col">Move</th>
            <th scope="col" className="r">
              Eval
            </th>
            <th scope="col" className="r">
              White win %
            </th>
            <th scope="col">Class</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.ply} className={r.ply === currentPly ? "is-selected" : undefined}>
              <td className="mono">
                <button type="button" className="an-linkbtn" onClick={() => onSelectPly(r.ply)}>
                  {r.label}
                </button>
              </td>
              <td className="r">{evalText(r.rawCp)}</td>
              <td className="r">{r.win === null ? "—" : `${r.win.toFixed(1)}%`}</td>
              <td>{r.cls ? <ClassBadge cls={r.cls} /> : null}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
  return (
    <ChartPanel
      title="Evaluation"
      subtitle="White's winning chances by move · click the graph to jump"
      legend={[
        { label: "White win %", color },
        { label: "Mistake", color: cls.mistake },
        { label: "Blunder", color: cls.blunder },
      ]}
      table={table}
      height={200}
      empty={rows.length <= 1 ? "No evaluated moves" : undefined}
    >
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart
          data={rows}
          margin={{ top: 6, right: 8, bottom: 0, left: 0 }}
          onClick={(state) => {
            const idx = state?.activeTooltipIndex;
            const i = typeof idx === "number" ? idx : Number(idx);
            if (Number.isFinite(i) && rows[i]) onSelectPly(rows[i].ply);
          }}
          style={{ cursor: "pointer" }}
        >
          <CartesianGrid stroke={t.grid} vertical={false} />
          <XAxis
            dataKey="ply"
            type="number"
            domain={[0, Math.max(1, rows[rows.length - 1]?.ply ?? 1)]}
            tickFormatter={(v: number) => (v % 2 === 1 ? String(Math.ceil(v / 2)) : "")}
            stroke={t.axis}
            tick={{ fill: t.tick, fontSize: 11 }}
            tickLine={false}
            allowDecimals={false}
            minTickGap={16}
          />
          <YAxis
            domain={[0, 100]}
            ticks={[0, 25, 50, 75, 100]}
            tickFormatter={(v: number) => `${v}`}
            stroke="transparent"
            tick={{ fill: t.tick, fontSize: 11 }}
            tickLine={false}
            width={30}
          />
          <ReferenceLine y={50} stroke={t.axis} strokeWidth={1} />
          <ReferenceLine x={currentPly} stroke={t.text2} strokeDasharray="6 4" strokeWidth={1.5} />
          <Tooltip
            isAnimationActive={false}
            cursor={{ stroke: t.axis, strokeWidth: 1 }}
            content={({ active, payload }) => {
              const row = payload?.[0]?.payload as EvalRow | undefined;
              if (!active || !row) return null;
              return (
                <ChartTooltipBox
                  title={row.label}
                  rows={[
                    { label: "Eval", value: evalText(row.rawCp) },
                    { label: "White win", value: row.win === null ? "—" : `${row.win.toFixed(1)}%`, color },
                    ...(row.cls ? [{ label: "Move", value: CLASS_LABEL[row.cls], color: cls[row.cls] }] : []),
                  ]}
                />
              );
            }}
          />
          <Area
            dataKey="win"
            type="monotone"
            baseValue={50}
            stroke="none"
            fill={color}
            fillOpacity={0.1}
            isAnimationActive={false}
            connectNulls
            activeDot={false}
            tooltipType="none"
          />
          <Line
            dataKey="win"
            type="monotone"
            stroke={color}
            strokeWidth={2}
            dot={false}
            activeDot={{ r: 4.5, fill: color, stroke: t.surface, strokeWidth: 2 }}
            isAnimationActive={false}
            connectNulls
          />
          {(["mistake", "blunder"] as const).map((k) => (
            <Line
              key={k}
              dataKey={k}
              stroke="none"
              isAnimationActive={false}
              activeDot={false}
              legendType="none"
              tooltipType="none"
              dot={(p: DotItemDotProps) =>
                typeof p.value === "number" && typeof p.cx === "number" && typeof p.cy === "number" ? (
                  <circle key={`${k}-${p.index}`} cx={p.cx} cy={p.cy} r={4.5} fill={cls[k]} stroke={t.surface} strokeWidth={2} />
                ) : (
                  <g key={`${k}-${p.index}`} />
                )
              }
            />
          ))}
        </ComposedChart>
      </ResponsiveContainer>
    </ChartPanel>
  );
}
