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
import { ChartTooltipBox } from "./ChartTooltip";
import { useChartTheme } from "./chartTheme";

export interface LineSeries {
  key: string;
  label: string;
  /** Categorical slot 1..8, or "brass" for champion-type emphasis. */
  slot: number | "brass";
  dashed?: boolean;
  /** Fill a 10% wash under the line. */
  area?: boolean;
  /** Render dots at every point (sparse series). */
  dots?: boolean;
}

export interface RefLine {
  y: number;
  label: string;
}

export type Row = Record<string, number | string | null | undefined>;

/** Generic multi-series line chart: 2px lines, hairline grid, crosshair tooltip. */
export function LineChartView({
  data,
  xKey,
  series,
  yFormat = (v) => String(v),
  xFormat = (v) => String(v),
  tooltipTitle,
  yDomain,
  refLines,
  onPointClick,
  syncId,
}: {
  data: Row[];
  xKey: string;
  series: LineSeries[];
  yFormat?: (v: number) => string;
  xFormat?: (v: number | string) => string;
  tooltipTitle?: (x: number | string) => string;
  yDomain?: [number | "auto" | "dataMin" | "dataMax", number | "auto" | "dataMin" | "dataMax"];
  refLines?: RefLine[];
  onPointClick?: (row: Row) => void;
  syncId?: string;
}) {
  const t = useChartTheme();
  const colorOf = (s: LineSeries) => (s.slot === "brass" ? t.brass : t.series[(s.slot - 1) % 8]);
  return (
    <ResponsiveContainer width="100%" height="100%">
      <ComposedChart
        data={data}
        margin={{ top: 6, right: 12, bottom: 0, left: 0 }}
        syncId={syncId}
        onClick={(state) => {
          if (!onPointClick) return;
          const idx = state?.activeTooltipIndex;
          const i = typeof idx === "number" ? idx : Number(idx);
          if (Number.isFinite(i) && data[i]) onPointClick(data[i]);
        }}
        style={{ cursor: onPointClick ? "pointer" : undefined }}
      >
        <CartesianGrid stroke={t.grid} vertical={false} />
        <XAxis
          dataKey={xKey}
          tickFormatter={xFormat}
          stroke={t.axis}
          tick={{ fill: t.tick, fontSize: 11 }}
          tickLine={false}
          minTickGap={24}
        />
        <YAxis
          tickFormatter={yFormat}
          stroke="transparent"
          tick={{ fill: t.tick, fontSize: 11 }}
          tickLine={false}
          width={44}
          domain={yDomain ?? ["auto", "auto"]}
          allowDecimals
        />
        {refLines?.map((r) => (
          <ReferenceLine
            key={r.label}
            y={r.y}
            stroke={t.text2}
            strokeDasharray="6 4"
            strokeWidth={1.5}
            label={{ value: r.label, position: "insideTopRight", fill: t.text2, fontSize: 10 }}
          />
        ))}
        <Tooltip
          cursor={{ stroke: t.axis, strokeWidth: 1 }}
          isAnimationActive={false}
          content={({ active, payload, label }) => {
            if (!active || !payload || payload.length === 0) return null;
            const x = label as number | string;
            return (
              <ChartTooltipBox
                title={tooltipTitle ? tooltipTitle(x) : xFormat(x)}
                rows={series
                  .map((s) => {
                    const p = payload.find((pp) => pp.dataKey === s.key);
                    const v = p?.value;
                    if (typeof v !== "number") return null;
                    return { label: s.label, color: colorOf(s), value: yFormat(v), dashed: s.dashed };
                  })
                  .filter((r): r is NonNullable<typeof r> => r !== null)}
              />
            );
          }}
        />
        {series
          .filter((s) => s.area)
          .map((s) => (
            <Area
              key={`${s.key}-area`}
              dataKey={s.key}
              type="monotone"
              stroke="none"
              fill={colorOf(s)}
              fillOpacity={0.1}
              isAnimationActive={false}
              connectNulls
              tooltipType="none"
              activeDot={false}
            />
          ))}
        {series.map((s) => (
          <Line
            key={s.key}
            dataKey={s.key}
            name={s.label}
            type="monotone"
            stroke={colorOf(s)}
            strokeWidth={2}
            strokeDasharray={s.dashed ? "5 4" : undefined}
            dot={s.dots ? { r: 3, fill: colorOf(s), stroke: t.surface, strokeWidth: 2 } : false}
            activeDot={{ r: 4.5, fill: colorOf(s), stroke: t.surface, strokeWidth: 2 }}
            isAnimationActive={false}
            connectNulls
          />
        ))}
      </ComposedChart>
    </ResponsiveContainer>
  );
}
