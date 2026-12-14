import { useMemo } from "react";
import { useSettings } from "@/app/settings";

export interface ChartTheme {
  series: string[];
  grid: string;
  axis: string;
  tick: string;
  text1: string;
  text2: string;
  surface: string;
  brass: string;
  win: string;
  draw: string;
  loss: string;
  divNeg: string;
  divMid: string;
  divPos: string;
}

function read(style: CSSStyleDeclaration, name: string, fallback: string): string {
  const v = style.getPropertyValue(name).trim();
  return v || fallback;
}

/** Resolve chart tokens to concrete colours for the active theme (SVG attributes can't rely on var()). */
export function useChartTheme(): ChartTheme {
  const { resolvedTheme } = useSettings();
  return useMemo(() => {
    const s = getComputedStyle(document.documentElement);
    const dark = resolvedTheme === "dark";
    return {
      series: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => read(s, `--series-${i}`, "#338ced")),
      grid: read(s, "--chart-grid", dark ? "#26282c" : "#ebebe7"),
      axis: read(s, "--chart-axis", dark ? "#474a50" : "#c2c2bd"),
      tick: read(s, "--chart-tick", dark ? "#8d9098" : "#6b6e74"),
      text1: read(s, "--text-1", dark ? "#ededef" : "#18191b"),
      text2: read(s, "--text-2", dark ? "#a4a7ae" : "#5a5d63"),
      surface: read(s, "--surface-1", dark ? "#141518" : "#ffffff"),
      brass: read(s, "--brass", "#d9a744"),
      win: read(s, "--res-win", "#3fbf5a"),
      draw: read(s, "--res-draw", "#8b8f97"),
      loss: read(s, "--res-loss", "#eb5a5b"),
      divNeg: read(s, "--div-neg", "#eb6263"),
      divMid: read(s, "--div-mid", "#383838"),
      divPos: read(s, "--div-pos", "#338ced"),
    };
  }, [resolvedTheme]);
}

/** Linear interpolation between two hex colours. */
export function mixHex(a: string, b: string, t: number): string {
  const pa = parseHex(a);
  const pb = parseHex(b);
  if (!pa || !pb) return t < 0.5 ? a : b;
  const c = pa.map((v, i) => Math.round(v + (pb[i] - v) * Math.max(0, Math.min(1, t))));
  return `#${c.map((v) => v.toString(16).padStart(2, "0")).join("")}`;
}

function parseHex(h: string): [number, number, number] | null {
  const m = /^#?([0-9a-f]{6})$/i.exec(h.trim());
  if (!m) return null;
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** Diverging colour for a 0..1 score where 0.5 is neutral. */
export function divergingColor(score: number, theme: Pick<ChartTheme, "divNeg" | "divMid" | "divPos">): string {
  if (!Number.isFinite(score)) return theme.divMid;
  if (score >= 0.5) return mixHex(theme.divMid, theme.divPos, (score - 0.5) * 2);
  return mixHex(theme.divMid, theme.divNeg, (0.5 - score) * 2);
}
