import type { Color, GameClock } from "@/api/types";

/** Max tolerated disagreement between the server timestamp and local receive time before we trust local time. */
const SKEW_TOLERANCE_MS = 2000;

/**
 * Pick the local time anchor for a clock snapshot. Remaining times in the snapshot are valid at
 * `clock.server_ts`; if the local clock disagrees with the server's by more than a couple of seconds
 * (clock skew), fall back to the time the snapshot was received.
 */
export function clockAnchor(clock: GameClock, receivedAt: number): number {
  return Math.abs(receivedAt - clock.server_ts) <= SKEW_TOLERANCE_MS ? clock.server_ts : receivedAt;
}

/** Remaining milliseconds for `color` at local time `now`, never negative. */
export function remainingMs(clock: GameClock, color: Color, now: number, receivedAt: number): number {
  const base = color === "white" ? clock.white_ms : clock.black_ms;
  if (clock.running !== color) return Math.max(0, base);
  const elapsed = Math.max(0, now - clockAnchor(clock, receivedAt));
  return Math.max(0, base - elapsed);
}

/**
 * Format a clock: "1:02:03" for ≥1h, "4:05" for ≥10s... and "9.4" style tenths under 10 seconds
 * (rendered as "0:09.4").
 */
export function formatClock(ms: number): string {
  const clamped = Math.max(0, ms);
  if (clamped < 10000) {
    const tenths = Math.floor(clamped / 100);
    return `0:0${Math.floor(tenths / 10)}.${tenths % 10}`;
  }
  const totalSec = Math.floor(clamped / 1000);
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  const ss = String(s).padStart(2, "0");
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${ss}`;
  return `${m}:${ss}`;
}

export type ClockUrgency = "normal" | "low" | "critical";

export function clockUrgency(ms: number, baseMs: number): ClockUrgency {
  const lowThreshold = Math.min(30000, Math.max(10000, baseMs * 0.1));
  if (ms <= 10000) return "critical";
  if (ms <= lowThreshold) return "low";
  return "normal";
}

/** "5+3" style label from a time control. */
export function timeControlLabel(baseMs: number, incMs: number): string {
  const baseMin = baseMs / 60000;
  const base = Number.isInteger(baseMin) ? String(baseMin) : baseMin.toFixed(1).replace(/\.0$/, "");
  return `${base}+${Math.round(incMs / 1000)}`;
}

export interface TimePreset {
  id: string;
  label: string;
  category: "Bullet" | "Blitz" | "Rapid" | "Classical" | "Untimed";
  base_ms: number;
  increment_ms: number;
}

export const TIME_PRESETS: TimePreset[] = [
  { id: "1+0", label: "1+0", category: "Bullet", base_ms: 60000, increment_ms: 0 },
  { id: "2+1", label: "2+1", category: "Bullet", base_ms: 120000, increment_ms: 1000 },
  { id: "3+0", label: "3+0", category: "Blitz", base_ms: 180000, increment_ms: 0 },
  { id: "3+2", label: "3+2", category: "Blitz", base_ms: 180000, increment_ms: 2000 },
  { id: "5+0", label: "5+0", category: "Blitz", base_ms: 300000, increment_ms: 0 },
  { id: "5+3", label: "5+3", category: "Blitz", base_ms: 300000, increment_ms: 3000 },
  { id: "10+0", label: "10+0", category: "Rapid", base_ms: 600000, increment_ms: 0 },
  { id: "10+5", label: "10+5", category: "Rapid", base_ms: 600000, increment_ms: 5000 },
  { id: "15+10", label: "15+10", category: "Rapid", base_ms: 900000, increment_ms: 10000 },
  { id: "30+0", label: "30+0", category: "Classical", base_ms: 1800000, increment_ms: 0 },
  { id: "30+20", label: "30+20", category: "Classical", base_ms: 1800000, increment_ms: 20000 },
];
