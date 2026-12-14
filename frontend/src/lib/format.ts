/** Formatting helpers. All pure; used by UI and tests. */

const nf0 = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
const nf1 = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1, minimumFractionDigits: 1 });
const compact = new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 });

export function fmtInt(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "—";
  return nf0.format(n);
}

export function fmtCompact(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "—";
  return Math.abs(n) < 10000 ? nf0.format(n) : compact.format(n);
}

export function fmtDec(n: number | null | undefined, digits = 1): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "—";
  if (digits === 1) return nf1.format(n);
  return n.toFixed(digits);
}

/** 0..1 → "42%" (or with decimals). */
export function fmtPct(v: number | null | undefined, digits = 0): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

/** Signed number, e.g. +12 / −4. */
export function fmtSigned(n: number, digits = 0): string {
  const s = Math.abs(n).toFixed(digits);
  if (n > 0) return `+${s}`;
  if (n < 0) return `−${s}`;
  return s;
}

/** Duration in seconds → "1h 04m", "3m 12s", "42s". */
export function fmtDuration(sec: number | null | undefined): string {
  if (sec === null || sec === undefined || !Number.isFinite(sec) || sec < 0) return "—";
  const s = Math.floor(sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
  if (m > 0) return `${m}m ${String(r).padStart(2, "0")}s`;
  return `${r}s`;
}

export function fmtMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)} s`;
}

const dateFmt = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", year: "numeric" });
const dateTimeFmt = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
});
const shortDate = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" });

export function fmtDate(ms: number | null | undefined): string {
  if (!ms) return "—";
  return dateFmt.format(new Date(ms));
}
export function fmtDateTime(ms: number | null | undefined): string {
  if (!ms) return "—";
  return dateTimeFmt.format(new Date(ms));
}
export function fmtShortDate(ms: number): string {
  return shortDate.format(new Date(ms));
}

export function fmtRelative(ms: number | null | undefined, now = Date.now()): string {
  if (!ms) return "—";
  const diff = Math.round((now - ms) / 1000);
  if (diff < 45) return "just now";
  if (diff < 3600) return `${Math.round(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.round(diff / 3600)}h ago`;
  if (diff < 86400 * 30) return `${Math.round(diff / 86400)}d ago`;
  return fmtDate(ms);
}

/** "aggressive_attacker" → "Aggressive attacker". */
export function humanize(id: string | null | undefined): string {
  if (!id) return "—";
  const s = id.replace(/[_-]+/g, " ").trim();
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** Short model / member id for dense tables. */
export function shortId(id: string | null | undefined, len = 8): string {
  if (!id) return "—";
  return id.length > len + 2 ? `${id.slice(0, len)}…` : id;
}

export function fmtBytesMb(mb: number | null | undefined): string {
  if (mb === null || mb === undefined || !Number.isFinite(mb) || mb <= 0) return "—";
  if (mb >= 1024) return `${(mb / 1024).toFixed(1)} GB`;
  return `${Math.round(mb)} MB`;
}

export function fmtParams(n: number): string {
  if (!n) return "—";
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`;
  return String(n);
}

/** Centipawns (white POV) → "+1.24", "#3", "−#2". */
export function fmtEval(cp: number | null, mate: number | null = null): string {
  if (mate !== null && mate !== undefined) return mate > 0 ? `#${mate}` : `−#${Math.abs(mate)}`;
  if (cp === null || cp === undefined) return "—";
  if (Math.abs(cp) >= 9000) return cp > 0 ? "+M" : "−M";
  return fmtSigned(cp / 100, 2);
}
