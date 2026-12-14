import { cx } from "./cx";

export function ProgressBar({
  value,
  label,
  tone = "accent",
  size = "md",
  indeterminate,
}: {
  /** 0..1 */
  value: number;
  label: string;
  tone?: "accent" | "success" | "brass" | "neutral";
  size?: "sm" | "md";
  indeterminate?: boolean;
}) {
  const pct = Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0)) * 100;
  return (
    <div
      className={cx("progress", `progress--${tone}`, `progress--${size}`, indeterminate && "progress--indeterminate")}
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={indeterminate ? undefined : Math.round(pct)}
    >
      <div className="progress__fill" style={{ width: indeterminate ? undefined : `${pct}%` }} />
    </div>
  );
}
