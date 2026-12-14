import { cx } from "./cx";

export function StatusDot({ tone, pulse, label }: { tone: "good" | "warn" | "bad" | "idle"; pulse?: boolean; label?: string }) {
  return (
    <span
      className={cx("status-dot", `status-dot--${tone}`, pulse && "status-dot--pulse")}
      role={label ? "img" : undefined}
      aria-label={label}
      aria-hidden={label ? undefined : true}
    />
  );
}
