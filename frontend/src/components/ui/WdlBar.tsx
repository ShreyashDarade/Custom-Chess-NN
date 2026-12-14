import { fmtPct } from "@/lib/format";
import { cx } from "./cx";

/** Thin segmented bar: white wins / draws / black wins (or win/draw/loss). Values are fractions. */
export function WdlBar({
  win,
  draw,
  loss,
  labels = ["White", "Draw", "Black"],
  size = "md",
  showText,
}: {
  win: number;
  draw: number;
  loss: number;
  labels?: [string, string, string];
  size?: "sm" | "md" | "lg";
  showText?: boolean;
}) {
  const total = win + draw + loss || 1;
  const parts = [
    { key: "w", v: win / total, label: labels[0] },
    { key: "d", v: draw / total, label: labels[1] },
    { key: "l", v: loss / total, label: labels[2] },
  ];
  const aria = parts.map((p) => `${p.label} ${fmtPct(p.v)}`).join(", ");
  return (
    <div className={cx("wdl", `wdl--${size}`, showText && "wdl--text")} role="img" aria-label={aria} title={aria}>
      {parts.map((p) =>
        p.v > 0 ? (
          <span key={p.key} className={`wdl__seg wdl__seg--${p.key}`} style={{ flexGrow: p.v }}>
            {showText && p.v >= 0.12 && <span className="wdl__txt num">{fmtPct(p.v)}</span>}
          </span>
        ) : null,
      )}
    </div>
  );
}
