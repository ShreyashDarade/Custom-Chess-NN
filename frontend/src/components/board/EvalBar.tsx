import type { Color } from "@/api/types";
import { cx } from "@/components/ui/cx";

/**
 * Vertical evaluation bar. `whiteScore` is White's expected score 0..1.
 * The white fill grows from White's side of the board (respecting orientation).
 */
export function EvalBar({
  whiteScore,
  label,
  orientation = "white",
  horizontal,
}: {
  whiteScore: number | null;
  label?: string;
  orientation?: Color;
  horizontal?: boolean;
}) {
  const v = whiteScore === null || !Number.isFinite(whiteScore) ? 0.5 : Math.max(0.02, Math.min(0.98, whiteScore));
  const pct = v * 100;
  const text = label ?? (whiteScore === null ? "–" : `${Math.round(v * 100)}`);
  const whiteOnTop = orientation === "black";
  return (
    <div
      className={cx("eval-bar", horizontal && "eval-bar--h", whiteScore === null && "eval-bar--empty")}
      role="meter"
      aria-label="Evaluation, White's expected score"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(pct)}
      aria-valuetext={label ? `${label}` : `White ${Math.round(pct)}%`}
    >
      <div
        className="eval-bar__white"
        style={
          horizontal
            ? { width: `${pct}%`, left: 0 }
            : whiteOnTop
              ? { height: `${pct}%`, top: 0 }
              : { height: `${pct}%`, bottom: 0 }
        }
      />
      <span
        className={cx(
          "eval-bar__label",
          v >= 0.5 ? "on-white" : "on-black",
          (v >= 0.5) === whiteOnTop ? "is-top" : "is-bottom",
        )}
      >
        {text}
      </span>
    </div>
  );
}
