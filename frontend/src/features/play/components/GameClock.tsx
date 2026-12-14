import type { Color, GameClock as Clock } from "@/api/types";
import { cx } from "@/components/ui";
import { clockUrgency, formatClock, remainingMs } from "@/lib/clock";
import { useNow } from "@/lib/hooks";

/** Server-authoritative clock rendered locally from the last snapshot (`server_ts`). */
export function GameClock({
  clock,
  color,
  receivedAt,
  live,
}: {
  clock: Clock;
  color: Color;
  receivedAt: number;
  /** Game active (clock may tick). */
  live: boolean;
}) {
  const ticking = live && clock.running === color;
  const now = useNow(100, ticking);
  const ms = ticking ? remainingMs(clock, color, now, receivedAt) : color === "white" ? clock.white_ms : clock.black_ms;
  const urgency = clockUrgency(ms, clock.base_ms);
  return (
    <div
      className={cx("pl-clock", ticking && "is-running", `is-${urgency}`)}
      role="timer"
      aria-label={`${color} clock`}
      aria-live="off"
    >
      <span className="num">{formatClock(ms)}</span>
    </div>
  );
}
