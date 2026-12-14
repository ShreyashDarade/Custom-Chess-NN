import type { RunStatus } from "@/api/types";
import { ProgressBar, cx } from "@/components/ui";
import { fmtPct } from "@/lib/format";
import { PHASE_LABEL, PHASES, isRunActive } from "../transforms";

/** Current phase within the generation loop + its progress and the service's status message. */
export function PhaseBar({ status }: { status: RunStatus }) {
  const idx = PHASES.indexOf(status.phase);
  const active = isRunActive(status.state);
  return (
    <div className="tr-phase panel">
      <div className="tr-phase__head">
        <div>
          <span className="section-label">Phase</span>
          <p className="tr-phase__name">
            {PHASE_LABEL[status.phase] ?? (status.phase || "—")}
            <span className="faint num"> · {fmtPct(status.phase_progress)}</span>
          </p>
        </div>
        {status.message && <p className="tr-phase__msg muted">{status.message}</p>}
      </div>
      <ProgressBar
        value={status.phase_progress}
        label="Phase progress"
        tone={status.state === "paused" ? "neutral" : "accent"}
        indeterminate={status.state === "pending"}
      />
      <ol className="tr-steps" aria-label="Generation loop">
        {PHASES.map((p, i) => (
          <li key={p} className={cx(i < idx && "is-done", i === idx && "is-current", i === idx && active && "is-live")}>
            {PHASE_LABEL[p]}
          </li>
        ))}
      </ol>
    </div>
  );
}
