import { Link, useNavigate } from "react-router";
import type { RunStatus } from "@/api/types";
import { ProgressBar } from "@/components/ui";
import { fmtCompact, fmtDuration, fmtInt, fmtRelative, shortId } from "@/lib/format";
import { useNow } from "@/lib/hooks";
import { isRunActive, liveElapsedSec, PHASE_LABEL } from "../transforms";
import { RunStateBadge } from "./badges";

export function RunsTable({ runs }: { runs: RunStatus[] }) {
  const navigate = useNavigate();
  const anyActive = runs.some((r) => isRunActive(r.state));
  const now = useNow(1000, anyActive);
  const sorted = [...runs].sort((a, b) => (b.updated_at_ms || b.started_at_ms) - (a.updated_at_ms || a.started_at_ms));
  return (
    <div className="table-wrap">
      <table className="table">
        <caption className="sr-only">Evolution runs</caption>
        <thead>
          <tr>
            <th scope="col">Run</th>
            <th scope="col">State</th>
            <th scope="col">Generation</th>
            <th scope="col">Phase</th>
            <th scope="col" className="r">
              Champion Elo
            </th>
            <th scope="col" className="r">
              Networks
            </th>
            <th scope="col" className="r">
              Games
            </th>
            <th scope="col" className="r">
              Elapsed
            </th>
            <th scope="col" className="r">
              Updated
            </th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((r) => {
            const active = isRunActive(r.state);
            return (
              <tr key={r.run_id} className="is-clickable" onClick={() => navigate(`/training/runs/${encodeURIComponent(r.run_id)}`)}>
                <td>
                  <Link to={`/training/runs/${encodeURIComponent(r.run_id)}`} className="row-link tr-runname" onClick={(e) => e.stopPropagation()}>
                    <span className="truncate">{r.name || "Untitled run"}</span>
                    <span className="mono faint">{shortId(r.run_id)}</span>
                  </Link>
                </td>
                <td>
                  <RunStateBadge state={r.state} />
                </td>
                <td className="num">
                  {fmtInt(r.current_generation)}
                  <span className="faint"> / {r.total_generations ? fmtInt(r.total_generations) : "∞"}</span>
                </td>
                <td>
                  <div className="tr-phasecell">
                    <span className="truncate">{PHASE_LABEL[r.phase] ?? (r.phase || "—")}</span>
                    {active && <ProgressBar value={r.phase_progress} label={`${r.name} phase progress`} size="sm" />}
                  </div>
                </td>
                <td className="r">{r.champion_elo ? fmtInt(r.champion_elo) : "—"}</td>
                <td className="r">{fmtCompact(r.models_trained)}</td>
                <td className="r">{fmtCompact(r.games_completed)}</td>
                <td className="r">{fmtDuration(liveElapsedSec(r.elapsed_sec, r.updated_at_ms, active, now))}</td>
                <td className="r faint">{fmtRelative(r.updated_at_ms || r.started_at_ms, now)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
