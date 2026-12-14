import { Link, useNavigate } from "react-router";
import { Crown } from "lucide-react";
import type { Tournament } from "@/api/types";
import { Badge, ProgressBar } from "@/components/ui";
import { fmtInt, fmtRelative } from "@/lib/format";
import { leaderOf } from "./arenaTransforms";
import { statusInfo } from "./status";

export function TournamentList({ tournaments, now }: { tournaments: Tournament[]; now: number }) {
  const navigate = useNavigate();
  const sorted = [...tournaments].sort((a, b) => b.created_at - a.created_at);
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Tournament</th>
            <th>Status</th>
            <th style={{ minWidth: 160 }}>Progress</th>
            <th className="r">Players</th>
            <th>Leader</th>
            <th className="r">Created</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((t) => {
            const st = statusInfo(t.status);
            const leader = leaderOf(t);
            const frac = t.games_total > 0 ? t.games_finished / t.games_total : 0;
            return (
              <tr key={t.id} className="is-clickable" onClick={() => navigate(`/arena/${t.id}`)}>
                <td>
                  <Link to={`/arena/${t.id}`} className="ar-name" onClick={(e) => e.stopPropagation()}>
                    {t.name || "Untitled tournament"}
                  </Link>
                </td>
                <td>
                  <Badge tone={st.tone} dot={t.status === "running"}>
                    {st.label}
                  </Badge>
                </td>
                <td>
                  <div className="ar-progress-cell">
                    <ProgressBar
                      value={frac}
                      size="sm"
                      tone={t.status === "finished" ? "success" : t.status === "running" ? "accent" : "neutral"}
                      label={`${t.name} progress`}
                    />
                    <span className="num faint">
                      {fmtInt(t.games_finished)}/{fmtInt(t.games_total)}
                    </span>
                  </div>
                </td>
                <td className="r">{t.config.participants.length}</td>
                <td>
                  {leader ? (
                    <span className="ar-leader">
                      <Crown size={13} aria-hidden="true" />
                      <span className="truncate">{leader.label}</span>
                      <span className="num faint">{leader.points}</span>
                    </span>
                  ) : (
                    <span className="faint">—</span>
                  )}
                </td>
                <td className="r faint">{fmtRelative(t.created_at, now)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
