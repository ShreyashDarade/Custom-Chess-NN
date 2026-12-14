import type { Standing } from "@/api/types";
import { fmtPct, fmtSigned } from "@/lib/format";
import { axisPct, ciAxisBounds, sortStandings } from "./arenaTransforms";

function CiBar({ s, bounds }: { s: Standing; bounds: [number, number] }) {
  const ci = Math.abs(s.elo_ci || 0);
  const lo = axisPct(s.elo - ci, bounds);
  const hi = axisPct(s.elo + ci, bounds);
  const mid = axisPct(s.elo, bounds);
  const zero = axisPct(0, bounds);
  return (
    <div
      className="ar-ci"
      role="img"
      aria-label={`Elo ${fmtSigned(s.elo)}, 95% interval ${fmtSigned(s.elo - ci)} to ${fmtSigned(s.elo + ci)}`}
      title={`${fmtSigned(s.elo - ci)} … ${fmtSigned(s.elo + ci)}`}
    >
      <span className="ar-ci__zero" style={{ left: `${zero}%` }} />
      {s.played > 0 && (
        <>
          <span className="ar-ci__range" style={{ left: `${lo}%`, width: `${Math.max(0.5, hi - lo)}%` }} />
          <span className="ar-ci__dot" style={{ left: `${mid}%` }} />
        </>
      )}
    </div>
  );
}

export function StandingsTable({ standings }: { standings: Standing[] }) {
  const rows = sortStandings(standings);
  const bounds = ciAxisBounds(rows.filter((r) => r.played > 0));
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th className="r">#</th>
            <th>Participant</th>
            <th className="r">Pl</th>
            <th className="r">W</th>
            <th className="r">D</th>
            <th className="r">L</th>
            <th className="r">Pts</th>
            <th className="r">Score</th>
            <th className="r">Elo ± 95% CI</th>
            <th style={{ minWidth: 160 }}>
              <span className="ar-ci-head">
                <span className="num">{fmtSigned(bounds[0])}</span>
                <span className="num">{fmtSigned(bounds[1])}</span>
              </span>
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((s, i) => (
            <tr key={s.participant} className={i === 0 && s.played > 0 ? "is-highlight" : undefined}>
              <td className="r faint">{i + 1}</td>
              <td className="ar-standing-name">
                <span className="truncate">{s.label}</span>
              </td>
              <td className="r">{s.played}</td>
              <td className="r">{s.wins}</td>
              <td className="r">{s.draws}</td>
              <td className="r">{s.losses}</td>
              <td className="r">
                <strong>{s.points}</strong>
              </td>
              <td className="r">{s.played > 0 ? fmtPct(s.score, 1) : "—"}</td>
              <td className="r">
                {s.played > 0 ? (
                  <>
                    {fmtSigned(s.elo)} <span className="faint">± {Math.round(Math.abs(s.elo_ci))}</span>
                  </>
                ) : (
                  "—"
                )}
              </td>
              <td>
                <CiBar s={s} bounds={bounds} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
