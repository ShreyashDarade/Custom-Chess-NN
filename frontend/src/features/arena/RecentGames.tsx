import { Link } from "react-router";
import { Microscope } from "lucide-react";
import type { CrosstableEntry, Tournament } from "@/api/types";

function ResultCell({ r }: { r: CrosstableEntry["result"] }) {
  const text = r === "1/2-1/2" ? "½–½" : r === "1-0" ? "1–0" : "0–1";
  return <span className="ar-result num">{text}</span>;
}

export function RecentGames({ tournament, limit = 12 }: { tournament: Tournament; limit?: number }) {
  const entries = [...(tournament.crosstable ?? [])].reverse().slice(0, limit);
  const name = (i: number) => tournament.config.participants[i]?.label ?? `#${i + 1}`;
  return (
    <div className="table-wrap">
      <table className="table table--compact">
        <thead>
          <tr>
            <th>White</th>
            <th className="c">Result</th>
            <th>Black</th>
            <th className="r">Plies</th>
            <th>Opening</th>
            <th className="r">
              <span className="sr-only">Actions</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {entries.map((e) => (
            <tr key={e.game_id}>
              <td className="ar-game-side">
                <span className="truncate">{name(e.white)}</span>
              </td>
              <td className="c">
                <ResultCell r={e.result} />
              </td>
              <td className="ar-game-side">
                <span className="truncate">{name(e.black)}</span>
              </td>
              <td className="r">{e.plies}</td>
              <td className="ar-opening">
                <span className="truncate faint">{e.opening ?? "—"}</span>
              </td>
              <td className="r">
                <span className="ar-actions">
                  <Link to={`/games/${e.game_id}`}>Replay</Link>
                  <Link to={`/analysis/${e.game_id}`} aria-label="Analyse game" title="Analyse game">
                    <Microscope size={14} aria-hidden="true" />
                  </Link>
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
