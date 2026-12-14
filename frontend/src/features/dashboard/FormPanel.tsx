import type { PlayerStats } from "@/api/types";
import { Panel, cx } from "@/components/ui";
import { fmtPct } from "@/lib/format";
import { scoreFraction } from "./dashboardTransforms";

const FORM_TEXT = { win: "W", draw: "D", loss: "L" } as const;

function ColorScore({ label, games, score, color }: { label: string; games: number; score: number; color: "white" | "black" }) {
  const frac = scoreFraction(score, games);
  return (
    <div className="db-colorscore">
      <div className="db-colorscore__head">
        <span className="db-color">
          <span className={`db-color__dot db-color__dot--${color}`} aria-hidden="true" />
          {label}
        </span>
        <span className="num">
          <strong>{frac === null ? "—" : fmtPct(frac)}</strong> <span className="faint">· {games} games</span>
        </span>
      </div>
      <div
        className="db-meter"
        role="meter"
        aria-label={`Score as ${label}`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={frac === null ? 0 : Math.round(frac * 100)}
      >
        <span className="db-meter__fill" style={{ width: `${(frac ?? 0) * 100}%` }} />
        <span className="db-meter__mid" aria-hidden="true" />
      </div>
    </div>
  );
}

export function FormPanel({ stats }: { stats: PlayerStats }) {
  const form = stats.recent_form;
  return (
    <Panel title="Form" subtitle="Last 10 games, newest first">
      <div className="stack">
        {form.length === 0 ? (
          <p className="muted db-small">No finished games yet.</p>
        ) : (
          <ol className="db-form" aria-label="Recent results, newest first">
            {form.map((r, i) => (
              <li key={i} className={cx("db-form__chip", `db-form__chip--${r}`)} aria-label={r} title={r}>
                {FORM_TEXT[r]}
              </li>
            ))}
          </ol>
        )}
        <div className="db-wdl-line num">
          <span>
            <strong>{stats.wins}</strong> <span className="faint">wins</span>
          </span>
          <span>
            <strong>{stats.draws}</strong> <span className="faint">draws</span>
          </span>
          <span>
            <strong>{stats.losses}</strong> <span className="faint">losses</span>
          </span>
        </div>
        <hr className="divider" />
        <ColorScore label="As White" color="white" games={stats.as_white.games} score={stats.as_white.score} />
        <ColorScore label="As Black" color="black" games={stats.as_black.games} score={stats.as_black.score} />
      </div>
    </Panel>
  );
}
