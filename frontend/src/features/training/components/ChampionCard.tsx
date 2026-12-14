import { Crown } from "lucide-react";
import type { MemberSummary, RunStatus } from "@/api/types";
import { EmptyState, Panel } from "@/components/ui";
import { fmtDec, fmtInt, fmtPct, shortId } from "@/lib/format";
import { OriginBadge } from "./badges";

export function ChampionCard({
  status,
  members,
  history,
  onSelect,
}: {
  status: RunStatus;
  members: MemberSummary[];
  history: string[];
  onSelect: (id: string) => void;
}) {
  const byId = new Map(members.map((m) => [m.member_id, m]));
  const champ = byId.get(status.champion_id) ?? members.find((m) => m.is_champion) ?? null;
  const order = [...history].reverse();
  return (
    <Panel
      className="tr-champion"
      title={
        <>
          <Crown size={15} className="tr-crown" aria-hidden="true" /> Champion
        </>
      }
      subtitle="Promoted only after winning gating without benchmark regression"
    >
      {!champ && !status.champion_id ? (
        <EmptyState compact title="No champion yet">
          The seed model is the incumbent until a challenger passes gating.
        </EmptyState>
      ) : (
        <div className="stack">
          <div className="tr-champion__hero">
            <div>
              <div className="tr-champion__elo num">{fmtInt(champ?.elo || status.champion_elo)}</div>
              <div className="faint tr-small">
                Elo
                {champ && champ.elo_ci_high > champ.elo_ci_low
                  ? ` ± ${fmtInt((champ.elo_ci_high - champ.elo_ci_low) / 2)}`
                  : ""}
              </div>
            </div>
            <div className="tr-champion__id">
              <button type="button" className="tr-linkbtn mono" onClick={() => onSelect(champ?.member_id ?? status.champion_id)}>
                {shortId(champ?.member_id ?? status.champion_id, 16)}
              </button>
              {champ && (
                <div className="row row--wrap">
                  <span className="faint tr-small">Gen {champ.generation}</span>
                  <OriginBadge origin={champ.origin} />
                </div>
              )}
            </div>
          </div>
          {champ && (
            <dl className="kv">
              <dt>Benchmark score</dt>
              <dd>{fmtPct(champ.benchmark_score, 1)}</dd>
              <dt>Fitness</dt>
              <dd>{fmtDec(champ.fitness, 3)}</dd>
              <dt>Human top-1</dt>
              <dd>{champ.human_top1 ? fmtPct(champ.human_top1, 1) : "—"}</dd>
              <dt>Human similarity</dt>
              <dd>{champ.human_similarity ? fmtPct(champ.human_similarity, 1) : "—"}</dd>
              <dt>W / D / L</dt>
              <dd>
                {champ.wins} / {champ.draws} / {champ.losses}
              </dd>
            </dl>
          )}
          <div>
            <p className="section-label" style={{ marginBottom: 6 }}>
              Champion history · {history.length}
            </p>
            {order.length === 0 ? (
              <p className="faint tr-small">No promotions recorded yet.</p>
            ) : (
              <ol className="tr-champhist">
                {order.map((id, i) => {
                  const m = byId.get(id);
                  return (
                    <li key={`${id}-${i}`}>
                      <span className="tr-champhist__n num">#{order.length - i}</span>
                      <button type="button" className="tr-linkbtn mono" onClick={() => onSelect(id)}>
                        {shortId(id, 12)}
                      </button>
                      <span className="faint tr-small">{m ? `G${m.generation}` : ""}</span>
                      <span className="num tr-champhist__elo">{m ? fmtInt(m.elo) : "—"}</span>
                    </li>
                  );
                })}
              </ol>
            )}
          </div>
        </div>
      )}
    </Panel>
  );
}
