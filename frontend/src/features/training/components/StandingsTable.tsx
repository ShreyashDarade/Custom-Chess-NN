import { Crown, Star } from "lucide-react";
import type { MemberSummary } from "@/api/types";
import { EmptyState, Panel, cx } from "@/components/ui";
import { fmtDec, fmtInt, fmtPct, shortId } from "@/lib/format";
import { ciExtent, standingsView } from "../transforms";
import { OriginBadge } from "./badges";

/** Current population ranked by tournament Elo with a shared-scale 95% CI bar. */
export function StandingsTable({
  members,
  selected,
  onSelect,
}: {
  members: MemberSummary[];
  selected: string | null;
  onSelect: (id: string) => void;
}) {
  const { ranked, evaluatedGeneration } = standingsView(members);
  const [lo, hi] = ciExtent(ranked);
  const span = hi - lo || 1;
  const pos = (v: number) => `${((v - lo) / span) * 100}%`;
  const subtitle =
    evaluatedGeneration === null
      ? "Current population · Elo with 95% confidence interval"
      : `Generation ${evaluatedGeneration} (last evaluated; the newest offspring have not played yet) · Elo with 95% CI`;
  return (
    <Panel title="Tournament standings" subtitle={subtitle} flush>
      {ranked.length === 0 ? (
        <EmptyState compact title="No members yet">
          Standings appear after the first round-robin tournament.
        </EmptyState>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <caption className="sr-only">Tournament standings</caption>
            <thead>
              <tr>
                <th scope="col" className="r">
                  #
                </th>
                <th scope="col">Member</th>
                <th scope="col">Origin</th>
                <th scope="col" className="r">
                  Elo
                </th>
                <th scope="col" className="tr-cicol">
                  95% CI
                </th>
                <th scope="col" className="r">
                  W / D / L
                </th>
                <th scope="col" className="r">
                  Fitness
                </th>
                <th scope="col" className="r">
                  Benchmark
                </th>
                <th scope="col" className="r">
                  Human top-1
                </th>
              </tr>
            </thead>
            <tbody>
              {ranked.map((m, i) => {
                const low = m.elo_ci_low || m.elo;
                const high = m.elo_ci_high || m.elo;
                return (
                  <tr
                    key={m.member_id}
                    className={cx("is-clickable", m.is_champion && "is-highlight", selected === m.member_id && "is-selected")}
                    onClick={() => onSelect(m.member_id)}
                  >
                    <td className="r faint">{i + 1}</td>
                    <td>
                      <button
                        type="button"
                        className="tr-linkbtn mono"
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelect(m.member_id);
                        }}
                        aria-label={`Member ${m.member_id}${m.is_champion ? ", champion" : ""}`}
                      >
                        {shortId(m.member_id, 12)}
                      </button>
                      {m.is_champion && <Crown size={13} className="tr-crown" aria-label="Champion" />}
                      {m.is_elite && !m.is_champion && <Star size={12} className="tr-elite" aria-label="Elite" />}
                      <span className="faint tr-small"> G{m.generation}</span>
                    </td>
                    <td>
                      <OriginBadge origin={m.origin} />
                    </td>
                    <td className="r">{fmtInt(m.elo)}</td>
                    <td className="tr-cicol">
                      <div
                        className="tr-ci"
                        role="img"
                        aria-label={`Elo ${fmtInt(m.elo)}, 95% CI ${fmtInt(low)} to ${fmtInt(high)}`}
                        title={`${fmtInt(low)} – ${fmtInt(high)}`}
                      >
                        <span className="tr-ci__range" style={{ left: pos(low), width: `calc(${pos(high)} - ${pos(low)})` }} />
                        <span className={cx("tr-ci__dot", m.is_champion && "is-champ")} style={{ left: pos(m.elo) }} />
                      </div>
                    </td>
                    <td className="r">
                      <span className="text-success">{m.wins}</span> / {m.draws} / <span className="text-danger">{m.losses}</span>
                    </td>
                    <td className="r">{fmtDec(m.fitness, 3)}</td>
                    <td className="r">{fmtPct(m.benchmark_score, 1)}</td>
                    <td className="r">{m.human_top1 ? fmtPct(m.human_top1, 1) : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}
