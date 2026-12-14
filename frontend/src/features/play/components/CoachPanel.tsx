import { useId } from "react";
import type { UseQueryResult } from "@tanstack/react-query";
import { Lightbulb, Play } from "lucide-react";
import type { Color, MoveSuggestion, OpponentCatalog } from "@/api/types";
import { Badge, Button, EmptyState, ErrorState, Field, Panel, Select, Skeleton, Switch, WdlBar } from "@/components/ui";
import { fmtPct, humanize } from "@/lib/format";
import type { CoachSettings } from "../coach";
import { insightWhitePov } from "../gameLogic";

const SOURCE_LABEL: Record<string, string> = {
  policy: "Policy",
  "policy+search": "Policy + search",
  "policy+guard": "Policy + blunder check",
  "policy+search+guard": "Policy + search + blunder check",
};

/**
 * Two-player coach: for the side to move, the move the chosen skill tier's neural move selector would play
 * (same tier policy, personality and blunder check as an AI opponent), its alternatives and its evaluation.
 */
export function CoachPanel({
  coach,
  onCoachChange,
  catalog,
  suggestion,
  sideToMove,
  canPlay,
  onPlay,
  idle,
}: {
  coach: CoachSettings;
  onCoachChange: (patch: Partial<CoachSettings>) => void;
  catalog: OpponentCatalog | undefined;
  suggestion: UseQueryResult<MoveSuggestion>;
  sideToMove: Color;
  canPlay: boolean;
  onPlay: (uci: string) => void;
  /** Why no suggestion is requested right now (game over, browsing history, ML offline), if any. */
  idle: string | null;
}) {
  const tierId = useId();
  const personaId = useId();
  const s = suggestion.data;
  const pov = s ? insightWhitePov(s.insight, sideToMove) : null;
  const maxP = s ? Math.max(...s.insight.candidates.map((c) => c.probability), 0.0001) : 1;
  const tier = catalog?.tiers.find((t) => t.id === coach.profile_id);

  return (
    <Panel
      title={
        <>
          <Lightbulb size={15} aria-hidden="true" /> AI coach
        </>
      }
      subtitle={tier ? `${tier.label} · ${tier.elo_min}–${tier.elo_max}` : "Suggests a move for every position"}
      actions={
        s && coach.enabled && !idle ? (
          <Badge tone="accent">{SOURCE_LABEL[s.insight.decision_source] ?? s.insight.decision_source}</Badge>
        ) : undefined
      }
    >
      <div className="stack">
        <Switch
          checked={coach.enabled}
          onChange={(v) => onCoachChange({ enabled: v })}
          label="Suggest a move every turn"
          description="Arrows show the coach's move and its closest alternatives."
        />
        {catalog && (
          <div className="grid-2">
            <Field label="Coach strength" htmlFor={tierId}>
              <Select id={tierId} value={coach.profile_id} onChange={(e) => onCoachChange({ profile_id: e.target.value, elo: null })}>
                {catalog.tiers.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.label}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Style" htmlFor={personaId}>
              <Select id={personaId} value={coach.personality} onChange={(e) => onCoachChange({ personality: e.target.value })}>
                <option value="">Default</option>
                {catalog.personalities.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </Select>
            </Field>
          </div>
        )}

        {!coach.enabled ? null : idle ? (
          <p className="faint pl-coach__idle">{idle}</p>
        ) : suggestion.isPending ? (
          <div className="stack" aria-busy="true">
            <Skeleton height={44} />
            <Skeleton height={96} />
          </div>
        ) : suggestion.isError ? (
          <ErrorState compact error={suggestion.error} title="No suggestion" onRetry={() => suggestion.refetch()} />
        ) : !s ? (
          <EmptyState compact title="No suggestion yet" icon={<Lightbulb size={18} />}>
            A suggestion appears once it is a player's turn.
          </EmptyState>
        ) : (
          <>
            <div className="pl-coach__move">
              <div className="stack stack--sm" style={{ gap: 2 }}>
                <span className="section-label">Suggested for {humanize(sideToMove)}</span>
                <span className="pl-coach__san mono">{s.san}</span>
              </div>
              <Button size="sm" variant="primary" icon={<Play size={14} />} onClick={() => onPlay(s.uci)} disabled={!canPlay}>
                Play it
              </Button>
            </div>
            {pov && (
              <div className="pl-wdl">
                <div className="row row--between pl-wdl__labels">
                  <span>White {fmtPct(pov.win)}</span>
                  <span>Draw {fmtPct(pov.draw)}</span>
                  <span>Black {fmtPct(pov.loss)}</span>
                </div>
                <WdlBar win={pov.win} draw={pov.draw} loss={pov.loss} size="md" />
              </div>
            )}
            <div className="pl-cands-wrap">
              <table className="table table--compact pl-cands">
                <caption className="sr-only">Moves the coach considered</caption>
                <thead>
                  <tr>
                    <th scope="col">Move</th>
                    <th scope="col">Probability</th>
                    <th scope="col" className="r" />
                  </tr>
                </thead>
                <tbody>
                  {s.insight.candidates.map((c) => (
                    <tr key={c.uci} className={c.uci === s.uci ? "is-selected" : undefined}>
                      <td className="mono">{c.san || c.uci}</td>
                      <td>
                        <div className="pl-prob">
                          <span className="pl-prob__bar" style={{ width: `${(c.probability / maxP) * 100}%` }} aria-hidden="true" />
                          <span className="pl-prob__val num">{fmtPct(c.probability, 1)}</span>
                        </div>
                      </td>
                      <td className="r">
                        <Button size="sm" variant="ghost" onClick={() => onPlay(c.uci)} disabled={!canPlay} aria-label={`Play ${c.san || c.uci}`}>
                          Play
                        </Button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
    </Panel>
  );
}
