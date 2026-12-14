import { Brain, Cpu, Timer } from "lucide-react";
import type { GameState } from "@/api/types";
import { Badge, EmptyState, Panel, WdlBar } from "@/components/ui";
import { fmtMs, fmtPct, humanize, shortId } from "@/lib/format";
import { insightColor, insightWhitePov } from "../gameLogic";

const SOURCE_LABEL: Record<string, string> = {
  policy: "Policy",
  "policy+search": "Policy + search",
  "policy+guard": "Policy + blunder check",
  "policy+search+guard": "Policy + search + blunder check",
  book: "Opening book",
};

/** The last AI decision: candidate moves with probabilities, search stats and the network's evaluation. */
export function AiInsightPanel({ game }: { game: GameState }) {
  const ai = game.last_ai;
  const hasAi = game.white.kind === "ai" || game.black.kind === "ai";
  if (!hasAi) return null;
  const aiColor = insightColor(game);
  const pov = ai ? insightWhitePov(ai, aiColor) : null;
  const searched = ai?.candidates.some((c) => c.visits > 0) ?? false;
  const maxP = ai ? Math.max(...ai.candidates.map((c) => c.probability), 0.0001) : 1;
  return (
    <Panel
      title={
        <>
          <Brain size={15} aria-hidden="true" /> AI insight
        </>
      }
      subtitle={ai ? `${humanize(aiColor)}'s last decision` : undefined}
      actions={ai && <Badge tone={ai.decision_source === "book" ? "brass" : "accent"}>{SOURCE_LABEL[ai.decision_source] ?? ai.decision_source}</Badge>}
    >
      {!ai ? (
        <EmptyState compact title="No AI move yet" icon={<Brain size={18} />}>
          The network's candidate moves appear here after its first move.
        </EmptyState>
      ) : (
        <div className="stack">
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
            <caption className="sr-only">Candidate moves considered by the AI</caption>
            <thead>
              <tr>
                <th scope="col">Move</th>
                <th scope="col">Probability</th>
                <th scope="col" className="r pl-prior" title="Raw human-policy prior">
                  Prior
                </th>
                {searched && (
                  <>
                    <th scope="col" className="r" title="Search visits">
                      Visits
                    </th>
                    <th scope="col" className="r" title="Search value (−1..1, AI's POV)">
                      Q
                    </th>
                  </>
                )}
              </tr>
            </thead>
            <tbody>
              {ai.candidates.map((c, i) => (
                <tr key={c.uci} className={i === 0 ? "is-selected" : undefined}>
                  <td className="mono">{c.san || c.uci}</td>
                  <td>
                    <div className="pl-prob">
                      <span className="pl-prob__bar" style={{ width: `${(c.probability / maxP) * 100}%` }} aria-hidden="true" />
                      <span className="pl-prob__val num">{fmtPct(c.probability, 1)}</span>
                    </div>
                  </td>
                  <td className="r faint pl-prior">{fmtPct(c.prior, 1)}</td>
                  {searched && (
                    <>
                      <td className="r">{c.visits}</td>
                      <td className="r">{c.q_value.toFixed(2)}</td>
                    </>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
          </div>
          <dl className="kv pl-insight-kv">
            <dt>
              <Timer size={13} aria-hidden="true" /> Human-like think time
            </dt>
            <dd>{fmtMs(ai.think_time_ms)}</dd>
            <dt>
              <Cpu size={13} aria-hidden="true" /> Inference
            </dt>
            <dd>{fmtMs(ai.inference_ms)}</dd>
            <dt>Model</dt>
            <dd className="mono" title={ai.model_id}>
              {shortId(ai.model_id, 18)}
            </dd>
          </dl>
        </div>
      )}
    </Panel>
  );
}
