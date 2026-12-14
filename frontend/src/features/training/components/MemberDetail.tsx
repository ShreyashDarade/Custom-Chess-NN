import { Crown, Star, X } from "lucide-react";
import type { MemberSummary, MutationEvent } from "@/api/types";
import { Badge, IconButton, Panel } from "@/components/ui";
import { fmtDateTime, fmtDec, fmtInt, fmtPct, humanize, shortId } from "@/lib/format";
import { OriginBadge } from "./badges";

const HP_LABELS: [keyof NonNullable<MemberSummary["hyperparams"]>, string, (v: number) => string][] = [
  ["learning_rate", "Learning rate", (v) => v.toExponential(2)],
  ["weight_decay", "Weight decay", (v) => v.toExponential(2)],
  ["temperature", "Temperature", (v) => fmtDec(v, 2)],
  ["dirichlet_alpha", "Dirichlet α", (v) => fmtDec(v, 2)],
  ["exploration_fraction", "Exploration fraction", (v) => fmtDec(v, 2)],
  ["human_loss_weight", "Human loss weight", (v) => fmtDec(v, 2)],
  ["kl_anchor_weight", "KL anchor weight", (v) => fmtDec(v, 2)],
  ["value_loss_weight", "Value loss weight", (v) => fmtDec(v, 2)],
  ["search_simulations", "Search simulations", (v) => fmtInt(v)],
  ["batch_size", "Batch size", (v) => fmtInt(v)],
];

export function MemberDetail({
  member,
  mutations,
  onSelect,
  onClose,
}: {
  member: MemberSummary;
  mutations: MutationEvent[];
  onSelect: (id: string) => void;
  onClose?: () => void;
}) {
  const m = member;
  const own = mutations.filter((x) => x.member_id === m.member_id);
  const hp = m.hyperparams;
  return (
    <Panel
      title={<span className="mono">{shortId(m.member_id, 18)}</span>}
      subtitle={`Generation ${m.generation} · created ${fmtDateTime(m.created_at_ms)}`}
      actions={onClose && <IconButton size="sm" label="Close member details" icon={<X size={14} />} onClick={onClose} />}
    >
      <div className="stack">
        <div className="row row--wrap">
          <OriginBadge origin={m.origin} />
          {m.is_champion && (
            <Badge tone="brass">
              <Crown size={11} /> Champion
            </Badge>
          )}
          {m.is_elite && (
            <Badge tone="accent">
              <Star size={11} /> Elite
            </Badge>
          )}
          <Badge tone={m.alive ? "success" : "neutral"}>{m.alive ? "In population" : "Retired"}</Badge>
        </div>
        <dl className="kv">
          <dt>Elo (95% CI)</dt>
          <dd>
            {fmtInt(m.elo)} <span className="faint">({fmtInt(m.elo_ci_low)}–{fmtInt(m.elo_ci_high)})</span>
          </dd>
          <dt>Fitness</dt>
          <dd>{fmtDec(m.fitness, 3)}</dd>
          <dt>W / D / L</dt>
          <dd>
            {m.wins} / {m.draws} / {m.losses}
          </dd>
          <dt>Benchmark score</dt>
          <dd>{fmtPct(m.benchmark_score, 1)}</dd>
          <dt>ACPL</dt>
          <dd>{m.acpl ? fmtDec(m.acpl, 1) : "—"}</dd>
          <dt>Blunder rate</dt>
          <dd>{m.blunder_rate ? fmtPct(m.blunder_rate, 1) : "—"}</dd>
          <dt>Tactical accuracy</dt>
          <dd>{m.tactical_accuracy ? fmtPct(m.tactical_accuracy, 1) : "—"}</dd>
          <dt>Human top-1</dt>
          <dd>{m.human_top1 ? fmtPct(m.human_top1, 1) : "—"}</dd>
          <dt>Human similarity</dt>
          <dd>{m.human_similarity ? fmtPct(m.human_similarity, 1) : "—"}</dd>
          <dt>Train loss</dt>
          <dd>{m.train_loss ? fmtDec(m.train_loss, 3) : "—"}</dd>
        </dl>
        <div>
          <p className="section-label" style={{ marginBottom: 6 }}>
            Parents
          </p>
          {m.parent_ids.length === 0 ? (
            <p className="faint tr-small">None (seeded from the base model)</p>
          ) : (
            <div className="row row--wrap">
              {m.parent_ids.map((p) => (
                <button key={p} type="button" className="chip mono" onClick={() => onSelect(p)}>
                  {shortId(p, 12)}
                </button>
              ))}
            </div>
          )}
        </div>
        {hp && (
          <div>
            <p className="section-label" style={{ marginBottom: 6 }}>
              Hyperparameters
            </p>
            <dl className="kv">
              {HP_LABELS.map(([k, label, f]) => (
                <div key={k} style={{ display: "contents" }}>
                  <dt>{label}</dt>
                  <dd>{f(hp[k])}</dd>
                </div>
              ))}
            </dl>
          </div>
        )}
        {(m.mutations.length > 0 || own.length > 0) && (
          <div>
            <p className="section-label" style={{ marginBottom: 6 }}>
              Mutations
            </p>
            <ul className="tr-mutlist">
              {own.map((x, i) => (
                <li key={`e${i}`}>
                  <Badge>{humanize(x.kind)}</Badge> <span>{x.detail}</span>
                  {x.magnitude ? <span className="faint num"> ({fmtDec(x.magnitude, 3)})</span> : null}
                </li>
              ))}
              {own.length === 0 && m.mutations.map((d, i) => <li key={`m${i}`}>{d}</li>)}
            </ul>
          </div>
        )}
        {m.checkpoint_path && (
          <p className="faint tr-small mono truncate" title={m.checkpoint_path}>
            {m.checkpoint_path}
          </p>
        )}
      </div>
    </Panel>
  );
}
