import { useId } from "react";
import type { ListModelsResponse, OpponentCatalog, SkillTier } from "@/api/types";
import { Field, Select, cx } from "@/components/ui";
import { fmtInt, fmtParams } from "@/lib/format";

export interface AiChoice {
  profile_id: string;
  personality: string;
  model_id: string;
  /** null = tier default */
  elo: number | null;
}

export function tierElo(t: SkillTier): number {
  return t.conditioning_elo || t.default_elo;
}

/** Skill-tier cards: Elo range, calibrated strength (± CI) and search budget. */
export function TierPicker({
  tiers,
  value,
  onChange,
  name,
}: {
  tiers: SkillTier[];
  value: string;
  onChange: (id: string) => void;
  name: string;
}) {
  return (
    <div className="pl-tiers" role="radiogroup" aria-label="Skill tier">
      {tiers.map((t) => {
        const checked = t.id === value;
        const calibrated = t.calibrated_elo > 0;
        return (
          <label key={t.id} className={cx("pl-tier", checked && "is-active")}>
            <input type="radio" name={name} value={t.id} checked={checked} onChange={() => onChange(t.id)} className="sr-only" />
            <span className="pl-tier__label">{t.label || t.id}</span>
            <span className="pl-tier__range num">
              {fmtInt(t.elo_min)}–{fmtInt(t.elo_max)}
            </span>
            <span className="pl-tier__cal">
              {calibrated ? (
                <>
                  Plays at <span className="num">{fmtInt(t.calibrated_elo)}</span>
                  <span className="faint num"> ±{fmtInt(t.calibrated_elo_ci)}</span>
                </>
              ) : (
                <span className="faint">Calibrating</span>
              )}
            </span>
            <span className="pl-tier__meta faint">
              {t.search_simulations > 0 ? `${t.search_simulations} sims` : "Pure policy"}
              {t.calibration_games > 0 && ` · ${t.calibration_games} games`}
            </span>
          </label>
        );
      })}
    </div>
  );
}

/** Personality radio list with descriptions. */
export function PersonalityPicker({
  catalog,
  value,
  onChange,
  name,
}: {
  catalog: OpponentCatalog;
  value: string;
  onChange: (id: string) => void;
  name: string;
}) {
  return (
    <div className="pl-personas" role="radiogroup" aria-label="Personality">
      {catalog.personalities.map((p) => {
        const checked = p.id === value;
        return (
          <label key={p.id} className={cx("pl-persona", checked && "is-active")}>
            <input type="radio" name={name} value={p.id} checked={checked} onChange={() => onChange(p.id)} className="sr-only" />
            <span className="pl-persona__label">{p.label || p.id}</span>
            {p.description && <span className="pl-persona__desc">{p.description}</span>}
          </label>
        );
      })}
    </div>
  );
}

export function ModelSelect({
  models,
  value,
  onChange,
  disabled,
}: {
  models: ListModelsResponse | undefined;
  value: string;
  onChange: (id: string) => void;
  disabled?: boolean;
}) {
  const id = useId();
  const def = models?.models.find((m) => m.model_id === models.default_model_id);
  return (
    <Field label="Model" htmlFor={id} hint="The network that decides the AI's moves.">
      <Select id={id} value={value} onChange={(e) => onChange(e.target.value)} disabled={disabled}>
        <option value="">Default{def ? ` (${def.display_name || def.model_id})` : ""}</option>
        {models?.models.map((m) => (
          <option key={m.model_id} value={m.model_id}>
            {m.display_name || m.model_id} · {m.architecture} {fmtParams(m.parameters)}
            {m.elo > 0 ? ` · ${Math.round(m.elo)} Elo` : ""}
          </option>
        ))}
      </Select>
    </Field>
  );
}

/** Elo override slider bounded by the tier range. */
export function EloField({
  tier,
  value,
  onChange,
}: {
  tier: SkillTier | undefined;
  value: number | null;
  onChange: (v: number | null) => void;
}) {
  const id = useId();
  if (!tier) return null;
  const def = tierElo(tier);
  const v = value ?? def;
  return (
    <Field
      label={
        <span className="row row--between">
          <span>Conditioning Elo</span>
          {value !== null && (
            <button type="button" className="pl-link-btn" onClick={() => onChange(null)}>
              Reset to {def}
            </button>
          )}
        </span>
      }
      htmlFor={id}
      hint={`The network imitates players rated around ${v}.`}
    >
      <div className="number-field number-field--slider">
        <input
          id={id}
          type="range"
          className="range"
          min={tier.elo_min}
          max={tier.elo_max}
          step={10}
          value={v}
          onChange={(e) => onChange(Number(e.target.value))}
          aria-valuetext={`${v} Elo`}
        />
        <span className="num pl-elo-val">{v}</span>
      </div>
    </Field>
  );
}
