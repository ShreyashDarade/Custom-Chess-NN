import { useId, useMemo, useState, type FormEvent } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router";
import { Layers, Plus, Sparkles, Trash2, Users, X } from "lucide-react";
import { arenaApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import type { ListModelsResponse, OpponentCatalog } from "@/api/types";
import { Button, Field, IconButton, Input, NumberField, Select, Switch, cx } from "@/components/ui";
import { fmtInt } from "@/lib/format";
import {
  MAX_PARTICIPANTS,
  autoLabel,
  draftLabel,
  hasErrors,
  toConfig,
  totalGames,
  validateForm,
  type FormDraft,
  type LabelContext,
  type ParticipantDraft,
} from "./arenaTransforms";

type DraftFields = Omit<ParticipantDraft, "key" | "label" | "labelEdited">;

function blank(profile_id: string, personality = ""): DraftFields {
  return { profile_id, personality, model_id: "", elo: "" };
}

export function TournamentForm({
  catalog,
  models,
  formId,
  onCancel,
  onPendingChange,
}: {
  catalog: OpponentCatalog;
  models: ListModelsResponse | undefined;
  formId: string;
  onCancel: () => void;
  onPendingChange?: (pending: boolean) => void;
}) {
  const navigate = useNavigate();
  const qc = useQueryClient();
  const baseId = useId();
  const tiers = catalog.tiers;
  const ctx: LabelContext = useMemo(
    () => ({ tiers: catalog.tiers, personalities: catalog.personalities, models: models?.models ?? [] }),
    [catalog, models],
  );

  const [nextKey, setNextKey] = useState(3);
  const [form, setForm] = useState<FormDraft>(() => ({
    name: "",
    participants: tiers.slice(0, 2).map((t, i) => ({ key: i + 1, label: "", labelEdited: false, ...blank(t.id) })),
    games_per_pair: 2,
    max_concurrency: 8,
    opening_variety: true,
    max_plies: 300,
  }));
  const [submitted, setSubmitted] = useState(false);
  const [presetTier, setPresetTier] = useState(tiers[Math.min(2, tiers.length - 1)]?.id ?? "");

  const errors = validateForm(form, ctx);
  const showErr = submitted;

  const create = useMutation({
    mutationFn: () => arenaApi.create(toConfig(form, ctx)),
    meta: { errorTitle: "Couldn't start the tournament" },
    onMutate: () => onPendingChange?.(true),
    onSettled: () => onPendingChange?.(false),
    onSuccess: (t) => {
      qc.setQueryData(qk.tournament(t.id), t);
      qc.invalidateQueries({ queryKey: qk.tournaments });
      navigate(`/arena/${t.id}`);
    },
  });

  const addDrafts = (fields: DraftFields[], replace = false) => {
    const base = replace ? [] : form.participants;
    const room = MAX_PARTICIPANTS - base.length;
    const added = fields.slice(0, Math.max(0, room)).map((f, i) => ({
      key: nextKey + i,
      label: "",
      labelEdited: false,
      ...f,
    }));
    setNextKey(nextKey + added.length);
    setForm({ ...form, participants: [...base, ...added] });
  };

  const update = (key: number, patch: Partial<ParticipantDraft>) =>
    setForm({ ...form, participants: form.participants.map((p) => (p.key === key ? { ...p, ...patch } : p)) });

  const remove = (key: number) => setForm({ ...form, participants: form.participants.filter((p) => p.key !== key) });

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    setSubmitted(true);
    if (hasErrors(errors)) return;
    create.mutate();
  };

  const n = form.participants.length;
  const tierById = (id: string) => tiers.find((t) => t.id === id);

  return (
    <form id={formId} onSubmit={onSubmit} className="stack ar-form" noValidate>
      <div className="ar-form__top">
        <Field label="Name" htmlFor={`${baseId}-name`} error={showErr ? errors.name : undefined} className="ar-form__name">
          <Input
            id={`${baseId}-name`}
            value={form.name}
            placeholder="e.g. Tier ladder, December"
            maxLength={80}
            onChange={(e) => setForm({ ...form, name: e.target.value })}
            autoFocus
          />
        </Field>
        <div className="ar-form__grid">
          <div>
            <NumberField
              label="Games per pair"
              value={form.games_per_pair}
              min={2}
              max={100}
              step={2}
              onChange={(v) => setForm({ ...form, games_per_pair: Math.round(v) })}
              hint={showErr && errors.games_per_pair ? undefined : "Even, colours balanced"}
            />
            {showErr && errors.games_per_pair && <p className="field__error">{errors.games_per_pair}</p>}
          </div>
          <div>
            <NumberField
              label="Concurrent games"
              value={form.max_concurrency}
              min={1}
              max={64}
              onChange={(v) => setForm({ ...form, max_concurrency: Math.round(v) })}
            />
            {showErr && errors.max_concurrency && <p className="field__error">{errors.max_concurrency}</p>}
          </div>
          <div>
            <NumberField
              label="Max plies"
              value={form.max_plies}
              min={20}
              max={1000}
              step={10}
              onChange={(v) => setForm({ ...form, max_plies: Math.round(v) })}
              hint="Then adjudicated as a draw"
            />
            {showErr && errors.max_plies && <p className="field__error">{errors.max_plies}</p>}
          </div>
        </div>
        <Switch
          checked={form.opening_variety}
          onChange={(v) => setForm({ ...form, opening_variety: v })}
          label="Opening variety"
          description="Start pairs from a suite of book openings instead of the initial position."
        />
      </div>

      <section className="ar-parts" aria-labelledby={`${baseId}-parts`}>
        <div className="ar-parts__head">
          <h3 id={`${baseId}-parts`} className="ar-parts__title">
            Participants <span className="num faint">{n}/{MAX_PARTICIPANTS}</span>
          </h3>
          <div className="ar-parts__presets">
            <Button size="sm" icon={<Plus size={14} />} disabled={n >= MAX_PARTICIPANTS} onClick={() => addDrafts([blank(tiers[0]?.id ?? "")])}>
              Add
            </Button>
            <Button size="sm" icon={<Layers size={14} />} onClick={() => addDrafts(tiers.map((t) => blank(t.id)), true)} title="One participant per skill tier">
              All tiers
            </Button>
            <span className="ar-preset-group">
              <label className="sr-only" htmlFor={`${baseId}-preset-tier`}>
                Tier for personality preset
              </label>
              <Select
                id={`${baseId}-preset-tier`}
                className="ar-preset-select"
                value={presetTier}
                onChange={(e) => setPresetTier(e.target.value)}
              >
                {tiers.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.label}
                  </option>
                ))}
              </Select>
              <Button
                size="sm"
                icon={<Sparkles size={14} />}
                disabled={!presetTier || catalog.personalities.length === 0}
                onClick={() => addDrafts(catalog.personalities.map((p) => blank(presetTier, p.id)), true)}
                title="Every personality at the chosen tier"
              >
                All personalities
              </Button>
            </span>
            <Button size="sm" variant="ghost" icon={<X size={14} />} disabled={n === 0} onClick={() => setForm({ ...form, participants: [] })}>
              Clear
            </Button>
          </div>
        </div>
        {showErr && errors.participants && (
          <p className="field__error" role="alert">
            {errors.participants}
          </p>
        )}

        {n === 0 ? (
          <div className="ar-parts__empty">
            <Users size={16} aria-hidden="true" /> No participants. Add some or use a preset.
          </div>
        ) : (
          <ol className="ar-rows">
            {form.participants.map((p, i) => {
              const rowErr = showErr ? errors.rows[p.key] : undefined;
              const tier = tierById(p.profile_id);
              const pers = catalog.personalities.find((x) => x.id === p.personality);
              const rid = `${baseId}-row-${p.key}`;
              return (
                <li key={p.key} className={cx("ar-row", rowErr && "has-error")}>
                  <span className="ar-row__idx num" aria-hidden="true">
                    {i + 1}
                  </span>
                  <div className="ar-row__fields">
                    <Field label="Label" htmlFor={`${rid}-label`} className="ar-row__label">
                      <Input
                        id={`${rid}-label`}
                        value={draftLabel(p, ctx)}
                        maxLength={60}
                        onChange={(e) => update(p.key, { label: e.target.value, labelEdited: true })}
                      />
                    </Field>
                    <Field label="Tier" htmlFor={`${rid}-tier`}>
                      <Select id={`${rid}-tier`} value={p.profile_id} onChange={(e) => update(p.key, { profile_id: e.target.value })}>
                        {!p.profile_id && <option value="">Choose tier</option>}
                        {tiers.map((t) => (
                          <option key={t.id} value={t.id}>
                            {t.label} ({t.elo_min}–{t.elo_max})
                          </option>
                        ))}
                      </Select>
                    </Field>
                    <Field label="Personality" htmlFor={`${rid}-pers`}>
                      <Select id={`${rid}-pers`} value={p.personality} onChange={(e) => update(p.key, { personality: e.target.value })}>
                        <option value="">Balanced (default)</option>
                        {catalog.personalities.map((x) => (
                          <option key={x.id} value={x.id} title={x.description}>
                            {x.label}
                          </option>
                        ))}
                      </Select>
                    </Field>
                    <Field label="Model" htmlFor={`${rid}-model`}>
                      <Select id={`${rid}-model`} value={p.model_id} onChange={(e) => update(p.key, { model_id: e.target.value })}>
                        <option value="">Default model</option>
                        {(models?.models ?? []).map((m) => (
                          <option key={m.model_id} value={m.model_id}>
                            {m.display_name || m.model_id}
                          </option>
                        ))}
                      </Select>
                    </Field>
                    <Field label="Elo" htmlFor={`${rid}-elo`} className="ar-row__elo">
                      <Input
                        id={`${rid}-elo`}
                        inputMode="numeric"
                        className="num"
                        placeholder={tier ? String(tier.conditioning_elo || tier.default_elo) : "auto"}
                        value={p.elo}
                        onChange={(e) => update(p.key, { elo: e.target.value.replace(/[^\d]/g, "").slice(0, 4) })}
                      />
                    </Field>
                  </div>
                  <IconButton
                    label={`Remove ${draftLabel(p, ctx) || `participant ${i + 1}`}`}
                    icon={<Trash2 size={15} />}
                    onClick={() => remove(p.key)}
                    className="ar-row__remove"
                  />
                  {(rowErr || pers || p.labelEdited) && (
                    <div className="ar-row__foot">
                      {rowErr ? (
                        <span className="field__error" role="alert">
                          {rowErr}
                        </span>
                      ) : (
                        pers && <span className="faint">{pers.description}</span>
                      )}
                      {p.labelEdited && (
                        <button
                          type="button"
                          className="ar-linkbtn"
                          onClick={() => update(p.key, { labelEdited: false, label: "" })}
                          title={`Reset to “${autoLabel(p, ctx)}”`}
                        >
                          Reset label
                        </button>
                      )}
                    </div>
                  )}
                </li>
              );
            })}
          </ol>
        )}
      </section>

      <p className="ar-form__summary muted">
        {n} participants · {fmtInt(totalGames(n, form.games_per_pair))} games in total · up to {form.max_concurrency} at once
      </p>
      <div className="ar-form__actions">
        <Button variant="ghost" onClick={onCancel}>
          Cancel
        </Button>
        <Button type="submit" variant="primary" loading={create.isPending}>
          Start tournament
        </Button>
      </div>
    </form>
  );
}
