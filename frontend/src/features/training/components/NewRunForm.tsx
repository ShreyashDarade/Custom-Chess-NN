import { useMemo, useState, type FormEvent, type ReactNode } from "react";
import { useNavigate } from "react-router";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Play, RotateCcw } from "lucide-react";
import { catalogApi, trainingApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import type { EvolutionConfig, FitnessWeights } from "@/api/types";
import { Button, Field, Input, NumberField, Segmented, Select, Switch, useToast } from "@/components/ui";
import { fmtParams, humanize } from "@/lib/format";
import { FITNESS_KEYS, normaliseConfig, validateConfig, weightShares, type ConfigErrors } from "../transforms";

type Cfg = EvolutionConfig & { fitness_weights: FitnessWeights };
type NumKey = {
  [K in keyof EvolutionConfig]: EvolutionConfig[K] extends number ? K : never;
}[keyof EvolutionConfig];

const ARCHITECTURES = ["transformer", "resnet", "hybrid"];
const DEVICES = ["auto", "cpu", "mps", "cuda"] as const;

const WEIGHT_HELP: Record<keyof FitnessWeights, string> = {
  tournament_elo: "Population round-robin Elo",
  benchmark_score: "Score vs the fixed benchmark pool",
  win_rate: "Raw win rate",
  draw_rate: "Draw rate",
  acpl: "Average centipawn loss (lower is better)",
  blunder_rate: "Blunders per move (lower is better)",
  tactical_accuracy: "Puzzle-set accuracy",
  human_top1: "Held-out human move prediction",
  human_similarity: "1 − JS divergence vs human reference",
  consistency: "Low variance across opponents",
};

function Section({ title, description, children }: { title: string; description: string; children: ReactNode }) {
  return (
    <fieldset className="tr-section">
      <legend className="tr-section__title">{title}</legend>
      <p className="tr-section__desc">{description}</p>
      <div className="form-grid">{children}</div>
    </fieldset>
  );
}

export function NewRunForm({ defaults, disabled }: { defaults: EvolutionConfig; disabled: boolean }) {
  const initial = useMemo(() => normaliseConfig(defaults), [defaults]);
  const [cfg, setCfg] = useState<Cfg>(initial);
  const [touched, setTouched] = useState(false);
  const navigate = useNavigate();
  const qc = useQueryClient();
  const toast = useToast();
  const models = useQuery({ queryKey: qk.models, queryFn: catalogApi.models, meta: { silent: true } });

  const errors: ConfigErrors = validateConfig(cfg);
  const hasErrors = Object.keys(errors).length > 0;
  const shares = weightShares(cfg.fitness_weights);

  const start = useMutation({
    mutationFn: (c: Cfg) => trainingApi.startRun(c),
    meta: { errorTitle: "Couldn't start the run" },
    onSuccess: (st) => {
      qc.invalidateQueries({ queryKey: qk.runs });
      toast.success("Evolution run started", st.name || st.run_id);
      navigate(`/training/runs/${encodeURIComponent(st.run_id)}`);
    },
  });

  const set = <K extends keyof Cfg>(k: K, v: Cfg[K]) => setCfg((c) => ({ ...c, [k]: v }));
  const setW = (k: keyof FitnessWeights, v: number) =>
    setCfg((c) => ({ ...c, fitness_weights: { ...c.fitness_weights, [k]: v } }));

  const err = (k: keyof ConfigErrors, hint?: ReactNode): ReactNode =>
    touched && errors[k] ? <span className="text-danger">{errors[k]}</span> : hint;

  const num = (k: NumKey, label: string, opts: { min?: number; max?: number; step?: number; hint?: ReactNode; slider?: boolean; suffix?: string } = {}) => (
    <NumberField
      label={label}
      value={cfg[k]}
      onChange={(v) => set(k, v)}
      min={opts.min}
      max={opts.max}
      step={opts.step}
      slider={opts.slider}
      suffix={opts.suffix}
      hint={err(k, opts.hint)}
    />
  );

  const submit = (e: FormEvent) => {
    e.preventDefault();
    setTouched(true);
    if (hasErrors || disabled) return;
    start.mutate({ ...cfg, run_name: cfg.run_name.trim() });
  };

  const seedModels = models.data?.models ?? [];

  return (
    <form className="tr-form" onSubmit={submit} noValidate>
      <Section title="Population & budget" description="How many networks compete and how many games each generation spends.">
        <Field label="Run name" htmlFor="run-name" hint="Optional; shown in the runs list">
          <Input
            id="run-name"
            value={cfg.run_name}
            placeholder="e.g. compact-transformer-v3"
            maxLength={80}
            onChange={(e) => set("run_name", e.target.value)}
          />
        </Field>
        {num("population_size", "Population size", { min: 2, max: 64, hint: "Networks alive per generation" })}
        {num("generations", "Generations", { min: 0, max: 1000, hint: "0 = until plateau" })}
        {num("patience", "Patience", { min: 0, max: 100, hint: "Generations without significant gain before stopping" })}
        {num("tournament_games", "Tournament games", { min: 0, hint: "Round-robin budget per generation" })}
        {num("selfplay_games_per_member", "Self-play games / member", { min: 0 })}
        {num("benchmark_games", "Benchmark games", { min: 0, hint: "Per candidate vs the fixed pool" })}
      </Section>

      <Section title="Selection & variation" description="Elitism, parent selection and the mutation operators.">
        {num("elite_count", "Elite count", { min: 0, max: Math.max(0, cfg.population_size - 1), hint: "Copied unchanged" })}
        {num("tournament_size", "Tournament size (k)", { min: 1, max: cfg.population_size, hint: "Parent selection pressure" })}
        {num("mutation_strength", "Mutation strength", { min: 0, max: 1, step: 0.01, slider: true })}
        {num("weight_noise_std", "Weight noise σ", { min: 0, max: 0.5, step: 0.001, hint: "Relative Gaussian std" })}
        <div className="tr-switch-cell">
          <Switch
            checked={cfg.enable_crossover}
            onChange={(v) => set("enable_crossover", v)}
            label="Crossover"
            description="Per-tensor crossover between aligned parents"
          />
        </div>
      </Section>

      <Section title="Learning objective" description="Gradient step mixing self-play targets with the human-imitation anchor.">
        {num("learning_rate", "Learning rate", { min: 0, step: 0.0001, hint: "Base LR for generation 0" })}
        {num("human_loss_weight", "Human loss weight λh", { min: 0, max: 5, step: 0.05, slider: true })}
        {num("kl_anchor_weight", "KL anchor weight λkl", { min: 0, max: 5, step: 0.05, slider: true })}
      </Section>

      <Section title="Champion gating" description="A challenger replaces the champion only if it is significantly better and does not regress on the benchmark.">
        {num("gating_games", "Gating games", { min: 0, max: 1000 })}
        {num("min_promotion_margin", "Max benchmark regression", { min: 0, max: 1, step: 0.005, hint: "Allowed drop vs champion (score)" })}
      </Section>

      <Section title="Execution" description="Model architecture, hardware and game settings.">
        <Field label="Seed model" htmlFor="seed-model" hint={models.isError ? "Models unavailable; the default human model is used" : "Starting point for generation 0"}>
          <Select
            id="seed-model"
            value={cfg.seed_model_id}
            onChange={(e) => {
              const id = e.target.value;
              const m = seedModels.find((x) => x.model_id === id);
              setCfg((c) => ({ ...c, seed_model_id: id, architecture: m?.architecture || c.architecture }));
            }}
          >
            <option value="">Default human-trained model</option>
            {seedModels.map((m) => (
              <option key={m.model_id} value={m.model_id}>
                {m.display_name || m.model_id} · {m.architecture} · {fmtParams(m.parameters)}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Architecture" htmlFor="arch" hint="Must match the seed model">
          <Select id="arch" value={cfg.architecture} onChange={(e) => set("architecture", e.target.value)}>
            {[...new Set([...ARCHITECTURES, cfg.architecture].filter(Boolean))].map((a) => (
              <option key={a} value={a}>
                {humanize(a)}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Device" hint="auto picks CUDA › MPS › CPU">
          <Segmented
            label="Device"
            value={(DEVICES as readonly string[]).includes(cfg.device) ? cfg.device : "auto"}
            onChange={(v) => set("device", v)}
            options={DEVICES.map((d) => ({ value: d, label: d === "auto" ? "Auto" : d.toUpperCase() }))}
            block
          />
        </Field>
        {num("parallel_games", "Parallel games", { min: 1, max: 4096, hint: "Batched per forward pass" })}
        {num("search_simulations", "Search simulations", { min: 0, max: 1600, hint: "0 = pure policy" })}
        {num("max_plies", "Max plies", { min: 20, max: 1000, hint: "Draw adjudication" })}
        {num("seed", "Random seed", { min: 0, hint: "0 = random" })}
        <div className="tr-switch-cell">
          <Switch
            checked={cfg.use_stockfish_metrics}
            onChange={(v) => set("use_stockfish_metrics", v)}
            label="Stockfish metrics"
            description="ACPL and blunder rate via Stockfish (slower)"
          />
        </div>
      </Section>

      <fieldset className="tr-section">
        <legend className="tr-section__title">Fitness weights</legend>
        <p className="tr-section__desc">Weighted, rank-normalised multi-objective fitness. Bars show each objective's share.</p>
        {touched && errors.fitness_weights && <p className="text-danger tr-form__err">{errors.fitness_weights}</p>}
        <div className="tr-weights">
          {FITNESS_KEYS.map((k) => (
            <div key={k} className="tr-weight">
              <NumberField
                label={humanize(k)}
                value={cfg.fitness_weights[k]}
                onChange={(v) => setW(k, v)}
                min={0}
                max={5}
                step={0.05}
                slider
                hint={WEIGHT_HELP[k]}
              />
              <div className="tr-weight__share" aria-label={`${humanize(k)} share ${Math.round(shares[k] * 100)}%`}>
                <span style={{ width: `${shares[k] * 100}%` }} />
                <em className="num">{Math.round(shares[k] * 100)}%</em>
              </div>
            </div>
          ))}
        </div>
      </fieldset>

      <div className="tr-form__foot">
        {touched && hasErrors && (
          <p className="text-danger tr-form__err" role="alert">
            Fix {Object.keys(errors).length} field{Object.keys(errors).length === 1 ? "" : "s"} before starting.
          </p>
        )}
        <Button type="button" variant="ghost" icon={<RotateCcw size={15} />} onClick={() => setCfg(initial)}>
          Reset to defaults
        </Button>
        <Button type="submit" variant="primary" icon={<Play size={15} />} loading={start.isPending} disabled={disabled}>
          Start evolution
        </Button>
      </div>
    </form>
  );
}
