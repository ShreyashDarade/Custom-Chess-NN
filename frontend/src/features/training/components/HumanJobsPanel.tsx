import { useState, type FormEvent } from "react";
import { Link } from "react-router";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { GraduationCap, Play } from "lucide-react";
import { catalogApi, trainingApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import type { HumanTrainingConfig, JobStatus } from "@/api/types";
import {
  Badge,
  Button,
  EmptyState,
  ErrorState,
  Field,
  Input,
  LoadingState,
  NumberField,
  Panel,
  ProgressBar,
  Select,
  Switch,
  cx,
  useToast,
  type Tone,
} from "@/components/ui";
import { fmtDateTime, fmtDec, fmtPct, fmtRelative, humanize, shortId } from "@/lib/format";
import { MetricCharts } from "./MetricCharts";

const DEFAULT_JOB: HumanTrainingConfig = {
  architecture: "transformer",
  compact: true,
  epochs: 3,
  batch_size: 512,
  learning_rate: 0.001,
  max_positions: 0,
  device: "auto",
  init_model_id: "",
  display_name: "",
};

const jobActive = (s: string) => s === "running" || s === "pending";
const jobTone = (s: string): Tone =>
  s === "running" ? "accent" : s === "completed" ? "success" : s === "failed" ? "danger" : "neutral";

function StartJobForm({ disabled, onStarted }: { disabled: boolean; onStarted: (j: JobStatus) => void }) {
  const [cfg, setCfg] = useState<HumanTrainingConfig>(DEFAULT_JOB);
  const qc = useQueryClient();
  const toast = useToast();
  const models = useQuery({ queryKey: qk.models, queryFn: catalogApi.models, meta: { silent: true } });
  const start = useMutation({
    mutationFn: (c: HumanTrainingConfig) => trainingApi.startHumanJob(c),
    meta: { errorTitle: "Couldn't start the training job" },
    onSuccess: (j) => {
      qc.invalidateQueries({ queryKey: qk.jobs });
      toast.success("Human-move training started", j.job_id);
      onStarted(j);
    },
  });
  const set = <K extends keyof HumanTrainingConfig>(k: K, v: HumanTrainingConfig[K]) => setCfg((c) => ({ ...c, [k]: v }));
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!disabled) start.mutate({ ...cfg, display_name: cfg.display_name.trim() });
  };
  return (
    <form onSubmit={submit} className="stack">
      <div className="form-grid">
        <Field label="Display name" htmlFor="job-name" hint="Name of the resulting model">
          <Input id="job-name" value={cfg.display_name} placeholder="Human policy v2" onChange={(e) => set("display_name", e.target.value)} />
        </Field>
        <Field label="Architecture" htmlFor="job-arch">
          <Select id="job-arch" value={cfg.architecture} onChange={(e) => set("architecture", e.target.value)}>
            <option value="transformer">Transformer</option>
            <option value="resnet">ResNet</option>
            <option value="hybrid">Hybrid</option>
          </Select>
        </Field>
        <Field label="Initialise from" htmlFor="job-init" hint="Fine-tune an existing model">
          <Select id="job-init" value={cfg.init_model_id} onChange={(e) => set("init_model_id", e.target.value)}>
            <option value="">Train from scratch</option>
            {(models.data?.models ?? []).map((m) => (
              <option key={m.model_id} value={m.model_id}>
                {m.display_name || m.model_id}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Device" htmlFor="job-device">
          <Select id="job-device" value={cfg.device} onChange={(e) => set("device", e.target.value)}>
            {["auto", "cpu", "mps", "cuda"].map((d) => (
              <option key={d} value={d}>
                {d === "auto" ? "Auto" : d.toUpperCase()}
              </option>
            ))}
          </Select>
        </Field>
        <NumberField label="Epochs" value={cfg.epochs} onChange={(v) => set("epochs", v)} min={1} max={200} />
        <NumberField label="Batch size" value={cfg.batch_size} onChange={(v) => set("batch_size", v)} min={1} max={65536} />
        <NumberField label="Learning rate" value={cfg.learning_rate} onChange={(v) => set("learning_rate", v)} min={0} step={0.0001} />
        <NumberField
          label="Max positions"
          value={cfg.max_positions}
          onChange={(v) => set("max_positions", v)}
          min={0}
          hint="0 = all available positions"
        />
        <div className="tr-switch-cell">
          <Switch checked={cfg.compact} onChange={(v) => set("compact", v)} label="Compact network" description="≈0.6 M parameters, fast on CPU" />
        </div>
      </div>
      <div className="row" style={{ justifyContent: "flex-end" }}>
        <Button type="submit" variant="primary" icon={<Play size={15} />} loading={start.isPending} disabled={disabled}>
          Start training job
        </Button>
      </div>
    </form>
  );
}

function JobDetail({ jobId }: { jobId: string }) {
  const q = useQuery({
    queryKey: qk.job(jobId),
    queryFn: () => trainingApi.job(jobId),
    refetchInterval: (query) => (jobActive(query.state.data?.state ?? "") ? 2500 : false),
  });
  if (q.isPending) return <LoadingState compact label="Loading job" />;
  if (q.isError) return <ErrorState compact error={q.error} onRetry={() => q.refetch()} />;
  const j = q.data;
  const metrics = Object.entries(j.metrics ?? {});
  return (
    <div className="stack">
      <div className="tr-jobhead">
        <div className="stack stack--sm" style={{ flex: 1 }}>
          <div className="row row--wrap">
            <Badge tone={jobTone(j.state)}>{humanize(j.state)}</Badge>
            <span className="mono faint">{j.job_id}</span>
          </div>
          <ProgressBar value={j.progress} label="Job progress" indeterminate={j.state === "pending"} tone={j.state === "completed" ? "success" : "accent"} />
          <p className="muted tr-small">
            {fmtPct(j.progress)} · started {fmtDateTime(j.started_at_ms)} · updated {fmtRelative(j.updated_at_ms)}
            {j.message ? ` · ${j.message}` : ""}
          </p>
        </div>
        {j.result_model_id && (
          <Link to="/models" className="tr-small">
            Result model <span className="mono">{shortId(j.result_model_id, 14)}</span>
          </Link>
        )}
      </div>
      {metrics.length > 0 && (
        <dl className="tr-metricgrid">
          {metrics.map(([k, v]) => (
            <div key={k}>
              <dt>{humanize(k)}</dt>
              <dd className="num">{Math.abs(v) < 1 ? fmtDec(v, 4) : fmtDec(v, 2)}</dd>
            </div>
          ))}
        </dl>
      )}
      {(j.history ?? []).length > 0 ? (
        <MetricCharts history={j.history} />
      ) : (
        <EmptyState compact title="No metric history yet">
          Charts appear after the first logged step.
        </EmptyState>
      )}
    </div>
  );
}

/** Track A: supervised human-move training jobs. */
export function HumanJobsPanel({ mlUp }: { mlUp: boolean }) {
  const [selected, setSelected] = useState<string | null>(null);
  const jobs = useQuery({
    queryKey: qk.jobs,
    queryFn: trainingApi.jobs,
    refetchInterval: (q) => ((q.state.data?.jobs ?? []).some((j) => jobActive(j.state)) ? 3000 : 15000),
  });
  const list = [...(jobs.data?.jobs ?? [])].sort((a, b) => b.started_at_ms - a.started_at_ms);
  const current = selected ?? list[0]?.job_id ?? null;
  return (
    <div className="stack">
      <Panel
        title={
          <>
            <GraduationCap size={15} aria-hidden="true" /> New human-move training job
          </>
        }
        subtitle="Track A: supervised training on licensed human games. Produces a new model in the registry."
      >
        <StartJobForm disabled={!mlUp} onStarted={(j) => setSelected(j.job_id)} />
      </Panel>
      <div className="tr-jobs">
        <Panel title="Jobs" flush subtitle={list.length ? `${list.length} total` : undefined}>
          {jobs.isPending ? (
            <LoadingState compact label="Loading jobs" />
          ) : jobs.isError ? (
            <ErrorState compact error={jobs.error} onRetry={() => jobs.refetch()} />
          ) : list.length === 0 ? (
            <EmptyState compact title="No training jobs yet">
              Start one above to train a human-move model.
            </EmptyState>
          ) : (
            <ul className="tr-joblist">
              {list.map((j) => (
                <li key={j.job_id}>
                  <button
                    type="button"
                    className={cx("tr-joblist__item", current === j.job_id && "is-active")}
                    onClick={() => setSelected(j.job_id)}
                    aria-pressed={current === j.job_id}
                  >
                    <span className="row row--between">
                      <span className="mono truncate">{shortId(j.job_id, 12)}</span>
                      <Badge tone={jobTone(j.state)}>{humanize(j.state)}</Badge>
                    </span>
                    <ProgressBar value={j.progress} label={`Job ${j.job_id} progress`} size="sm" tone={j.state === "completed" ? "success" : "accent"} />
                    <span className="faint tr-small">
                      {humanize(j.kind)} · {fmtRelative(j.updated_at_ms || j.started_at_ms)}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </Panel>
        <Panel title="Job detail">
          {current ? (
            <JobDetail jobId={current} />
          ) : (
            <EmptyState compact title="Select a job">
              Progress and metric history appear here.
            </EmptyState>
          )}
        </Panel>
      </div>
    </div>
  );
}
