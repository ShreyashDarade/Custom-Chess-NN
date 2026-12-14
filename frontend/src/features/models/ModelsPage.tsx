import { useMemo, useState } from "react";
import { Link } from "react-router";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Boxes, Check, ChevronRight, CloudOff, Crown, Search } from "lucide-react";
import { catalogApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import type { ModelInfo } from "@/api/types";
import { useHealth } from "@/app/health";
import {
  Badge,
  Button,
  EmptyState,
  ErrorState,
  Input,
  LoadingState,
  PageHeader,
  Panel,
  Segmented,
  cx,
  useToast,
  type Tone,
} from "@/components/ui";
import { fmtDate, fmtInt, fmtParams, fmtPct, humanize, shortId } from "@/lib/format";
import { useDocumentTitle } from "@/lib/hooks";
import { childrenOf, derivationChain, filterModels, sortModels, sourcesOf } from "./modelLineage";
import "./models.css";

const SOURCE_TONE: Record<string, Tone> = {
  human_supervised: "accent",
  evolution_champion: "brass",
  evolution_member: "neutral",
  imported: "neutral",
};

function SourceBadge({ source }: { source: string }) {
  return <Badge tone={SOURCE_TONE[source] ?? "neutral"}>{humanize(source || "unknown")}</Badge>;
}

function ModelDetail({
  model,
  models,
  onSelect,
  onSetDefault,
  settingDefault,
  canSetDefault,
}: {
  model: ModelInfo;
  models: ModelInfo[];
  onSelect: (id: string) => void;
  onSetDefault: (id: string) => void;
  settingDefault: boolean;
  canSetDefault: boolean;
}) {
  const chain = derivationChain(model.model_id, models);
  const kids = childrenOf(model.model_id, models);
  const known = new Set(models.map((m) => m.model_id));
  return (
    <Panel
      title={model.display_name || model.model_id}
      subtitle={<span className="mono">{model.model_id}</span>}
      actions={
        model.is_default ? (
          <Badge tone="success">
            <Check size={11} /> Default
          </Badge>
        ) : (
          <Button size="sm" variant="primary" onClick={() => onSetDefault(model.model_id)} loading={settingDefault} disabled={!canSetDefault}>
            Set as default
          </Button>
        )
      }
    >
      <div className="stack">
        <dl className="kv">
          <dt>Source</dt>
          <dd>
            <SourceBadge source={model.source} />
          </dd>
          <dt>Architecture</dt>
          <dd>{humanize(model.architecture)}</dd>
          <dt>Parameters</dt>
          <dd>{fmtParams(model.parameters)}</dd>
          <dt>Tournament Elo</dt>
          <dd>{model.elo ? fmtInt(model.elo) : "—"}</dd>
          <dt>Human top-1</dt>
          <dd>{model.human_top1 ? fmtPct(model.human_top1, 1) : "—"}</dd>
          <dt>Created</dt>
          <dd>{fmtDate(model.created_at_ms)}</dd>
          {model.run_id && (
            <>
              <dt>Evolution run</dt>
              <dd>
                <Link to={`/training/runs/${encodeURIComponent(model.run_id)}`} className="mono">
                  {shortId(model.run_id, 12)}
                </Link>
                <span className="faint"> · G{model.generation}</span>
              </dd>
            </>
          )}
        </dl>
        <div>
          <p className="section-label md-label">Derived from</p>
          {chain.length <= 1 && model.parent_ids.length === 0 ? (
            <p className="faint md-small">A root model (no parents).</p>
          ) : (
            <ol className="md-chain" aria-label="Derivation chain, newest first">
              {chain.map((m, i) => (
                <li key={m.model_id}>
                  {i > 0 && <ChevronRight size={13} className="faint" aria-hidden="true" />}
                  {m.model_id === model.model_id ? (
                    <span className="md-chain__self">{m.display_name || shortId(m.model_id, 12)}</span>
                  ) : (
                    <button type="button" className="chip" onClick={() => onSelect(m.model_id)}>
                      {m.display_name || shortId(m.model_id, 12)}
                    </button>
                  )}
                </li>
              ))}
            </ol>
          )}
        </div>
        {model.parent_ids.length > 0 && (
          <div>
            <p className="section-label md-label">Parents · {model.parent_ids.length}</p>
            <div className="row row--wrap">
              {model.parent_ids.map((p) =>
                known.has(p) ? (
                  <button key={p} type="button" className="chip mono" onClick={() => onSelect(p)}>
                    {shortId(p, 14)}
                  </button>
                ) : (
                  <span key={p} className="chip mono md-chip--unknown" title="Not in the model registry">
                    {shortId(p, 14)}
                  </span>
                ),
              )}
            </div>
          </div>
        )}
        {kids.length > 0 && (
          <div>
            <p className="section-label md-label">Offspring · {kids.length}</p>
            <div className="row row--wrap">
              {kids.map((k) => (
                <button key={k.model_id} type="button" className="chip" onClick={() => onSelect(k.model_id)}>
                  {k.display_name || shortId(k.model_id, 12)}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </Panel>
  );
}

export default function ModelsPage() {
  useDocumentTitle("Models");
  const { mlUp, canAdmin } = useHealth();
  const qc = useQueryClient();
  const toast = useToast();
  const [source, setSource] = useState("all");
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<string | null>(null);

  const models = useQuery({ queryKey: qk.models, queryFn: catalogApi.models });
  const setDefault = useMutation({
    mutationFn: (id: string) => catalogApi.setDefaultModel(id),
    meta: { errorTitle: "Couldn't change the default model" },
    onSuccess: (res, id) => {
      qc.setQueryData(qk.models, res);
      qc.invalidateQueries({ queryKey: qk.health });
      const m = res.models.find((x) => x.model_id === id);
      toast.success("Default model updated", m?.display_name || id);
    },
  });

  const all = useMemo(() => models.data?.models ?? [], [models.data]);
  const defaultId = models.data?.default_model_id ?? "";
  const sources = sourcesOf(all);
  const rows = useMemo(() => sortModels(filterModels(all, source, query), defaultId), [all, source, query, defaultId]);
  const current = all.find((m) => m.model_id === selected) ?? rows[0] ?? null;

  return (
    <div className="stack stack--lg">
      <PageHeader
        eyebrow="AI lab"
        title="Models"
        description="Every network in the registry: human-trained policies, evolution champions and members. The default model powers AI opponents unless a game picks another."
      />
      {!mlUp && (
        <div className="banner banner--warning" role="status">
          <CloudOff size={16} aria-hidden="true" />
          <span className="banner__text">The ML service is offline, so the model registry can't be read or changed right now.</span>
        </div>
      )}
      {models.isPending ? (
        <LoadingState label="Loading models" />
      ) : models.isError ? (
        <ErrorState error={models.error} onRetry={() => models.refetch()} />
      ) : all.length === 0 ? (
        <EmptyState icon={<Boxes size={18} />} title="No models registered" action={<Link to="/training">Train a model</Link>}>
          Train a human-move model (Track A) or run evolution to populate the registry.
        </EmptyState>
      ) : (
        <div className="md-layout">
          <Panel
            flush
            title="Registry"
            subtitle={`${rows.length} of ${all.length} models`}
            actions={
              <label className="md-search">
                <Search size={14} aria-hidden="true" />
                <span className="sr-only">Search models</span>
                <Input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search" />
              </label>
            }
          >
            <div className="md-filters">
              <Segmented
                label="Filter by source"
                size="sm"
                value={source}
                onChange={setSource}
                options={[{ value: "all", label: "All" }, ...sources.map((s) => ({ value: s, label: humanize(s) }))]}
              />
            </div>
            {rows.length === 0 ? (
              <EmptyState compact title="No models match">
                Try another source or search.
              </EmptyState>
            ) : (
              <div className="table-wrap">
                <table className="table">
                  <caption className="sr-only">Models</caption>
                  <thead>
                    <tr>
                      <th scope="col">Model</th>
                      <th scope="col">Source</th>
                      <th scope="col">Arch.</th>
                      <th scope="col" className="r">
                        Params
                      </th>
                      <th scope="col">Run</th>
                      <th scope="col" className="r">
                        Elo
                      </th>
                      <th scope="col" className="r">
                        Human top-1
                      </th>
                      <th scope="col" className="r">
                        Created
                      </th>
                      <th scope="col">
                        <span className="sr-only">Actions</span>
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((m) => {
                      const isDefault = m.is_default || m.model_id === defaultId;
                      return (
                        <tr
                          key={m.model_id}
                          className={cx("is-clickable", current?.model_id === m.model_id && "is-selected")}
                          onClick={() => setSelected(m.model_id)}
                        >
                          <td>
                            <button
                              type="button"
                              className="md-name"
                              onClick={(e) => {
                                e.stopPropagation();
                                setSelected(m.model_id);
                              }}
                              aria-pressed={current?.model_id === m.model_id}
                            >
                              <span className="md-name__title">
                                {m.source === "evolution_champion" && <Crown size={13} className="md-crown" aria-hidden="true" />}
                                <span className="truncate">{m.display_name || m.model_id}</span>
                                {isDefault && <Badge tone="success">Default</Badge>}
                              </span>
                              <span className="mono faint md-name__id">{shortId(m.model_id, 20)}</span>
                            </button>
                          </td>
                          <td>
                            <SourceBadge source={m.source} />
                          </td>
                          <td>{humanize(m.architecture)}</td>
                          <td className="r">{fmtParams(m.parameters)}</td>
                          <td>
                            {m.run_id ? (
                              <Link
                                to={`/training/runs/${encodeURIComponent(m.run_id)}`}
                                className="mono md-small"
                                onClick={(e) => e.stopPropagation()}
                              >
                                {shortId(m.run_id, 8)} · G{m.generation}
                              </Link>
                            ) : (
                              <span className="faint">—</span>
                            )}
                          </td>
                          <td className="r">{m.elo ? fmtInt(m.elo) : "—"}</td>
                          <td className="r">{m.human_top1 ? fmtPct(m.human_top1, 1) : "—"}</td>
                          <td className="r faint">{fmtDate(m.created_at_ms)}</td>
                          <td className="r">
                            {!isDefault && (
                              <Button
                                size="sm"
                                variant="ghost"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setDefault.mutate(m.model_id);
                                }}
                                loading={setDefault.isPending && setDefault.variables === m.model_id}
                                disabled={!canAdmin || setDefault.isPending}
                              >
                                Set default
                              </Button>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>
          {current && (
            <ModelDetail
              model={current}
              models={all}
              onSelect={setSelected}
              onSetDefault={(id) => setDefault.mutate(id)}
              settingDefault={setDefault.isPending && setDefault.variables === current.model_id}
              canSetDefault={canAdmin && !setDefault.isPending}
            />
          )}
        </div>
      )}
    </div>
  );
}
