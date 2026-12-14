import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { CloudOff, Dna, Plus } from "lucide-react";
import { trainingApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import { useHealth } from "@/app/health";
import { Button, EmptyState, ErrorState, LoadingState, PageHeader, Panel, Tabs, tabPanelProps } from "@/components/ui";
import { useDocumentTitle } from "@/lib/hooks";
import { HardwareStrip } from "./components/HardwareStrip";
import { HumanJobsPanel } from "./components/HumanJobsPanel";
import { NewRunForm } from "./components/NewRunForm";
import { RunsTable } from "./components/RunsTable";
import { useHardware } from "./hooks";
import { isRunActive } from "./transforms";
import "./training.css";

type Tab = "runs" | "new" | "human";

function NewRunTab({ canAdmin }: { canAdmin: boolean }) {
  const defaults = useQuery({ queryKey: qk.trainingDefaults, queryFn: trainingApi.defaultConfig, staleTime: 5 * 60_000 });
  if (defaults.isPending) return <LoadingState label="Loading default configuration" />;
  if (defaults.isError)
    return <ErrorState title="Couldn't load the default configuration" error={defaults.error} onRetry={() => defaults.refetch()} />;
  return (
    <Panel
      title="New evolution run"
      subtitle="Track B: population-based training with self-play, tournaments, a fixed benchmark and champion gating. Prefilled with the service defaults."
    >
      <NewRunForm key={JSON.stringify(defaults.data)} defaults={defaults.data} disabled={!canAdmin} />
    </Panel>
  );
}

export default function TrainingPage() {
  useDocumentTitle("Training");
  const { mlUp, canAdmin } = useHealth();
  const [tab, setTab] = useState<Tab>("runs");
  const runs = useQuery({
    queryKey: qk.runs,
    queryFn: trainingApi.runs,
    refetchInterval: (q) => ((q.state.data?.runs ?? []).some((r) => isRunActive(r.state)) ? 5000 : 30000),
  });
  const hw = useHardware(mlUp);
  const list = runs.data?.runs ?? [];
  const activeCount = list.filter((r) => isRunActive(r.state)).length;

  return (
    <div className="stack stack--lg">
      <PageHeader
        eyebrow="AI lab"
        title="Training"
        description="Evolve populations of human-like networks and train new human-move models. Runs keep going in the ML service when you leave this page."
        actions={
          <Button variant="primary" icon={<Plus size={15} />} onClick={() => setTab("new")} disabled={!canAdmin}>
            New run
          </Button>
        }
      />

      {!mlUp && (
        <div className="banner banner--warning" role="status">
          <CloudOff size={16} aria-hidden="true" />
          <span className="banner__text">
            The ML service is offline. Run history may be unavailable and new runs and jobs can't be started until it is back.
          </span>
        </div>
      )}

      <HardwareStrip hw={hw.data} loading={hw.isPending && mlUp} error={hw.isError || !mlUp} />

      <div>
        <Tabs<Tab>
          label="Training sections"
          idPrefix="training"
          value={tab}
          onChange={setTab}
          tabs={[
            { id: "runs", label: "Evolution runs", count: list.length || undefined },
            { id: "new", label: "New run" },
            { id: "human", label: "Human training" },
          ]}
        />
        <div className="tr-tabpanel" {...tabPanelProps("training", tab)}>
          {tab === "runs" && (
            <Panel
              title="Evolution runs"
              subtitle={activeCount ? `${activeCount} active` : undefined}
              flush
            >
              {runs.isPending ? (
                <LoadingState label="Loading runs" />
              ) : runs.isError ? (
                <ErrorState error={runs.error} onRetry={() => runs.refetch()} />
              ) : list.length === 0 ? (
                <EmptyState
                  icon={<Dna size={18} />}
                  title="No evolution runs yet"
                  action={
                    <Button variant="primary" icon={<Plus size={15} />} onClick={() => setTab("new")} disabled={!canAdmin}>
                      Configure a run
                    </Button>
                  }
                >
                  A run evolves a population of networks seeded from the human-trained model and promotes a champion only
                  when it beats the incumbent without regressing on the fixed benchmark.
                </EmptyState>
              ) : (
                <RunsTable runs={list} />
              )}
            </Panel>
          )}
          {tab === "new" && <NewRunTab canAdmin={canAdmin} />}
          {tab === "human" && <HumanJobsPanel mlUp={canAdmin} />}
        </div>
      </div>
    </div>
  );
}
