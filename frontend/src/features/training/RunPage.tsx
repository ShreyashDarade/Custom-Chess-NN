import { useMemo, useState } from "react";
import { Link, useParams } from "react-router";
import { CloudOff, Radio } from "lucide-react";
import type { MemberSummary } from "@/api/types";
import { useHealth } from "@/app/health";
import { Heatmap } from "@/components/charts";
import { Dialog, EmptyState, ErrorState, LoadingState, PageHeader, Panel, Tabs, tabPanelProps, cx } from "@/components/ui";
import { shortId } from "@/lib/format";
import { useDocumentTitle } from "@/lib/hooks";
import { RunStateBadge } from "./components/badges";
import { ChampionCard } from "./components/ChampionCard";
import { EventLog } from "./components/EventLog";
import { HardwarePanel } from "./components/HardwarePanel";
import { CheckpointsTable, MutationLog } from "./components/HistoryTables";
import { LineageGraph } from "./components/LineageGraph";
import { MemberDetail } from "./components/MemberDetail";
import { PhaseBar } from "./components/PhaseBar";
import { RunCharts } from "./components/RunCharts";
import { RunControls } from "./components/RunControls";
import { RunKpis } from "./components/RunKpis";
import { StandingsTable } from "./components/StandingsTable";
import { useHardware, useLiveRun } from "./hooks";
import { isRunActive, pairingsToMatrix, rankedAlive } from "./transforms";
import "./training.css";

type Tab = "overview" | "lineage" | "crosstable" | "history" | "system";

function LiveIndicator({ socket }: { socket: string }) {
  const label = socket === "open" ? "Live" : socket === "connecting" ? "Connecting…" : "Reconnecting · polling";
  return (
    <span className={cx("tr-live", socket === "open" && "is-open")} role="status" title="Event stream status">
      <Radio size={13} aria-hidden="true" />
      {label}
    </span>
  );
}

export default function RunPage() {
  const { runId = "" } = useParams();
  const { mlUp, canAdmin } = useHealth();
  const { query, events, socket } = useLiveRun(runId);
  const [tab, setTab] = useState<Tab>("overview");
  const [selected, setSelected] = useState<string | null>(null);
  const [dialogMember, setDialogMember] = useState<string | null>(null);
  const hw = useHardware(mlUp && tab === "system");

  const d = query.data;
  const status = d?.status ?? null;
  useDocumentTitle(status?.name ? `${status.name} · Training` : "Training run");

  const members = useMemo(() => d?.members ?? [], [d?.members]);
  const byId = useMemo(() => new Map<string, MemberSummary>(members.map((m) => [m.member_id, m])), [members]);
  const matrix = useMemo(() => {
    const order = rankedAlive(members).map((m) => m.member_id);
    return pairingsToMatrix(d?.latest_pairings ?? [], order);
  }, [d?.latest_pairings, members]);

  if (query.isPending) return <LoadingState label="Loading run" />;
  if (query.isError)
    return (
      <div className="stack">
        <PageHeader eyebrow={<Link to="/training">Training</Link>} title="Run unavailable" />
        <ErrorState error={query.error} onRetry={() => query.refetch()} />
      </div>
    );
  if (!d || !status)
    return (
      <EmptyState title="Run not found" action={<Link to="/training">Back to training</Link>}>
        This run has no status yet.
      </EmptyState>
    );

  const selectedMember = selected ? (byId.get(selected) ?? null) : null;
  const dialogM = dialogMember ? (byId.get(dialogMember) ?? null) : null;
  const generations = d.generations ?? [];
  const label = (id: string) => shortId(id, 8);

  const openMember = (id: string) => {
    if (tab === "lineage") setSelected(id);
    else setDialogMember(id);
  };

  return (
    <div className="stack stack--lg">
      <PageHeader
        eyebrow={
          <>
            <Link to="/training">Training</Link>
            <span aria-hidden="true">/</span>
            <span className="mono">{shortId(status.run_id, 14)}</span>
          </>
        }
        title={
          <>
            {status.name || "Untitled run"}
            <RunStateBadge state={status.state} />
            <LiveIndicator socket={socket} />
          </>
        }
        description={
          status.config
            ? `${status.config.population_size} members · ${status.config.architecture || "default"} · ${status.config.device || "auto"} · ${
                status.config.search_simulations ? `${status.config.search_simulations} sims` : "pure policy"
              }${status.config.enable_crossover ? " · crossover" : ""}`
            : undefined
        }
        actions={<RunControls runId={status.run_id} state={status.state} disabled={!canAdmin} />}
      />

      {!mlUp && (
        <div className="banner banner--warning" role="status">
          <CloudOff size={16} aria-hidden="true" />
          <span className="banner__text">ML service offline: showing the last known state. Controls are disabled.</span>
        </div>
      )}

      {(isRunActive(status.state) || status.state === "paused") && <PhaseBar status={status} />}
      {!isRunActive(status.state) && status.state !== "paused" && status.message && (
        <div className={cx("banner", status.state === "failed" ? "banner--danger" : "banner--info")} role="status">
          <span className="banner__text">{status.message}</span>
        </div>
      )}

      <RunKpis status={status} generations={generations} />

      <div>
        <Tabs<Tab>
          label="Run sections"
          idPrefix="run"
          value={tab}
          onChange={setTab}
          tabs={[
            { id: "overview", label: "Overview" },
            { id: "lineage", label: "Lineage", count: members.length || undefined },
            { id: "crosstable", label: "Crosstable" },
            { id: "history", label: "Checkpoints & mutations" },
            { id: "system", label: "System" },
          ]}
        />
        <div className="tr-tabpanel" {...tabPanelProps("run", tab)}>
          {tab === "overview" && (
            <div className="stack">
              <RunCharts generations={generations} />
              <div className="tr-overview-split">
                <StandingsTable members={members} selected={dialogMember} onSelect={setDialogMember} />
                <ChampionCard status={status} members={members} history={d.champion_history ?? []} onSelect={openMember} />
              </div>
            </div>
          )}

          {tab === "lineage" && (
            <div className={cx("tr-lineage-split", selectedMember && "has-detail")}>
              <Panel
                title="Lineage"
                subtitle="Every network ever created: parent → offspring across generations"
              >
                <LineageGraph
                  members={members}
                  championHistory={d.champion_history ?? []}
                  selected={selected}
                  onSelect={setSelected}
                />
              </Panel>
              {selectedMember && (
                <MemberDetail
                  member={selectedMember}
                  mutations={d.mutations ?? []}
                  onSelect={setSelected}
                  onClose={() => setSelected(null)}
                />
              )}
            </div>
          )}

          {tab === "crosstable" && (
            <Panel
              title="Latest crosstable"
              subtitle="Last generation's round robin · row member's score vs column member (%)"
            >
              {matrix.ids.length < 2 ? (
                <EmptyState compact title="No pairings yet">
                  The crosstable appears after the first tournament phase.
                </EmptyState>
              ) : (
                <Heatmap
                  label="Round-robin crosstable"
                  rows={matrix.ids.map(label)}
                  cols={matrix.ids.map(label)}
                  cells={matrix.cells}
                  highlight={status.champion_id ? label(status.champion_id) : undefined}
                />
              )}
            </Panel>
          )}

          {tab === "history" && (
            <div className="stack">
              <CheckpointsTable checkpoints={d.checkpoints ?? []} onSelect={setDialogMember} />
              <MutationLog mutations={d.mutations ?? []} onSelect={setDialogMember} />
            </div>
          )}

          {tab === "system" && (
            <div className="grid-2">
              <HardwarePanel hw={hw.data ?? d.hardware} live={!!hw.data} />
              <EventLog events={events} live={socket === "open"} />
            </div>
          )}
        </div>
      </div>

      <Dialog open={!!dialogM} onClose={() => setDialogMember(null)} title="Member" size="md">
        {dialogM && (
          <div className="tr-dialog-member">
            <MemberDetail member={dialogM} mutations={d.mutations ?? []} onSelect={setDialogMember} />
          </div>
        )}
      </Dialog>
    </div>
  );
}
