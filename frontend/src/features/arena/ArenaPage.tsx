import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Plus, Trophy } from "lucide-react";
import { arenaApi, catalogApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import { useHealth } from "@/app/health";
import { Button, Dialog, EmptyState, ErrorState, LoadingState, PageHeader, Panel } from "@/components/ui";
import { useDocumentTitle, useNow } from "@/lib/hooks";
import { TournamentList } from "./TournamentList";
import { TournamentForm } from "./TournamentForm";
import "./arena.css";

export default function ArenaPage() {
  useDocumentTitle("Arena");
  const { mlUp, canAdmin, publicMode } = useHealth();
  const [open, setOpen] = useState(false);
  const now = useNow(30000);

  const list = useQuery({
    queryKey: qk.tournaments,
    queryFn: arenaApi.list,
    refetchInterval: (q) => (q.state.data?.some((t) => t.status === "running") ? 5000 : 30000),
  });
  const catalog = useQuery({ queryKey: qk.opponents, queryFn: catalogApi.opponents, enabled: mlUp, staleTime: 60000 });
  const models = useQuery({ queryKey: qk.models, queryFn: catalogApi.models, enabled: mlUp, staleTime: 60000 });

  const newButton = (
    <Button
      variant="primary"
      icon={<Plus size={15} />}
      onClick={() => setOpen(true)}
      disabled={!canAdmin}
      title={publicMode ? "Disabled on the public demo" : mlUp ? undefined : "The ML service is unavailable"}
    >
      New tournament
    </Button>
  );

  return (
    <div className="stack stack--lg">
      <PageHeader
        title="Arena"
        description="Round-robin tournaments between AI opponents. Compare skill tiers, personalities and trained models with Elo and confidence intervals."
        actions={newButton}
      />

      <Panel title="Tournaments" flush subtitle={list.data ? `${list.data.length} total` : undefined}>
        {list.isPending ? (
          <LoadingState label="Loading tournaments" />
        ) : list.isError ? (
          <ErrorState error={list.error} onRetry={() => list.refetch()} />
        ) : list.data.length === 0 ? (
          <EmptyState
            icon={<Trophy size={18} />}
            title="No tournaments yet"
            action={mlUp ? newButton : undefined}
          >
            {mlUp
              ? "Pit skill tiers, personalities or evolved models against each other and watch the games live."
              : "Tournaments need the ML service. Start it to run AI-vs-AI games."}
          </EmptyState>
        ) : (
          <TournamentList tournaments={list.data} now={now} />
        )}
      </Panel>

      <Dialog
        open={open}
        onClose={() => setOpen(false)}
        title="New tournament"
        description="Every participant plays every other participant; colours alternate within each pair."
        size="lg"
      >
        {catalog.isPending ? (
          <LoadingState compact label="Loading opponents" />
        ) : catalog.isError ? (
          <ErrorState compact error={catalog.error} onRetry={() => catalog.refetch()} />
        ) : catalog.data.tiers.length === 0 ? (
          <EmptyState compact title="No skill tiers available">The ML service returned an empty opponent catalog.</EmptyState>
        ) : (
          <TournamentForm catalog={catalog.data} models={models.data} formId="new-tournament" onCancel={() => setOpen(false)} />
        )}
      </Dialog>
    </div>
  );
}
