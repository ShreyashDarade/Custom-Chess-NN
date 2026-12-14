import { useCallback, useMemo, useState } from "react";
import { Link, useParams } from "react-router";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Activity, ArrowLeft, Ban, Clock, Gauge, Radio, Swords } from "lucide-react";
import { arenaApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import { useSocket } from "@/api/useSocket";
import type { ArenaSocketMessage, Tournament } from "@/api/types";
import { Heatmap, type HeatCell } from "@/components/charts";
import {
  Badge,
  Button,
  Dialog,
  EmptyState,
  ErrorState,
  KpiTile,
  LoadingState,
  PageHeader,
  Panel,
  ProgressBar,
  StatusDot,
  useToast,
} from "@/components/ui";
import { fmtDateTime, fmtDec, fmtDuration, fmtInt, fmtPct } from "@/lib/format";
import { useDocumentTitle, useNow } from "@/lib/hooks";
import {
  applyLiveMove,
  crosstableMatrix,
  pairCellText,
  pruneLiveBoards,
  sortStandings,
  visibleBoards,
  type LiveBoards as LiveBoardMap,
} from "./arenaTransforms";
import { useHealth } from "@/app/health";
import { statusInfo } from "./status";
import { StandingsTable } from "./StandingsTable";
import { LiveBoards } from "./LiveBoards";
import { RecentGames } from "./RecentGames";
import "./arena.css";

function Crosstable({ t }: { t: Tournament }) {
  const order = sortStandings(t.standings).map((s) => s.participant);
  const indices = order.length === t.config.participants.length ? order : t.config.participants.map((_, i) => i);
  const matrix = crosstableMatrix(t.crosstable ?? [], t.config.participants.length);
  const label = (i: number) => t.config.participants[i]?.label ?? `#${i + 1}`;
  const cells: (HeatCell | null)[][] = indices.map((r) =>
    indices.map((c) => {
      const cell = matrix[r]?.[c];
      if (!cell) return null;
      return {
        score: cell.score,
        text: pairCellText(cell),
        detail: `${fmtPct(cell.score ?? 0)} · +${cell.wins} =${cell.draws} −${cell.losses} over ${cell.games} game${cell.games === 1 ? "" : "s"}`,
      };
    }),
  );
  const leader = sortStandings(t.standings)[0];
  return (
    <Heatmap
      rows={indices.map(label)}
      cols={indices.map(label)}
      cells={cells}
      label="Crosstable: row participant's score against column participant"
      highlight={leader && leader.played > 0 ? leader.label : undefined}
    />
  );
}

export default function TournamentPage() {
  const { tournamentId = "" } = useParams();
  const qc = useQueryClient();
  const toast = useToast();
  const [confirmCancel, setConfirmCancel] = useState(false);
  const { publicMode } = useHealth();
  const [live, setLive] = useState<LiveBoardMap>({});

  const cached = qc.getQueryData<Tournament>(qk.tournament(tournamentId));
  const running = (cached?.status ?? "running") === "running";
  const onMessage = useCallback(
    (msg: ArenaSocketMessage) => {
      if (msg.type === "tournament") {
        qc.setQueryData<Tournament>(qk.tournament(tournamentId), (prev) => ({
          ...msg.tournament,
          crosstable: msg.tournament.crosstable ?? prev?.crosstable,
        }));
      } else if (msg.type === "move") {
        const now = Date.now();
        setLive((s) => applyLiveMove(s, msg, now));
      }
    },
    [qc, tournamentId],
  );
  const socket = useSocket<ArenaSocketMessage>(running && tournamentId ? `/api/ws/arena/${tournamentId}` : null, onMessage);

  const q = useQuery({
    queryKey: qk.tournament(tournamentId),
    queryFn: () => arenaApi.get(tournamentId),
    enabled: !!tournamentId,
    refetchInterval: (query) => {
      const st = query.state.data?.status;
      if (st && st !== "running") return false;
      return socket === "open" ? 30000 : 3000;
    },
  });
  const t = q.data;
  useDocumentTitle(t ? t.name : "Tournament");
  const isRunning = t?.status === "running";
  const now = useNow(2000, isRunning);

  const cancel = useMutation({
    mutationFn: () => arenaApi.cancel(tournamentId),
    meta: { errorTitle: "Couldn't cancel the tournament" },
    onSuccess: (nt) => {
      qc.setQueryData<Tournament>(qk.tournament(tournamentId), (prev) => ({ ...nt, crosstable: nt.crosstable ?? prev?.crosstable }));
      qc.invalidateQueries({ queryKey: qk.tournaments });
      setConfirmCancel(false);
      toast.success("Tournament cancelled");
    },
  });

  const finishedIds = useMemo(() => new Set((t?.crosstable ?? []).map((e) => e.game_id)), [t?.crosstable]);
  const boards = useMemo(
    () => (isRunning ? visibleBoards(pruneLiveBoards(live, finishedIds, now), 8) : []),
    [isRunning, live, finishedIds, now],
  );

  if (q.isPending) return <LoadingState label="Loading tournament" />;
  if (q.isError || !t)
    return (
      <div className="stack">
        <Link to="/arena" className="ar-back">
          <ArrowLeft size={14} /> Arena
        </Link>
        <ErrorState error={q.error} title="Couldn't load this tournament" onRetry={() => q.refetch()} />
      </div>
    );

  const st = statusInfo(t.status);
  const frac = t.games_total > 0 ? t.games_finished / t.games_total : 0;
  const cfg = t.config;

  return (
    <div className="stack stack--lg">
      <PageHeader
        eyebrow={
          <Link to="/arena" className="ar-back">
            <ArrowLeft size={13} /> Arena
          </Link>
        }
        title={
          <>
            {t.name || "Untitled tournament"}
            <Badge tone={st.tone} dot={isRunning}>
              {st.label}
            </Badge>
          </>
        }
        description={`${cfg.participants.length} participants · ${cfg.games_per_pair} games per pair · ${
          cfg.opening_variety ? "book openings" : "standard start"
        } · max ${cfg.max_plies} plies · started ${fmtDateTime(t.created_at)}`}
        actions={
          <>
            {isRunning && (
              <span className="ar-live" role="status">
                <StatusDot tone={socket === "open" ? "good" : "warn"} pulse={socket === "open"} />
                {socket === "open" ? "Live" : "Reconnecting…"}
              </span>
            )}
            {isRunning && (
              <Button variant="danger" icon={<Ban size={15} />} onClick={() => setConfirmCancel(true)} disabled={publicMode} title={publicMode ? "Disabled on the public demo" : undefined}>
                Cancel
              </Button>
            )}
          </>
        }
      />

      <Panel>
        <div className="ar-progress">
          <div className="ar-progress__text">
            <span>
              <strong className="num">{fmtInt(t.games_finished)}</strong>
              <span className="faint"> / {fmtInt(t.games_total)} games</span>
            </span>
            <span className="num muted">{fmtPct(frac, 0)}</span>
          </div>
          <ProgressBar
            value={frac}
            label="Tournament progress"
            tone={t.status === "finished" ? "success" : isRunning ? "accent" : "neutral"}
          />
        </div>
      </Panel>

      <div className="kpi-grid">
        <KpiTile label="Games finished" icon={<Swords size={14} />} value={fmtInt(t.games_finished)} sub={`of ${fmtInt(t.games_total)}`} />
        <KpiTile label="Running now" icon={<Activity size={14} />} value={fmtInt(t.games_running)} sub={`max ${cfg.max_concurrency} concurrent`} />
        <KpiTile label="Throughput" icon={<Gauge size={14} />} value={fmtDec(t.moves_per_sec, 1)} sub="moves per second" />
        <KpiTile
          label="Avg game"
          icon={<Clock size={14} />}
          value={t.avg_game_ms > 0 ? fmtDuration(t.avg_game_ms / 1000) : "—"}
          sub="wall-clock duration"
        />
      </div>

      {isRunning && (
        <Panel
          title={
            <>
              <Radio size={14} aria-hidden="true" /> Live games
            </>
          }
          subtitle="Latest position of games in progress. Select a board to watch it."
        >
          {boards.length === 0 ? (
            <EmptyState compact title={socket === "open" ? "Waiting for moves" : "Connecting to the live feed"}>
              Boards appear here as soon as the arena streams moves.
            </EmptyState>
          ) : (
            <LiveBoards boards={boards} />
          )}
        </Panel>
      )}

      <Panel
        title="Standings"
        subtitle="Elo is relative to the field; bars show the 95% confidence interval on a shared axis (dashed line = 0)."
        flush
      >
        {t.standings.length === 0 ? (
          <EmptyState compact title="No results yet">Standings update as games finish.</EmptyState>
        ) : (
          <StandingsTable standings={t.standings} />
        )}
      </Panel>

      <div className="ar-split">
        <Panel title="Crosstable" subtitle="Row participant's points against each column participant, both colours combined.">
          {(t.crosstable ?? []).length === 0 ? (
            <EmptyState compact title="No finished games yet" />
          ) : (
            <Crosstable t={t} />
          )}
        </Panel>
        <Panel title="Recent games" subtitle="Newest first" flush>
          {(t.crosstable ?? []).length === 0 ? (
            <EmptyState compact title="No finished games yet" />
          ) : (
            <RecentGames tournament={t} />
          )}
        </Panel>
      </div>

      <Dialog
        open={confirmCancel}
        onClose={() => setConfirmCancel(false)}
        title="Cancel this tournament?"
        description="Games in progress are stopped. Finished games and standings are kept."
        size="sm"
        footer={
          <>
            <Button variant="ghost" onClick={() => setConfirmCancel(false)}>
              Keep running
            </Button>
            <Button variant="danger" loading={cancel.isPending} onClick={() => cancel.mutate()}>
              Cancel tournament
            </Button>
          </>
        }
      />
    </div>
  );
}
