import { useQuery } from "@tanstack/react-query";
import { useNavigate } from "react-router";
import { Crosshair, FileUp, Gauge, Puzzle, Swords, Target, Trophy, TriangleAlert } from "lucide-react";
import { catalogApi, playersApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import { useHealth } from "@/app/health";
import { usePlayer } from "@/app/player";
import { Button, EmptyState, ErrorState, KpiTile, LoadingState, PageHeader, Panel, Skeleton } from "@/components/ui";
import { fmtDec, fmtInt, fmtPct } from "@/lib/format";
import { useDocumentTitle, useNow } from "@/lib/hooks";
import { PlayerWelcome } from "./PlayerWelcome";
import { RatingChart } from "./RatingChart";
import { PerformanceBars } from "./PerformanceBars";
import { FormPanel } from "./FormPanel";
import { GameHistory } from "./GameHistory";
import { personalityBars, profileBars } from "./dashboardTransforms";
import "./dashboard.css";

function KpiSkeleton() {
  return (
    <div className="kpi-grid" aria-hidden="true">
      {Array.from({ length: 6 }, (_, i) => (
        <div key={i} className="kpi">
          <Skeleton width={80} height={12} />
          <Skeleton width={70} height={26} />
          <Skeleton width={110} height={11} />
        </div>
      ))}
    </div>
  );
}

export default function DashboardPage() {
  const { playerId, player, isLoading } = usePlayer();
  const { mlUp } = useHealth();
  const navigate = useNavigate();
  const now = useNow(60000);
  useDocumentTitle(player ? `${player.name} · Dashboard` : "Dashboard");

  const stats = useQuery({
    queryKey: qk.playerStats(playerId ?? ""),
    queryFn: () => playersApi.stats(playerId!),
    enabled: !!playerId,
  });
  const history = useQuery({
    queryKey: qk.ratingHistory(playerId ?? ""),
    queryFn: () => playersApi.ratingHistory(playerId!),
    enabled: !!playerId,
  });
  const catalog = useQuery({ queryKey: qk.opponents, queryFn: catalogApi.opponents, enabled: mlUp && !!playerId, staleTime: 60000 });

  if (!playerId) return <PlayerWelcome now={now} />;
  if (isLoading && !player) return <LoadingState label="Loading player" />;

  const tierLabel = (id: string) => catalog.data?.tiers.find((t) => t.id === id)?.label ?? id.charAt(0).toUpperCase() + id.slice(1);
  const persLabel = (id: string) =>
    id === "default" ? "Balanced" : (catalog.data?.personalities.find((p) => p.id === id)?.label ?? id.replace(/_/g, " "));

  const s = stats.data;
  const p = s?.player ?? player;

  const actions = (
    <>
      <Button variant="primary" icon={<Swords size={15} />} onClick={() => navigate("/play")} disabled={!mlUp} title={mlUp ? undefined : "The ML service is unavailable"}>
        New game
      </Button>
      <Button icon={<Puzzle size={15} />} onClick={() => navigate("/puzzles")}>
        Puzzles
      </Button>
      <Button icon={<FileUp size={15} />} onClick={() => navigate("/analysis")}>
        Import PGN
      </Button>
    </>
  );

  return (
    <div className="stack stack--lg">
      <PageHeader
        eyebrow="Dashboard"
        title={p?.name ?? "Player"}
        description={
          p ? (
            <span className="db-header-meta num">
              <span>
                Rating <strong>{fmtInt(p.rating)}</strong>
                <span className="faint"> ± {fmtInt(p.rating_deviation)}</span>
              </span>
              <span>
                Puzzles <strong>{fmtInt(p.puzzle_rating)}</strong>
              </span>
              <span>
                <strong>{fmtInt(p.games_played)}</strong> games played
              </span>
            </span>
          ) : undefined
        }
        actions={actions}
      />

      {stats.isPending ? (
        <KpiSkeleton />
      ) : stats.isError ? (
        <Panel>
          <ErrorState compact error={stats.error} title="Couldn't load your statistics" onRetry={() => stats.refetch()} />
        </Panel>
      ) : (
        <div className="kpi-grid">
          <KpiTile label="Games" icon={<Swords size={14} />} value={fmtInt(s!.games)} sub={`${s!.wins}W · ${s!.draws}D · ${s!.losses}L`} />
          <KpiTile
            label="Win rate"
            icon={<Trophy size={14} />}
            value={s!.games ? fmtPct(s!.win_rate) : "—"}
            sub={s!.games ? `draw ${fmtPct(s!.draw_rate)} · loss ${fmtPct(s!.loss_rate)}` : "no finished games"}
          />
          <KpiTile
            label="Accuracy"
            icon={<Target size={14} />}
            value={s!.accuracy === null ? "—" : `${fmtDec(s!.accuracy, 1)}%`}
            sub="analysed games"
          />
          <KpiTile label="Avg centipawn loss" icon={<Gauge size={14} />} value={s!.avg_acpl === null ? "—" : fmtDec(s!.avg_acpl, 1)} sub="lower is better" />
          <KpiTile
            label="Blunder rate"
            icon={<TriangleAlert size={14} />}
            value={s!.blunder_rate === null ? "—" : fmtPct(s!.blunder_rate, 1)}
            sub="of analysed moves"
          />
          <KpiTile
            label="Puzzles solved"
            icon={<Crosshair size={14} />}
            value={`${fmtInt(s!.puzzles.solved)}`}
            sub={`of ${fmtInt(s!.puzzles.attempted)} · rating ${fmtInt(s!.puzzles.rating)}`}
          />
        </div>
      )}

      <div className="db-grid">
        <div className="db-grid__wide">
          {history.isError ? (
            <Panel title="Rating progression">
              <ErrorState compact error={history.error} onRetry={() => history.refetch()} />
            </Panel>
          ) : (
            <RatingChart points={history.data} loading={history.isPending} />
          )}
        </div>
        {s ? (
          <FormPanel stats={s} />
        ) : (
          <Panel title="Form">{stats.isPending ? <LoadingState compact /> : <EmptyState compact title="No data" />}</Panel>
        )}
      </div>

      {s && (
        <div className="grid-2">
          <Panel title="By skill tier" subtitle="Your score against each AI tier">
            {s.by_profile.length === 0 ? (
              <EmptyState compact title="No games against AI yet" />
            ) : (
              <PerformanceBars bars={profileBars(s, tierLabel)} label="Score by skill tier" />
            )}
          </Panel>
          <Panel title="By personality" subtitle="Your score against each AI style">
            {s.by_personality.length === 0 ? (
              <EmptyState compact title="No games against AI yet" />
            ) : (
              <PerformanceBars bars={personalityBars(s, persLabel)} label="Score by personality" />
            )}
          </Panel>
        </div>
      )}

      <GameHistory playerId={playerId} />
    </div>
  );
}
