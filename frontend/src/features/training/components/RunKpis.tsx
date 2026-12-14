import { Boxes, Clock, Crown, Layers, Network, Swords } from "lucide-react";
import type { GenerationSummary, RunStatus } from "@/api/types";
import { Sparkline } from "@/components/charts";
import { KpiTile } from "@/components/ui";
import { fmtCompact, fmtDuration, fmtInt, shortId } from "@/lib/format";
import { useNow } from "@/lib/hooks";
import { isRunActive, liveElapsedSec } from "../transforms";

export function RunKpis({ status, generations }: { status: RunStatus; generations: GenerationSummary[] }) {
  const active = isRunActive(status.state);
  const now = useNow(1000, status.state === "running");
  const elapsed = liveElapsedSec(status.elapsed_sec, status.updated_at_ms, status.state === "running", now);
  const champTrend = generations.map((g) => g.champion_elo).filter((v) => v > 0);
  const gamesTrend = generations.map((g) => g.games_played);
  return (
    <div className="kpi-grid">
      <KpiTile icon={<Network size={13} />} label="Networks trained" value={fmtInt(status.models_trained)} sub="All members ever created" />
      <KpiTile
        icon={<Layers size={13} />}
        label="Generation"
        value={
          <>
            {fmtInt(status.current_generation)}
            <span className="tr-kpi-of"> / {status.total_generations ? fmtInt(status.total_generations) : "∞"}</span>
          </>
        }
        sub={status.total_generations ? "Max generations" : "Open-ended (until plateau)"}
      />
      <KpiTile icon={<Boxes size={13} />} label="Active models" value={fmtInt(status.active_members)} sub="Current population" />
      <KpiTile
        icon={<Swords size={13} />}
        label="Games completed"
        value={fmtCompact(status.games_completed)}
        trend={gamesTrend.length > 1 ? <Sparkline values={gamesTrend} label="Games per generation" /> : undefined}
      />
      <KpiTile
        tone="brass"
        icon={<Crown size={13} />}
        label="Champion"
        value={status.champion_elo ? fmtInt(status.champion_elo) : "—"}
        sub={status.champion_id ? <span className="mono">{shortId(status.champion_id, 14)}</span> : "No champion yet"}
        trend={champTrend.length > 1 ? <Sparkline values={champTrend} label="Champion Elo by generation" /> : undefined}
      />
      <KpiTile
        icon={<Clock size={13} />}
        label="Elapsed"
        value={<span className="num">{fmtDuration(elapsed)}</span>}
        sub={active ? "Running" : "Paused or finished"}
      />
    </div>
  );
}
