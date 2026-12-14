import type { HardwareStats } from "@/api/types";
import { EmptyState, Panel } from "@/components/ui";
import { fmtBytesMb, fmtCompact, fmtDec } from "@/lib/format";
import { Meter } from "./Meter";

export function HardwarePanel({ hw, live }: { hw: HardwareStats | null | undefined; live: boolean }) {
  return (
    <Panel title="Hardware" subtitle={live ? "Live, every 4 s" : "Last snapshot from the run"}>
      {!hw ? (
        <EmptyState compact title="No hardware stats">
          The ML service hasn't reported utilisation yet.
        </EmptyState>
      ) : (
        <div className="stack">
          <Meter label="CPU" value={hw.cpu_percent} max={100} display={`${fmtDec(hw.cpu_percent)}%`} />
          <Meter
            label="System memory"
            value={hw.memory_used_mb}
            max={hw.memory_total_mb}
            display={`${fmtBytesMb(hw.memory_used_mb)} / ${fmtBytesMb(hw.memory_total_mb)}`}
          />
          <Meter
            label="Process RSS"
            value={hw.process_rss_mb}
            max={hw.memory_total_mb}
            display={fmtBytesMb(hw.process_rss_mb)}
          />
          <dl className="kv">
            <dt>Device</dt>
            <dd className="mono">{hw.device || "—"}</dd>
            <dt>CPU cores</dt>
            <dd>{hw.cpu_count || "—"}</dd>
            <dt>Torch threads</dt>
            <dd>{hw.torch_threads || "—"}</dd>
            <dt>Accelerator memory</dt>
            <dd>{fmtBytesMb(hw.accelerator_memory_mb)}</dd>
            <dt>Positions / s</dt>
            <dd>{fmtCompact(hw.positions_per_sec)}</dd>
            <dt>Games / s</dt>
            <dd>{fmtDec(hw.games_per_sec, 2)}</dd>
          </dl>
        </div>
      )}
    </Panel>
  );
}
