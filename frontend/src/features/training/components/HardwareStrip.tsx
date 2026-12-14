import { Cpu, Gauge, HardDrive, MemoryStick, Zap } from "lucide-react";
import type { HardwareStats } from "@/api/types";
import { Skeleton } from "@/components/ui";
import { fmtBytesMb, fmtCompact, fmtDec } from "@/lib/format";

/** One-line hardware snapshot for the training overview. */
export function HardwareStrip({ hw, loading, error }: { hw: HardwareStats | null | undefined; loading?: boolean; error?: boolean }) {
  if (loading && !hw)
    return (
      <div className="tr-hwstrip" aria-busy="true">
        <Skeleton height={14} width="60%" />
      </div>
    );
  if (!hw)
    return (
      <div className="tr-hwstrip tr-hwstrip--empty">
        {error ? "Hardware stats unavailable (ML service offline)" : "No hardware stats yet"}
      </div>
    );
  const memFrac = hw.memory_total_mb > 0 ? hw.memory_used_mb / hw.memory_total_mb : 0;
  return (
    <dl className="tr-hwstrip" aria-label="Hardware utilisation">
      <div>
        <dt>
          <HardDrive size={13} aria-hidden="true" /> Device
        </dt>
        <dd className="mono">{hw.device || "—"}</dd>
      </div>
      <div>
        <dt>
          <Cpu size={13} aria-hidden="true" /> CPU
        </dt>
        <dd className="num">
          {fmtDec(hw.cpu_percent)}%<span className="faint"> · {hw.cpu_count} cores</span>
        </dd>
      </div>
      <div>
        <dt>
          <MemoryStick size={13} aria-hidden="true" /> Memory
        </dt>
        <dd className="num">
          {fmtBytesMb(hw.memory_used_mb)} / {fmtBytesMb(hw.memory_total_mb)}
          <span className="faint"> · {Math.round(memFrac * 100)}%</span>
        </dd>
      </div>
      <div>
        <dt>
          <Gauge size={13} aria-hidden="true" /> Positions/s
        </dt>
        <dd className="num">{fmtCompact(hw.positions_per_sec)}</dd>
      </div>
      <div>
        <dt>
          <Zap size={13} aria-hidden="true" /> Games/s
        </dt>
        <dd className="num">{fmtDec(hw.games_per_sec, 2)}</dd>
      </div>
    </dl>
  );
}
