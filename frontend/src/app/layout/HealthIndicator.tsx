import { Popover, StatusDot } from "@/components/ui";
import { useHealth } from "../health";

function Row({ label, ok, detail }: { label: string; ok: boolean | null; detail?: string }) {
  return (
    <li className="health-row">
      <StatusDot tone={ok === null ? "idle" : ok ? "good" : "bad"} />
      <span className="health-row__label">{label}</span>
      <span className="health-row__detail">{ok === null ? "unknown" : ok ? (detail ?? "online") : (detail ?? "offline")}</span>
    </li>
  );
}

export function HealthIndicator() {
  const { health, serverUp, pending, mlUp, stockfishUp } = useHealth();
  const tone = pending ? "idle" : !serverUp ? "bad" : health?.status === "ok" ? "good" : "warn";
  const summary = pending
    ? "Checking…"
    : !serverUp
      ? "Server offline"
      : health?.status === "ok"
        ? "All systems normal"
        : "Degraded";
  return (
    <Popover
      triggerLabel={`System status: ${summary}`}
      triggerClassName="topbar-chip"
      trigger={
        <>
          <StatusDot tone={tone} pulse={tone === "warn"} />
          <span className="topbar-chip__text">{summary}</span>
        </>
      }
    >
      <div className="health-pop">
        <p className="section-label">System status</p>
        <ul className="health-list">
          <Row label="API server" ok={pending ? null : serverUp} detail={health ? `v${health.version}` : undefined} />
          <Row label="Database" ok={pending ? null : serverUp} detail={health?.database} />
          <Row
            label="ML service"
            ok={pending || !serverUp ? null : mlUp}
            detail={mlUp ? health?.ml_service.device : (health?.ml_service.error ?? "offline")}
          />
          <Row
            label="Stockfish"
            ok={pending || !serverUp ? null : stockfishUp}
            detail={stockfishUp ? (health?.stockfish.name ?? "available") : "not installed"}
          />
        </ul>
        {health?.ml_service.default_model_id && (
          <p className="health-pop__foot faint">
            Default model <span className="mono">{health.ml_service.default_model_id}</span>
          </p>
        )}
      </div>
    </Popover>
  );
}
