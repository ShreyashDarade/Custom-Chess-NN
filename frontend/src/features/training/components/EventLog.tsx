import type { RunEvent } from "@/api/types";
import { Badge, EmptyState, Panel, type Tone } from "@/components/ui";
import { humanize } from "@/lib/format";

const KIND_TONE: Record<string, Tone> = {
  champion_changed: "brass",
  generation_complete: "success",
  member_updated: "accent",
  status: "neutral",
  match_batch: "neutral",
  log: "neutral",
};

const timeFmt = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });

function describe(e: RunEvent): string {
  if (e.message) return e.message;
  if (e.generation) return `Generation ${e.generation.generation} complete · best Elo ${Math.round(e.generation.best_elo)}`;
  if (e.member) return `${e.member.member_id} · Elo ${Math.round(e.member.elo)}`;
  if (e.status) return `${humanize(e.status.phase)} · ${Math.round(e.status.phase_progress * 100)}%`;
  return "";
}

export function EventLog({ events, live }: { events: RunEvent[]; live: boolean }) {
  return (
    <Panel title="Live events" subtitle={live ? "Streaming from the ML service" : "Waiting for the event stream"} flush>
      {events.length === 0 ? (
        <EmptyState compact title="No events received yet">
          Events stream in while this page is open.
        </EmptyState>
      ) : (
        <ol className="tr-events" aria-live="off">
          {events.map((e, i) => (
            <li key={`${e.ts_ms}-${i}`}>
              <time className="num faint" dateTime={new Date(e.ts_ms || 0).toISOString()}>
                {e.ts_ms ? timeFmt.format(new Date(e.ts_ms)) : "—"}
              </time>
              <Badge tone={KIND_TONE[e.kind] ?? "neutral"}>{humanize(e.kind)}</Badge>
              <span className="tr-events__msg">{describe(e)}</span>
            </li>
          ))}
        </ol>
      )}
    </Panel>
  );
}
