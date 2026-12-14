import type { TournamentStatus } from "@/api/types";
import type { Tone } from "@/components/ui";

export const TOURNAMENT_STATUS: Record<TournamentStatus, { label: string; tone: Tone }> = {
  running: { label: "Running", tone: "accent" },
  finished: { label: "Finished", tone: "success" },
  cancelled: { label: "Cancelled", tone: "neutral" },
  failed: { label: "Failed", tone: "danger" },
};

export function statusInfo(s: string): { label: string; tone: Tone } {
  return TOURNAMENT_STATUS[s as TournamentStatus] ?? { label: s, tone: "neutral" };
}
