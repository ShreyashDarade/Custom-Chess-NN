import { useState } from "react";
import type { BoardArrow } from "@/components/board/Board";
import type { MoveSuggestion, MoveSuggestionRequest } from "@/api/types";
import { readStorage, STORAGE_KEYS, writeStorage } from "@/lib/storage";

/** Settings of the AI coach that suggests a move for every position in two-player games. */
export interface CoachSettings {
  enabled: boolean;
  profile_id: string;
  personality: string;
  model_id: string;
  /** null = tier default */
  elo: number | null;
}

export const DEFAULT_COACH: CoachSettings = {
  enabled: true,
  profile_id: "advanced",
  personality: "",
  model_id: "",
  elo: null,
};

export function isCoachSettings(v: unknown): v is CoachSettings {
  if (typeof v !== "object" || v === null) return false;
  const o = v as Record<string, unknown>;
  return typeof o.enabled === "boolean" && typeof o.profile_id === "string" && typeof o.personality === "string";
}

export function readCoach(): CoachSettings {
  return { ...DEFAULT_COACH, ...readStorage(STORAGE_KEYS.coach, DEFAULT_COACH, isCoachSettings) };
}

export function writeCoach(c: CoachSettings): void {
  writeStorage(STORAGE_KEYS.coach, c);
}

export function useCoachSettings(): [CoachSettings, (patch: Partial<CoachSettings>) => void] {
  const [coach, setCoach] = useState<CoachSettings>(readCoach);
  const update = (patch: Partial<CoachSettings>) => {
    setCoach((prev) => {
      const next = { ...prev, ...patch };
      writeStorage(STORAGE_KEYS.coach, next);
      return next;
    });
  };
  return [coach, update];
}

export function suggestionRequest(
  fen: string,
  coach: CoachSettings,
  startFen: string | null | undefined,
  history: string[],
): MoveSuggestionRequest {
  return {
    fen,
    profile_id: coach.profile_id || undefined,
    personality: coach.personality || undefined,
    model_id: coach.model_id || undefined,
    elo: coach.elo ?? undefined,
    start_fen: startFen || undefined,
    uci_history: history,
  };
}

/** Stable cache key: the position plus everything that changes the coach's answer. */
export function suggestionKey(req: MoveSuggestionRequest): string {
  return [req.fen, req.profile_id ?? "", req.personality ?? "", req.model_id ?? "", req.elo ?? ""].join("|");
}

/** Arrows for the board: the suggested move strongest, then up to two alternatives weighted by probability. */
export function suggestionArrows(s: MoveSuggestion | undefined): BoardArrow[] {
  if (!s || s.uci.length < 4) return [];
  const cands = s.insight.candidates;
  const top = Math.max(...cands.map((c) => c.probability), 1e-6);
  const alts = cands
    .filter((c) => c.uci !== s.uci && c.uci.length >= 4 && c.probability >= 0.1 * top)
    .slice(0, 2)
    .map((c) => ({ from: c.uci.slice(0, 2), to: c.uci.slice(2, 4), tone: "alt" as const, weight: c.probability / top }));
  return [{ from: s.uci.slice(0, 2), to: s.uci.slice(2, 4), tone: "primary" as const, weight: 1 }, ...alts];
}
