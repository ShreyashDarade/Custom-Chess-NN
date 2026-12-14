/** Typed, exception-safe localStorage access (private mode / SSR safe). */
export function readStorage<T>(key: string, fallback: T, validate?: (v: unknown) => v is T): T {
  try {
    const raw = window.localStorage.getItem(key);
    if (raw === null) return fallback;
    const parsed: unknown = JSON.parse(raw);
    if (validate && !validate(parsed)) return fallback;
    return parsed as T;
  } catch {
    return fallback;
  }
}

export function writeStorage(key: string, value: unknown): void {
  try {
    if (value === undefined || value === null) window.localStorage.removeItem(key);
    else window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* quota / private mode */
  }
}

export const STORAGE_KEYS = {
  playerId: "chess.playerId",
  theme: "chess.theme",
  boardTheme: "chess.boardTheme",
  sidebarCollapsed: "chess.sidebarCollapsed",
  showCoords: "chess.showCoords",
  lastGameSetup: "chess.lastGameSetup",
  coach: "chess.coach",
  puzzleStreak: "chess.puzzleStreak",
} as const;
