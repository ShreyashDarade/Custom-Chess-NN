import type { GameListQuery } from "./types";

/** Centralised react-query keys so invalidation stays consistent across features. */
export const qk = {
  health: ["health"] as const,
  opponents: ["opponents"] as const,
  models: ["models"] as const,
  players: ["players"] as const,
  player: (id: string) => ["players", id] as const,
  playerStats: (id: string) => ["players", id, "stats"] as const,
  ratingHistory: (id: string) => ["players", id, "rating-history"] as const,
  games: (q: GameListQuery) => ["games", "list", q] as const,
  gamesAll: ["games", "list"] as const,
  game: (id: string) => ["games", "detail", id] as const,
  gameAnalysis: (id: string) => ["games", "analysis", id] as const,
  positionAnalysis: (key: string) => ["analysis", "position", key] as const,
  suggestion: (key: string) => ["analysis", "suggest", key] as const,
  explorer: (fen: string) => ["openings", fen] as const,
  puzzleThemes: ["puzzles", "themes"] as const,
  tournaments: ["arena", "list"] as const,
  tournament: (id: string) => ["arena", "detail", id] as const,
  trainingDefaults: ["training", "defaults"] as const,
  runs: ["training", "runs"] as const,
  run: (id: string) => ["training", "run", id] as const,
  hardware: ["training", "hardware"] as const,
  jobs: ["training", "jobs"] as const,
  job: (id: string) => ["training", "job", id] as const,
};
