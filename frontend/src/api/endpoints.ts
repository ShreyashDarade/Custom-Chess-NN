import { http } from "./client";
import type {
  CreateGameRequest,
  CreatePlayerRequest,
  EvolutionConfig,
  GameAnalysis,
  GameList,
  GameListQuery,
  GameState,
  HardwareStats,
  Health,
  HumanTrainingConfig,
  ImportPgnRequest,
  JobStatus,
  ListJobsResponse,
  ListModelsResponse,
  ListRunsResponse,
  OpeningExplorer,
  OpponentCatalog,
  Player,
  PlayerStats,
  PositionAnalysis,
  PositionAnalysisRequest,
  MoveSuggestion,
  MoveSuggestionRequest,
  Puzzle,
  PuzzleAttemptRequest,
  PuzzleAttemptResponse,
  PuzzleTheme,
  RatingPoint,
  RunDetail,
  RunStatus,
  Tournament,
  TournamentConfig,
  Color,
} from "./types";

const enc = encodeURIComponent;

export const systemApi = {
  health: (signal?: AbortSignal) => http.get<Health>("/api/health", undefined, signal),
};

export const catalogApi = {
  opponents: () => http.get<OpponentCatalog>("/api/opponents"),
  models: () => http.get<ListModelsResponse>("/api/models"),
  setDefaultModel: (model_id: string) => http.post<ListModelsResponse>("/api/models/default", { model_id }),
};

export const playersApi = {
  list: () => http.get<Player[]>("/api/players"),
  get: (id: string) => http.get<Player>(`/api/players/${enc(id)}`),
  create: (body: CreatePlayerRequest) => http.post<Player>("/api/players", body),
  stats: (id: string) => http.get<PlayerStats>(`/api/players/${enc(id)}/stats`),
  ratingHistory: (id: string) => http.get<RatingPoint[]>(`/api/players/${enc(id)}/rating-history`),
};

export const gamesApi = {
  create: (body: CreateGameRequest) => http.post<GameState>("/api/games", body),
  list: (q: GameListQuery) => http.get<GameList>("/api/games", { ...q }),
  get: (id: string) => http.get<GameState>(`/api/games/${enc(id)}`),
  move: (id: string, uci: string) => http.post<GameState>(`/api/games/${enc(id)}/moves`, { uci }),
  resign: (id: string, color?: Color) =>
    http.post<GameState>(`/api/games/${enc(id)}/resign`, color ? { color } : {}),
  offerDraw: (id: string) => http.post<GameState>(`/api/games/${enc(id)}/draw`),
  abort: (id: string) => http.post<GameState>(`/api/games/${enc(id)}/abort`),
  pgn: (id: string) => http.text(`/api/games/${enc(id)}/pgn`),
  pgnUrl: (id: string) => `/api/games/${enc(id)}/pgn`,
  importPgn: (body: ImportPgnRequest) => http.post<GameState[]>("/api/games/import", body),
};

export const analysisApi = {
  position: (body: PositionAnalysisRequest) => http.post<PositionAnalysis>("/api/analysis/position", body),
  suggest: (body: MoveSuggestionRequest) => http.post<MoveSuggestion>("/api/analysis/suggest", body),
  analyseGame: (id: string, depth?: number) =>
    http.post<GameAnalysis>(`/api/games/${enc(id)}/analysis`, depth ? { depth } : {}),
  getGameAnalysis: (id: string) => http.get<GameAnalysis>(`/api/games/${enc(id)}/analysis`),
};

export const openingsApi = {
  explore: (fen: string) => http.get<OpeningExplorer>("/api/openings/explore", { fen }),
};

export const puzzlesApi = {
  next: (player_id?: string, theme?: string) => http.get<Puzzle>("/api/puzzles/next", { player_id, theme }),
  themes: () => http.get<PuzzleTheme[]>("/api/puzzles/themes"),
  attempt: (id: string, body: PuzzleAttemptRequest) =>
    http.post<PuzzleAttemptResponse>(`/api/puzzles/${enc(id)}/attempt`, body),
};

export const arenaApi = {
  list: () => http.get<Tournament[]>("/api/arena/tournaments"),
  get: (id: string) => http.get<Tournament>(`/api/arena/tournaments/${enc(id)}`),
  create: (body: TournamentConfig) => http.post<Tournament>("/api/arena/tournaments", body),
  cancel: (id: string) => http.post<Tournament>(`/api/arena/tournaments/${enc(id)}/cancel`),
};

export type RunAction = "pause" | "resume" | "stop" | "save";

export const trainingApi = {
  defaultConfig: () => http.get<EvolutionConfig>("/api/training/config/default"),
  runs: () => http.get<ListRunsResponse>("/api/training/runs"),
  startRun: (body: Partial<EvolutionConfig>) => http.post<RunStatus>("/api/training/runs", body),
  run: (id: string) => http.get<RunDetail>(`/api/training/runs/${enc(id)}`),
  runAction: (id: string, action: RunAction) => http.post<RunStatus>(`/api/training/runs/${enc(id)}/${action}`),
  hardware: () => http.get<HardwareStats>("/api/training/hardware"),
  startHumanJob: (body: HumanTrainingConfig) => http.post<JobStatus>("/api/training/human-jobs", body),
  jobs: () => http.get<ListJobsResponse>("/api/training/jobs"),
  job: (id: string) => http.get<JobStatus>(`/api/training/jobs/${enc(id)}`),
};
