# HTTP + WebSocket API (Rust `chess-server`)

Base URL: `http://127.0.0.1:8080`. All bodies are JSON (`Content-Type: application/json`) unless noted.
Field names are `snake_case`. Timestamps are unix epoch **milliseconds**. Colors are `"white" | "black"`.

Errors use one shape with an HTTP status code of 400, 404, 409, 422, 502 (ML service unreachable) or 500:

```json
{ "error": { "code": "illegal_move", "message": "e2e5 is not legal in this position" } }
```

Error codes: `bad_request`, `not_found`, `illegal_move`, `not_your_turn`, `game_over`, `ml_unavailable`,
`stockfish_unavailable`, `conflict`, `internal`.

---

## 1. System

| Method | Path | Response |
|---|---|---|
| GET | `/api/health` | `Health` |

```ts
type Health = {
  status: "ok" | "degraded";
  version: string;
  database: "postgres" | "sqlite";
  ml_service: { status: "up" | "down"; device?: string; default_model_id?: string; error?: string };
  stockfish: { available: boolean; name?: string };
};
```

## 2. Opponents and models (proxied to the ML service; JSON = proto messages, see `proto/chess/ml/v1/ml_service.proto`)

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/api/opponents` | | `OpponentCatalog` (proto) |
| GET | `/api/models` | | `ListModelsResponse` (proto) |
| POST | `/api/models/default` | `{ "model_id": string }` | `ListModelsResponse` |

## 3. Players

```ts
type Player = {
  id: string; name: string;
  rating: number; rating_deviation: number;       // Glicko-2 rating used for matchmaking/calibration
  puzzle_rating: number;
  games_played: number; created_at: number;
};
type PlayerStats = {
  player: Player;
  games: number; wins: number; draws: number; losses: number;
  win_rate: number; draw_rate: number; loss_rate: number;
  as_white: { games: number; score: number }; as_black: { games: number; score: number };
  avg_acpl: number | null;            // from analysed games only
  accuracy: number | null;            // 0..100
  blunder_rate: number | null;        // blunders per analysed move
  puzzles: { attempted: number; solved: number; rating: number };
  by_profile: { profile_id: string; games: number; score: number }[];
  by_personality: { personality: string; games: number; score: number }[];
  recent_form: ("win" | "draw" | "loss")[];         // last 10, newest first
};
type RatingPoint = { ts: number; rating: number; game_id: string | null; kind: "game" | "puzzle" | "initial" };
```

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/api/players` | `{ "name": string }` | `Player` (201) |
| GET | `/api/players` | | `Player[]` |
| GET | `/api/players/:id` | | `Player` |
| GET | `/api/players/:id/stats` | | `PlayerStats` |
| GET | `/api/players/:id/rating-history` | | `RatingPoint[]` (oldest first) |

## 4. Games

```ts
type Side = {
  kind: "human" | "ai";
  name: string;
  player_id: string | null;       // human only
  profile_id: string | null;      // ai only: beginner|casual|intermediate|advanced|expert|master
  personality: string | null;     // ai only
  model_id: string | null;        // ai only ("" / null = default model)
  elo: number;                    // human rating or AI conditioning Elo
};
type MoveRecord = {
  ply: number;                    // 1-based
  uci: string; san: string;
  fen_after: string;
  color: "white" | "black";
  clock_ms: number | null;        // mover's remaining clock after the move
  think_ms: number;               // wall time spent on the move
};
type AiInsight = {                // last AI decision, straight from SelectMoveResponse
  candidates: { uci: string; san: string; probability: number; prior: number; q_value: number; visits: number }[];
  eval: { win: number; draw: number; loss: number; expected_score: number };
  think_time_ms: number; decision_source: string; model_id: string; inference_ms: number;
};
type GameState = {
  id: string;
  mode: "human_vs_ai" | "ai_vs_ai" | "human_vs_human" | "imported";
  status: "active" | "finished" | "aborted";
  result: "1-0" | "0-1" | "1/2-1/2" | "*";
  termination: null | "checkmate" | "stalemate" | "resignation" | "timeout" | "threefold_repetition"
             | "fifty_move_rule" | "insufficient_material" | "agreement" | "aborted" | "max_plies";
  white: Side; black: Side;
  start_fen: string; fen: string;
  turn: "white" | "black";
  in_check: boolean;
  legal_moves: string[];          // UCI; empty when not active
  moves: MoveRecord[];
  clock: null | { base_ms: number; increment_ms: number; white_ms: number; black_ms: number;
                  running: "white" | "black" | null; server_ts: number };
  ai_thinking: boolean;
  last_ai: AiInsight | null;
  opening: { eco: string; name: string } | null;
  tournament_id: string | null;
  has_analysis: boolean;
  created_at: number; updated_at: number;
};
type GameSummary = Pick<GameState, "id" | "mode" | "status" | "result" | "termination" | "white" | "black"
  | "opening" | "created_at" | "updated_at"> & { ply_count: number; has_analysis: boolean };
```

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/api/games` | `CreateGame` | `GameState` (201) |
| GET | `/api/games?player_id=&status=&mode=&limit=50&offset=0` | | `{ games: GameSummary[]; total: number }` |
| GET | `/api/games/:id` | | `GameState` |
| POST | `/api/games/:id/moves` | `{ "uci": string }` (promotion as 5th char, e.g. `e7e8q`) | `GameState` |
| POST | `/api/games/:id/resign` | `{ "color"?: "white" \| "black" }` | `GameState` |
| POST | `/api/games/:id/draw` | | `GameState` (AI accepts if its expected score is in 0.40..0.60 and ply ≥ 40, else 409 `conflict`) |
| POST | `/api/games/:id/abort` | | `GameState` (only before ply 2) |
| GET | `/api/games/:id/pgn` | | `text/plain` PGN (`Content-Disposition: attachment`) |
| POST | `/api/games/import` | `{ "pgn": string; "player_id"?: string }` | `GameState[]` (one per game in the PGN; 201) |

```ts
type CreateGame = {
  mode: "human_vs_ai" | "ai_vs_ai" | "human_vs_human";
  player_id?: string;                       // required for human_vs_ai
  human_color?: "white" | "black" | "random";   // human_vs_ai, default "white"
  ai?: AiSpec;                              // human_vs_ai opponent
  white_ai?: AiSpec; black_ai?: AiSpec;     // ai_vs_ai
  time_control?: { base_ms: number; increment_ms: number } | null;   // null = untimed
  start_fen?: string;
};
type AiSpec = { profile_id: string; personality?: string; model_id?: string; elo?: number };
```

Move flow: `POST /moves` validates the move in Rust (`chess-core`), applies it, persists it and returns the new
state with `ai_thinking: true`. The AI reply is computed asynchronously through gRPC `SelectMove`. The server holds
the reply back by a human-like delay, `clamp(think_time_ms, 250, 2500)`, unless the clock is low, then pushes it
over the game WebSocket. AI-vs-AI games run their loop server-side. Clocks are server-authoritative, and flag-fall is
detected server-side. When a `human_vs_ai` game finishes, the server updates the player's Glicko-2 rating and calls
`ReportGameResult`.

## 5. Analysis (Stockfish in Rust + neural "human-likeness" via gRPC)

```ts
type PositionAnalysis = {
  fen: string;
  stockfish: null | { depth: number; best_move: string; best_move_san: string;
    lines: { multipv: number; cp: number | null; mate: number | null; pv_uci: string[]; pv_san: string[] }[] };
  // cp/mate are from WHITE's point of view
  neural: null | { top_moves: { uci: string; san: string; probability: number }[];
    eval: { win: number; draw: number; loss: number; expected_score: number };   // side to move
    predicted_elo: number; model_id: string };
};
type MoveClass = "book" | "best" | "excellent" | "good" | "inaccuracy" | "mistake" | "blunder";
type GameAnalysis = {
  game_id: string; depth: number; created_at: number;
  moves: { ply: number; color: "white" | "black"; san: string; uci: string;
    cp_before: number | null; cp_after: number | null;   // white POV, mate mapped to ±10000
    cp_loss: number; classification: MoveClass;
    best_move_uci: string; best_move_san: string;
    human_probability: number | null; human_rank: number | null }[];
  summary: Record<"white" | "black", { acpl: number; accuracy: number; blunders: number; mistakes: number;
    inaccuracies: number; human_likeness: number | null }>;
};
```

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/api/analysis/position` | `{ fen: string; depth?: number (default 14); multipv?: number (default 3); elo?: number; personality?: string; model_id?: string }` | `PositionAnalysis` |
| POST | `/api/games/:id/analysis` | `{ depth?: number (default 12) }` | `GameAnalysis` (computed synchronously and persisted) |
| GET | `/api/games/:id/analysis` | | `GameAnalysis` or 404 |
| POST | `/api/analysis/suggest` | `{ fen: string; profile_id?: string (default "intermediate"); personality?: string; model_id?: string; elo?: number; start_fen?: string; uci_history?: string[] }` | `MoveSuggestion` |

`MoveSuggestion = { fen: string; uci: string; san: string; profile_id: string; insight: AiInsight }`. This is the
two-player coach: the tier's own move selector (same policy, personality and search as an AI opponent) in
**coach mode**, which always runs the blunder check and returns the most probable safe move instead of sampling.
It returns 502 `ml_unavailable` when the ML service is down.

Classification by centipawn loss (mover POV, after win-probability capping): best = the engine move;
excellent < 10; good < 50; inaccuracy < 100; mistake < 250; blunder ≥ 250. `accuracy` uses Lichess's
win%-based accuracy formula.

## 6. Openings

```ts
type OpeningExplorer = {
  fen: string;
  opening: { eco: string; name: string } | null;
  total_games: number;
  moves: { uci: string; san: string; games: number; white_win_rate: number; draw_rate: number;
           black_win_rate: number; avg_elo: number }[];
};
```
| GET | `/api/openings/explore?fen=<urlencoded FEN>` | | `OpeningExplorer` (positions keyed by the first 4 FEN fields; data from `data/processed/opening_tree.json`, built by the ML pipeline from human games) |

## 7. Puzzles

```ts
type Puzzle = { id: string; fen: string; moves: string[]; rating: number; themes: string[] };
// Lichess convention: moves[0] is the opponent's setup move, applied first; the solver plays moves[1], [3], ...
```
| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/api/puzzles/next?player_id=&theme=` | | `Puzzle` (rating near the player's puzzle rating, not solved before) |
| GET | `/api/puzzles/themes` | | `{ theme: string; count: number }[]` |
| POST | `/api/puzzles/:id/attempt` | `{ player_id: string; solved: boolean; time_ms: number }` | `{ player_puzzle_rating: number; delta: number }` |

## 8. Arena: AI-vs-AI tournaments run by the Rust `arena` crate

```ts
type Participant = { label: string; profile_id: string; personality?: string; model_id?: string; elo?: number };
type TournamentConfig = {
  name: string; participants: Participant[];        // 2..16
  games_per_pair: number;                            // even number; colors balanced
  max_concurrency: number;                           // concurrent games (default 8)
  opening_variety: boolean;                          // start from a book opening suite
  max_plies: number;                                 // default 300 -> draw by adjudication
};
type Standing = { participant: number; label: string; played: number; wins: number; draws: number; losses: number;
                  points: number; score: number; elo: number; elo_ci: number };   // elo relative, 95% CI half-width
type Tournament = {
  id: string; name: string; status: "running" | "finished" | "cancelled" | "failed";
  config: TournamentConfig;
  games_total: number; games_finished: number; games_running: number;
  standings: Standing[];
  crosstable: { white: number; black: number; result: "1-0" | "0-1" | "1/2-1/2"; game_id: string; plies: number;
                opening: string | null }[];
  avg_game_ms: number; moves_per_sec: number;
  created_at: number; updated_at: number;
};
```
| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/api/arena/tournaments` | `TournamentConfig` | `Tournament` (201) |
| GET | `/api/arena/tournaments` | | `Tournament[]` (without `crosstable`) |
| GET | `/api/arena/tournaments/:id` | | `Tournament` |
| POST | `/api/arena/tournaments/:id/cancel` | | `Tournament` |

## 9. Training: proxied 1:1 to the ML `TrainingService`; JSON = proto messages

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/api/training/config/default` | | `EvolutionConfig` |
| GET | `/api/training/runs` | | `ListRunsResponse` |
| POST | `/api/training/runs` | `EvolutionConfig` (partial; missing fields take defaults) | `RunStatus` (201) |
| GET | `/api/training/runs/:id` | | `RunDetail` |
| POST | `/api/training/runs/:id/pause` / `resume` / `stop` / `save` | | `RunStatus` |
| GET | `/api/training/hardware` | | `HardwareStats` |
| POST | `/api/training/human-jobs` | `HumanTrainingConfig` | `JobStatus` (201) |
| GET | `/api/training/jobs` | | `ListJobsResponse` |
| GET | `/api/training/jobs/:id` | | `JobStatus` |

Proto JSON details: every scalar is always present, with proto3 defaults (0, "", false); `repeated` fields become
arrays; `map` fields become objects; message fields may be `null`.

## 10. WebSockets

All messages are JSON text frames: `{ "type": string, ... }`. The server sends a snapshot immediately on connect.

| Path | Server → client messages |
|---|---|
| `/api/ws/games/:id` | `{type:"state", game: GameState}` after every change; `{type:"ai_thinking", game_id}`; `{type:"error", message}` |
| `/api/ws/arena/:id` | `{type:"tournament", tournament: Tournament}` (throttled to ≤ 4/s); `{type:"move", game_id, fen, uci, san, ply}` (live board feed) |
| `/api/ws/training/:run_id` | `{type:"run_event", event: RunEvent}` (proto `RunEvent`, forwarded from gRPC `StreamRunEvents`); reconnects upstream automatically |

Client → server: `{type:"ping"}` → `{type:"pong"}`. Game actions go over REST.
