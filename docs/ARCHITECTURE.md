# Architecture: Evolutionary Neural Chess Trainer

## 1. Requirements

### Functional
- People play human-like neural opponents with a calibrated skill tier (400 to 2200+) and a learned personality, in timed or untimed games.
- Games come with live evaluation, post-game analysis (Stockfish centipawn loss plus neural "human-likeness"), an opening explorer, tactical puzzles, PGN import and export, a player dashboard and rating history.
- Track A (imitation) trains networks to predict real human moves from licensed (CC0) Lichess games.
- Track B (evolution) runs a population of networks through self-play, round-robin tournaments, a fixed benchmark pool, multi-objective fitness, elite selection, mutation and crossover, and champion gating. It repeats until improvement plateaus.
- AI-vs-AI arena tournaments with live spectating.
- A training dashboard with controls to start, pause, resume, stop, save and recover a run.

### Non-functional
| Concern | Target |
|---|---|
| Deployment | Local-first (Apple Silicon Mac or a dev PC); Docker Compose for a server deployment |
| Move latency (human game) | AI move ≤ 150 ms p95 for no-search tiers on CPU, ≤ 2 s for search tiers; then a human-like delay |
| API latency | REST p95 < 20 ms excluding ML calls |
| Concurrency | ≥ 50 concurrent human games, ≥ 64 concurrent arena games per server |
| Training throughput | ≥ 1,000 evolution games/hour on an 8-core CPU (compact net, pure-policy play); MPS/CUDA scale it up |
| Durability | No accepted move is lost (write-through to the DB); a training run resumes from its last checkpoint after a crash |
| Correctness | 100% of moves legality-checked by Rust (`shakmaty`) or python-chess; the champion never regresses on the fixed benchmark |

## 2. Back-of-the-envelope estimates

- **Human traffic:** 50 concurrent games with one move every 5 s is 10 move requests/s, plus 10 gRPC `SelectMove`/s. One Rust process handles this easily, and the ML service is the bottleneck.
- **Inference:** the compact transformer has 0.65 M params and ~0.1 GFLOP per position. On CPU a batch of 1 takes 10–20 ms, and batches of 64 or more give ~2–4k positions/s. Dynamic micro-batching (2 ms window) merges concurrent requests.
- **One evolution generation** (population 8):
  - self-play: 8 × 64 games = 512 games
  - round robin: 28 pairs × 8 games = 224 games
  - benchmark: 8 × 40 = 320 games
  - gating: 40 games
  - total: ~1.1k games × ~90 plies ≈ 100k forward passes, about 35–60 s at 2–3k positions/s, plus gradient steps
  - so a 30-generation run takes about 1 hour on CPU.
- **Storage:**
  - A stored game is ~90 plies × ~90 B (uci, san, fen, clock) ≈ 8 KB, so 100k human/arena games take ~0.8 GB in Postgres.
  - Evolution games are aggregated into results and never stored individually.
  - A checkpoint is ~2.6 MB. Retention keeps the champions, the elites and the last 2 generations, so a run stays ≈ 100 MB.

## 3. High-level design

```
 Browser (React + TS, Vite)
   │  REST /api/*        WS /api/ws/{games,arena,training}
   ▼
 chess-server (Rust, axum + tokio) ─────────────── PostgreSQL (players, games, analyses, puzzles, tournaments, ratings)
   │  ├─ chess-core     rules / clocks / PGN / FEN (shakmaty)
   │  ├─ arena          concurrent AI-vs-AI games and round-robin tournaments, Elo + CI
   │  ├─ stockfish-uci  pooled UCI engine processes (analysis, CPL, puzzles)
   │  └─ ml-client      tonic gRPC client (timeouts, retries, health)
   │ gRPC (HTTP/2, protobuf: proto/chess/ml/v1/ml_service.proto)
   ▼
 chess-ml (Python, PyTorch, grpcio)
   ├─ InferenceService  model registry + LRU cache + dynamic micro-batcher → policy/value nets (MPS/CUDA/CPU, opt. INT8)
   ├─ TrainingService   EvolutionController (background thread), human-training jobs
   ├─ Track A           PGN pipeline → npz shards → supervised trainer
   └─ Track B           vectorised self-play, tournaments, fitness, selection, mutation, gating
         │
         └─ artifacts/   models/ (registry.json + checkpoints), runs/<run_id>/ (state.json + checkpoints), calibration/
```

### Ownership
- **Rust** owns everything a user touches and everything that must be correct and fast under concurrency: game state, move validation, clocks, persistence, WebSockets, arena scheduling and Stockfish process pools.
- **Python** owns everything with tensors: datasets, training, inference, evolution, calibration. It is stateless towards users, and its durable state is files under `artifacts/`, which lets checkpoints resume without a DB dependency.
- **The neural network always decides the AI's move.** Stockfish is never consulted for AI move selection. It serves analysis, puzzles and fitness metrics only.

## 4. Deep dives

### 4.1 Evolutionary training (Track B). Details are in [EVOLUTION.md](EVOLUTION.md).

```
seed (human Track-A model) ─► generation 0: N members = seed + small weight noise + sampled hyperparameters
loop per generation:
  1. train:      each member plays self-play games (vectorised, batched inference); gradient step on
                 L = policy/value loss on self-play targets
                   + λ_h · human imitation loss (held-in human positions)          ← Track A preserved
                   + λ_kl · KL(π_member ‖ π_frozen_human_reference)                ← anti-drift anchor
  2. tournament: round robin, colour-balanced pairs, varied openings from the book suite → Elo (MLE) + 95% CI
  3. benchmark:  each member vs a FIXED pool (random, greedy-material, frozen human seed, Stockfish skill 0–3
                 if available) that never takes part in training → benchmark score
  4. metrics:    held-out human top-1/top-3, JS similarity to human reference, ACPL / blunder rate (Stockfish
                 sample), tactical puzzle accuracy, score variance across opponents
  5. fitness:    weighted, rank-normalised multi-objective score (configurable weights)
  6. gating:     best candidate vs champion over `gating_games`; promote only if the Wilson 95% lower bound > 0.5
                 AND benchmark ≥ champion − margin  → the champion never regresses
  7. selection:  elites (top-k, CI-aware: a member is eliminated only if its CI upper bound is below the
                 elite cutoff) survive unchanged; parents for offspring are chosen by k-tournament selection
  8. variation:  offspring = parent checkpoint (inheritance) + mutation (relative gaussian weight noise,
                 log-normal LR / weight-decay perturbation, temperature / exploration / loss-weight / search
                 perturbation) + optional per-tensor crossover between aligned parents (same ModelSpec)
  9. persist:    checkpoints + state.json written atomically; stop when `patience` generations show no
                 significant benchmark improvement
```

### 4.2 Human-like decisions
- The network is conditioned on the target Elo through a continuous value plus an RBF basis, on the opponent's Elo, the clock and the personality embedding. It applies these through FiLM in conv blocks and through [SKILL]/[COND] tokens in attention. A 1100-conditioned network therefore makes 1100-style moves, including 1100-style mistakes, because that is what the training data contains.
- Each skill tier sets three things: the conditioning Elo, the policy temperature and a search budget (0 simulations for beginner up to 128 for master). The search is PUCT over the *same* human-conditioned policy and value, so stronger tiers are "humans who calculate more", not engines.
- Personalities are learned style embeddings. Training labels come from per-player behavioural statistics (aggression, captures, checks, piece trades, king safety). Behavioural differences are *measured* by the test suite.
- Adaptive Elo: every finished human game reports `(tier, opponent rating, score)`. The service keeps a Bayesian/MLE estimate of each tier's true strength and nudges the conditioning Elo and temperature so measured strength lands in the tier's range.

### 4.3 Rust ↔ Python
gRPC over HTTP/2 with protobuf, using typed messages and no enums (string states). Rust derives `serde` on the generated types, so training and model payloads pass through to the frontend with zero hand-written mapping. Every call has a deadline. The Rust client reconnects lazily, and `/api/health` reports degraded mode instead of failing hard.

## 5. Data
- **PostgreSQL**, the production default, is set in docker-compose. **SQLite** is the zero-setup local fallback. Both use the same SQL through `sqlx::Any`: TEXT ids, BIGINT epoch-ms timestamps, TEXT JSON documents.
  - Tables: `players`, `games` (moves as a JSON document; row updated per move), `game_analyses`, `rating_history`, `puzzles`, `puzzle_attempts`, `tournaments`, `schema_migrations`.
  - Indexes: `games(player_id, created_at)`, `games(status)`, `rating_history(player_id, created_at)`, `puzzles(rating)`.
- **Scaling path:** vertical first. Read replicas for dashboards come next. Sharding is not needed at local-first scale; `player_id` would be the shard key if it ever is.
- **Caching:**
  - Active games live in memory in Rust, written through to the DB on every move.
  - The ML service keeps an LRU of (position, conditioning) → outputs and an LRU of loaded models.
  - The opening tree is loaded once at startup.

## 6. Reliability and operations
- **Health:** `/api/health` reports liveness plus each dependency (DB, ML gRPC `Health`, Stockfish).
- **Crash safety:**
  - Games are write-through, and active games reload on server start.
  - Clocks are server-side and keep running from stored timestamps.
  - Training writes `state.json` and checkpoints atomically (temp file + rename). A run found as `running` on startup is marked `interrupted` and can be resumed.
- **Backpressure:** the arena uses a tokio `Semaphore` for max concurrent games. The ML micro-batcher has a bounded queue, and evolution runs one at a time per ML process.
- **Observability:** `tracing` with JSON logs in Rust (request spans carry the game id); Python `logging`; hardware stats (CPU, RSS, accelerator memory, positions/s) on the dashboard.
- **Deployment:**
  - Docker Compose runs `postgres`, `ml` and `server`; `server` serves the built SPA.
  - Rolling restarts are safe because the ML service is stateless for inference and training resumes from checkpoints.

## 7. Tradeoffs
| Decision | Why | Cost |
|---|---|---|
| Evolution games run inside Python (vectorised python-chess + batched inference), not through the Rust arena | The NN forward pass dominates; per-move RPC would add latency and break cross-game batching | Two game loops (Rust for users/arena, Python for training) |
| Python state on disk, not Postgres | Checkpoint-coupled, resumable without a DB, simple | Dashboard history is served by gRPC, not SQL |
| `shakmaty` instead of a hand-written move generator | Proven, perft-verified, fast | External dependency |
| sqlx `Any` (Postgres + SQLite) | Zero-setup dev, Postgres in prod, one code path | No Postgres-specific types (JSONB, UUID) |
| Small conditioned networks (≈0.6–0.8 M params) | Thousands of games per generation fit on a laptop | Lower ceiling of absolute strength than large nets |

## 8. Repository layout
```
backend/                 Rust workspace (cargo)
  crates/chess-core/       game rules, clocks, FEN/PGN/SAN, opening book suite
  crates/stockfish-uci/    async UCI engine + pool
  crates/ml-client/        generated tonic client for proto/ + typed wrapper
  crates/arena/            AI-vs-AI match runner, round-robin tournaments, Elo/CI
  crates/api-server/       axum REST + WebSocket server, persistence, services (binary: chess-server)
ml/                      Python ML service (package: chess_ml)
  src/chess_ml/core/       board/move encoding, skill tiers, personalities, devices
  src/chess_ml/nn/         architectures, layers, checkpoint format, batched evaluator
  src/chess_ml/search/     neural PUCT search
  src/chess_ml/data/       PGN ingestion, style labelling, npz datasets, opening tree, puzzles
  src/chess_ml/training/   Track A supervised trainer + metrics
  src/chess_ml/selfplay/   vectorised game batches, agents, self-play trainer (Track B)
  src/chess_ml/evolution/  population, mutation, crossover, selection, fitness, rating, tournaments, gating, controller
  src/chess_ml/analysis/   Stockfish metrics, behavioural/style metrics
  src/chess_ml/inference/  model registry, inference engine (cache, micro-batching, quantisation), move selection, calibration
  src/chess_ml/rpc/        gRPC servicers + generated stubs
  tests/                   pytest suite
frontend/                React + TypeScript (Vite)
proto/                   gRPC contract (single source of truth)
docs/                    ARCHITECTURE, API, EVOLUTION, BENCHMARKS
scripts/                 dev runner, proto generation, Stockfish setup, benchmarks
infra/                   Dockerfiles + docker-compose
data/                    raw/ (CC0 PGN, puzzles) and processed/ (npz shards, opening tree): git-ignored
artifacts/               models/, runs/, jobs/, calibration/: git-ignored
bin/stockfish/           Stockfish binary (GPL-3, see COPYING.txt): git-ignored
```
