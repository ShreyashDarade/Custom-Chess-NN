# Evolutionary Neural Chess Trainer

A chess training platform whose opponents are neural networks trained to play like real people at a chosen
strength and style, and improved further by population-based evolution and self-play.

- **Rust** (`backend/`): rules, games, clocks, AI-vs-AI arena, REST + WebSocket API, persistence, Stockfish pool.
- **Python / PyTorch** (`ml/`): human-move models (Track A), inference with MCTS, evolutionary training (Track B), all served over gRPC.
- **React + TypeScript** (`frontend/`): play, analysis, openings, puzzles, dashboard, arena, training and model pages.
- **Stockfish 19**: used only to benchmark and analyse; the networks choose every AI move.

## Repository layout

```
proto/chess/ml/v1/ml_service.proto   gRPC contract between Rust and Python
backend/                             Rust workspace
  crates/chess-core                  rules (shakmaty), clocks, PGN/FEN, opening book
  crates/stockfish-uci               Stockfish process pool
  crates/ml-client                   generated gRPC client
  crates/arena                       round-robin tournaments, Elo MLE with CIs
  crates/api-server                  axum HTTP/WS server, sqlx (SQLite or PostgreSQL), Glicko-2
ml/src/chess_ml/
  core/        board + context encoding, move codec, skill tiers, personalities
  nn/          SE-ResNet / Transformer / Hybrid nets, checkpoints, batched evaluator
  search/      leaf-batched PUCT MCTS with mate detection
  data/        PGN pipeline, datasets, puzzles
  training/    Track A trainer, metrics, background jobs
  inference/   engine, move selector, tier calibration, model registry, benchmarks
  selfplay/    batched game runner, agents, openings, self-play trainer
  analysis/    Stockfish, behaviour and puzzle metrics
  evolution/   population, mutation, crossover, tournaments, fitness, gating, run store, manager
  rpc/         gRPC servicers and server
frontend/src/  api/ app/ components/ features/ lib/ styles/
docs/          API.md, ARCHITECTURE.md, EVOLUTION.md, BENCHMARKS.md
infra/         docker-compose.yml (PostgreSQL + ml + server), Dockerfiles
scripts/       dev.ps1 / dev.sh, setup_stockfish.py, fetch_lichess.py, gen_proto.py, run_ml_benchmarks.py
data/          raw PGN + puzzles (CC0), processed datasets      (git-ignored)
artifacts/     models, training runs, benchmarks, logs          (git-ignored)
bin/stockfish/ Stockfish binary                                 (git-ignored)
```

## Requirements

Rust 1.80+, Python 3.11, Node 22. No system `protoc` is needed (it is vendored). A GPU is optional: the ML
service picks Apple MPS, then CUDA, then CPU.

## Setup

```bash
python scripts/setup_stockfish.py          # downloads Stockfish into bin/stockfish/
cd ml && pip install -e ".[dev]" && cd ..
cd frontend && npm install && npm run build && cd ..
```

The processed datasets (`data/processed/`) and model checkpoints (`artifacts/models/`) are produced by
`chess-ml ingest` and `chess-ml train-human`; see the ML commands below. More human games come from the
Lichess open database (CC0), streamed without downloading a whole month:

```bash
python scripts/fetch_lichess.py --month 2026-11 --games 400000        # rated, non-bullet, with clocks
cd ml && python -m chess_ml.cli ingest --input ../data/raw/lichess_cc0_human_sample.pgn \
    ../data/raw/lichess_db_2026-11_sample400000.pgn --output ../data/processed/v3 --sample-rate 0.07 \
    --split-overrides ../data/processed/v2_split_overrides.json       # keep earlier val/test players held out
```

## Run

```powershell
powershell -ExecutionPolicy Bypass -File scripts\dev.ps1 -Release     # Windows
./scripts/dev.sh                                                     # macOS / Linux
```

This starts the ML service (gRPC `127.0.0.1:50051`), the Rust API (`http://127.0.0.1:8080`, which also
serves the built frontend) and the Vite dev server (`http://127.0.0.1:5173`). Logs go to `artifacts/logs/`.

Or start them one by one:

```bash
cd ml && python -m chess_ml.rpc.server
cd backend && cargo run --release -p api-server --bin chess-server
cd frontend && npm run dev
```

The API runs without the ML service in a degraded mode: ML-backed routes return `502 ml_unavailable` and
the UI disables AI actions. Server settings are environment variables: `BIND_ADDR`, `DATABASE_URL`
(default SQLite at `data/app/chess.db`; `postgres://…` also accepted), `ML_GRPC_URL`, `STOCKFISH_PATH`,
`STOCKFISH_POOL_SIZE`, `WEB_DIST_DIR`, `DATA_DIR`, `LOG_FORMAT=json`. ML settings use the `CHESS_ML_` prefix
(`CHESS_ML_DEVICE`, `CHESS_ML_TORCH_THREADS`, `CHESS_ML_GRPC_PORT`, …).

Docker (PostgreSQL + ML + server): `docker compose -f infra/docker-compose.yml up --build`.

## ML commands

Run from `ml/` as `chess-ml …`, or `python -m chess_ml.cli …` if the console script is not on `PATH`.

```
chess-ml ingest                      build train/val/test splits (split by player and game)
chess-ml train-human                 Track A: train a human-move model
chess-ml evaluate <model ids>        held-out top-1/top-3, NLL, WDL, Elo and think-time error
chess-ml evolve --config cfg.json    Track B: run an evolution from the command line
chess-ml calibrate                   play tiers against Stockfish and recalibrate
chess-ml benchmark [--quick]         inference latency, throughput, memory
chess-ml serve                       gRPC server
python -m chess_ml.evolution.report artifacts/runs/<run_id>   held-out report for a finished run
python -m chess_ml.evolution.soup artifacts/runs/<run_id>     greedy weight soup of the winners, gated and tested
```

Evolution runs are normally started from the Training page, where you can pause, resume, save and stop
them. Each run is checkpointed under `artifacts/runs/<run_id>/` and can be resumed after a crash.

## Tests

```bash
cd backend  && cargo test --workspace && cargo clippy --workspace --all-targets -- -D warnings
cd ml       && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p pytest_timeout tests
cd frontend && npm run lint && npm test && npm run build
```

On Windows run the frontend tests from PowerShell or cmd: under Git Bash, vitest can load two copies of
itself and every suite fails with "Cannot read properties of undefined (reading 'config')".

## Data hygiene

- Human data is split **by player and by game**; `test.npz` is never read during training or evolution,
  only by `chess_ml.evolution.report` and `chess-ml evaluate`.
- Evolution fitness uses a fixed benchmark pool (random, greedy-material, the frozen seed model, Stockfish
  at low strength), the validation split and a "fitness" half of the puzzles; the other half is held out.
- A challenger replaces the champion only when the Wilson 95% lower bound of its head-to-head score is above
  0.5 **and** its benchmark score is no worse than the champion's minus a margin.

## Status and results

See `docs/BENCHMARKS.md` for the measured numbers and `docs/EVOLUTION.md` for the evolution design.
In short:

- **Track A** (`human-transformer-v2`, the default model): trained on 1.23M positions from 407k Lichess games
  (CC0). On held-out players it predicts the human's move 38.0% top-1 / 63.8% top-3 (v1: 32.3% / 57.2%), and it
  **plays clearly stronger**: v2 beat v1 132–52 with 16 draws over 200 games (score 0.70 [0.63, 0.76], about
  +150 Elo), and its fixed-benchmark score is 0.71 against v1's 0.55.
- **Track B**: three evolution runs ran end to end on CPU: policy-only, win-focused (7,536 games) and
  AlphaZero-style search self-play (4,496 games). None produced a network significantly stronger than its
  seed, and a greedy weight soup of the winners did not pass gating either (0.495 and 0.502 over 200 games).
  At this budget the gains came from more human data, not from evolution.
- **Blunder check**: the human-imitation policy alone put about 37% of its probability on Stockfish-rated
  blunders in a real 1400-tier game (v1, trained on about 240k positions). Before moving, each tier
  now runs a material capture search with a tier-dependent probability (Beginner 25% … Master 99%) and drops
  moves that lose 1.5+ pawns or allow mate in one. In that game this cut the blunder share to 17% when the check runs.
- **Two-player mode** (Play → Two players): two people share the board, and an AI coach suggests a move for
  every turn at a chosen tier and style. Coach suggestions always run the blunder check and are deterministic.
- **Tiers** order correctly in arena play (Intermediate > Casual > Beginner in a 12-game check) but their
  absolute Elo is not yet calibrated; the calibrator adjusts each tier after 10+ real games.
- **Personalities** differ measurably but weakly; skill conditioning adds little on top of the position itself.
- The raw policy can miss short mates (it imitates human move choice); tiers with search catch them.
- The PostgreSQL path and the Docker images have not been run on the development machine; all testing used
  SQLite.
