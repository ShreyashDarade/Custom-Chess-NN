#!/usr/bin/env bash
# Start the full stack for local development (macOS / Linux).
#   ML service (gRPC :50051) -> Rust API (:8080) -> Vite dev server (:5173)
# Usage: scripts/dev.sh [--no-frontend] [--release]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS="$ROOT/artifacts/logs"
mkdir -p "$LOGS"
NO_FRONTEND=0
CARGO_PROFILE=()
for arg in "$@"; do
  case "$arg" in
    --no-frontend) NO_FRONTEND=1 ;;
    --release) CARGO_PROFILE=(--release) ;;
  esac
done

wait_port() { # port timeout
  local deadline=$((SECONDS + $2))
  until (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; do
    if (( SECONDS > deadline )); then return 1; fi
    sleep 0.5
  done
}

pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM

echo "[1/3] ML service (gRPC :50051)  log: artifacts/logs/ml.log"
(cd "$ROOT/ml" && exec python -m chess_ml.rpc.server) >"$LOGS/ml.log" 2>&1 &
pids+=($!)
wait_port 50051 120 || echo "warning: ML service not up; API runs degraded"

echo "[2/3] Rust API (:8080)  log: artifacts/logs/server.log"
(cd "$ROOT/backend" && exec cargo run "${CARGO_PROFILE[@]}" -p api-server --bin chess-server) >"$LOGS/server.log" 2>&1 &
pids+=($!)
wait_port 8080 600 || echo "warning: API not up; see artifacts/logs/server.log"

if (( NO_FRONTEND == 0 )); then
  echo "[3/3] Frontend (http://127.0.0.1:5173)"
  (cd "$ROOT/frontend" && exec npm run dev) &
  pids+=($!)
fi

echo "Running. Ctrl+C stops everything."
wait
