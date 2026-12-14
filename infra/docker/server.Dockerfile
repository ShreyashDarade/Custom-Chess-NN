# syntax=docker/dockerfile:1.7
# Rust API server (chess-server) + built SPA + Stockfish.
# Build context: the repository root, e.g.
#   docker build -f infra/docker/server.Dockerfile -t chess-server .

# ---------------------------------------------------------------- frontend (SPA)
FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY frontend/ ./
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi \
 && npm run build \
 && test -f dist/index.html

# ---------------------------------------------------------------- rust builder
FROM rust:1-bookworm AS builder
WORKDIR /src
# protoc comes from the protoc-bin-vendored crate; no system protoc needed.
COPY proto/ proto/
COPY backend/ backend/
WORKDIR /src/backend
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/src/backend/target \
    cargo build --release --locked -p api-server --bin chess-server \
 && install -m 0755 target/release/chess-server /usr/local/bin/chess-server

# ---------------------------------------------------------------- runtime
FROM debian:bookworm-slim AS runtime
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates stockfish tini \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10001 --home-dir /app --shell /usr/sbin/nologin chess \
 && mkdir -p /app/web /app/data /app/proto \
 && chown -R chess:chess /app

COPY --from=builder /usr/local/bin/chess-server /usr/local/bin/chess-server
COPY --from=web /web/dist/ /app/web/
COPY proto/ /app/proto/

ENV CHESS_REPO_ROOT=/app \
    BIND_ADDR=0.0.0.0:8080 \
    WEB_DIST_DIR=/app/web \
    DATA_DIR=/app/data \
    STOCKFISH_PATH=/usr/games/stockfish \
    STOCKFISH_POOL_SIZE=2 \
    LOG_FORMAT=json \
    RUST_LOG=info

WORKDIR /app
USER chess
EXPOSE 8080
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/usr/local/bin/chess-server"]
