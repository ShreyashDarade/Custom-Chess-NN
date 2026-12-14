//! Persistence through `sqlx::Any`: the same SQL runs on PostgreSQL and SQLite.
//! Conventions: TEXT ids (UUID v7), BIGINT epoch-ms timestamps, TEXT JSON documents, `$n`
//! placeholders, integers instead of booleans.

use std::time::Duration;

use sqlx::any::{AnyPoolOptions, install_default_drivers};
use sqlx::{AnyPool, Executor, Row};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DbKind {
    Postgres,
    Sqlite,
}

impl DbKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DbKind::Postgres => "postgres",
            DbKind::Sqlite => "sqlite",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Db {
    pub pool: AnyPool,
    pub kind: DbKind,
}

/// Ordered migrations: (version, name, statements).
const MIGRATIONS: &[(i64, &str, &[&str])] = &[
    (
        1,
        "initial_schema",
        &[
            "CREATE TABLE players (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                rating DOUBLE PRECISION NOT NULL,
                rating_deviation DOUBLE PRECISION NOT NULL,
                volatility DOUBLE PRECISION NOT NULL,
                puzzle_rating DOUBLE PRECISION NOT NULL,
                puzzle_rd DOUBLE PRECISION NOT NULL,
                puzzle_volatility DOUBLE PRECISION NOT NULL,
                games_played BIGINT NOT NULL DEFAULT 0,
                created_at BIGINT NOT NULL,
                updated_at BIGINT NOT NULL
            )",
            "CREATE TABLE games (
                id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                status TEXT NOT NULL,
                result TEXT NOT NULL,
                termination TEXT,
                player_id TEXT,
                white TEXT NOT NULL,
                black TEXT NOT NULL,
                start_fen TEXT NOT NULL,
                fen TEXT NOT NULL,
                moves TEXT NOT NULL,
                clock TEXT,
                last_ai TEXT,
                opening_eco TEXT,
                opening_name TEXT,
                tournament_id TEXT,
                ply_count BIGINT NOT NULL DEFAULT 0,
                has_analysis BIGINT NOT NULL DEFAULT 0,
                rating_applied BIGINT NOT NULL DEFAULT 0,
                meta TEXT,
                created_at BIGINT NOT NULL,
                updated_at BIGINT NOT NULL
            )",
            "CREATE INDEX idx_games_player_created ON games (player_id, created_at)",
            "CREATE INDEX idx_games_status ON games (status)",
            "CREATE INDEX idx_games_tournament ON games (tournament_id)",
            "CREATE TABLE game_analyses (
                game_id TEXT PRIMARY KEY,
                depth BIGINT NOT NULL,
                doc TEXT NOT NULL,
                created_at BIGINT NOT NULL
            )",
            "CREATE TABLE rating_history (
                id TEXT PRIMARY KEY,
                player_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                rating DOUBLE PRECISION NOT NULL,
                rating_deviation DOUBLE PRECISION NOT NULL,
                game_id TEXT,
                created_at BIGINT NOT NULL
            )",
            "CREATE INDEX idx_rating_history_player_created ON rating_history (player_id, created_at)",
            "CREATE TABLE puzzles (
                id TEXT PRIMARY KEY,
                fen TEXT NOT NULL,
                moves TEXT NOT NULL,
                rating BIGINT NOT NULL,
                themes TEXT NOT NULL,
                source TEXT NOT NULL
            )",
            "CREATE INDEX idx_puzzles_rating ON puzzles (rating)",
            "CREATE TABLE puzzle_attempts (
                id TEXT PRIMARY KEY,
                puzzle_id TEXT NOT NULL,
                player_id TEXT NOT NULL,
                solved BIGINT NOT NULL,
                time_ms BIGINT NOT NULL,
                rating_before DOUBLE PRECISION NOT NULL,
                rating_after DOUBLE PRECISION NOT NULL,
                created_at BIGINT NOT NULL
            )",
            "CREATE INDEX idx_puzzle_attempts_player ON puzzle_attempts (player_id, puzzle_id)",
            "CREATE TABLE tournaments (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                status TEXT NOT NULL,
                doc TEXT NOT NULL,
                created_at BIGINT NOT NULL,
                updated_at BIGINT NOT NULL
            )",
            "CREATE INDEX idx_tournaments_created ON tournaments (created_at)",
        ],
    ),
];

impl Db {
    /// Connects (creating the SQLite file and its directory if needed) and runs migrations.
    pub async fn connect(url: &str) -> anyhow::Result<Db> {
        install_default_drivers();
        let kind = if url.starts_with("postgres:") || url.starts_with("postgresql:") {
            DbKind::Postgres
        } else if url.starts_with("sqlite:") {
            DbKind::Sqlite
        } else {
            anyhow::bail!("unsupported DATABASE_URL scheme (use postgres:// or sqlite://): {url}");
        };
        // `sqlite://C:/x.db` would be mangled by URL parsing (drive letter as host): use the
        // opaque `sqlite:<path>` form, which sqlx treats identically.
        let normalized;
        let url = if kind == DbKind::Sqlite {
            ensure_sqlite_dir(url)?;
            normalized = format!("sqlite:{}", url.trim_start_matches("sqlite://").trim_start_matches("sqlite:"));
            normalized.as_str()
        } else {
            url
        };
        let max = if kind == DbKind::Sqlite { 8 } else { 16 };
        let pool = AnyPoolOptions::new()
            .max_connections(max)
            .min_connections(1)
            .acquire_timeout(Duration::from_secs(10))
            .after_connect(move |conn, _meta| {
                Box::pin(async move {
                    if kind == DbKind::Sqlite {
                        conn.execute("PRAGMA journal_mode = WAL").await?;
                        conn.execute("PRAGMA synchronous = NORMAL").await?;
                        conn.execute("PRAGMA busy_timeout = 10000").await?;
                        conn.execute("PRAGMA foreign_keys = ON").await?;
                    }
                    Ok(())
                })
            })
            .connect(url)
            .await?;
        let db = Db { pool, kind };
        db.migrate().await?;
        Ok(db)
    }

    async fn migrate(&self) -> anyhow::Result<()> {
        sqlx::query(
            "CREATE TABLE IF NOT EXISTS schema_migrations (
                version BIGINT PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at BIGINT NOT NULL
            )",
        )
        .execute(&self.pool)
        .await?;
        let applied: Vec<i64> = sqlx::query("SELECT version FROM schema_migrations ORDER BY version")
            .fetch_all(&self.pool)
            .await?
            .iter()
            .map(|r| r.try_get::<i64, _>("version"))
            .collect::<Result<_, _>>()?;
        for (version, name, statements) in MIGRATIONS {
            if applied.contains(version) {
                continue;
            }
            let mut tx = self.pool.begin().await?;
            for stmt in *statements {
                sqlx::query(*stmt).execute(&mut *tx).await?;
            }
            sqlx::query("INSERT INTO schema_migrations (version, name, applied_at) VALUES ($1, $2, $3)")
                .bind(*version)
                .bind(*name)
                .bind(crate::util::now_ms())
                .execute(&mut *tx)
                .await?;
            tx.commit().await?;
            tracing::info!(version, name, "applied database migration");
        }
        Ok(())
    }

    pub async fn ping(&self) -> bool {
        sqlx::query("SELECT 1").fetch_one(&self.pool).await.is_ok()
    }
}

fn ensure_sqlite_dir(url: &str) -> anyhow::Result<()> {
    let rest = url
        .trim_start_matches("sqlite://")
        .trim_start_matches("sqlite:");
    let path = rest.split('?').next().unwrap_or("");
    if path.is_empty() || path == ":memory:" {
        return Ok(());
    }
    if let Some(parent) = std::path::Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}
