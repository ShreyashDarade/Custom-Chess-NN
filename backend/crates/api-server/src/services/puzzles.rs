//! Puzzles (seeded from the CC0 Lichess JSON) and the opening explorer.

use std::collections::HashMap;

use rand::RngExt;
use serde::Deserialize;
use sqlx::Row;

use crate::app::App;
use crate::error::{ApiError, ApiResult};
use crate::models::*;

#[derive(Debug, Deserialize)]
struct RawPuzzle {
    id: String,
    fen: String,
    #[serde(default)]
    moves_uci: String,
    #[serde(default)]
    rating: i64,
    #[serde(default)]
    themes: String,
    #[serde(default)]
    source: String,
}

fn puzzle_from_row(r: &sqlx::any::AnyRow) -> ApiResult<Puzzle> {
    let moves: String = r.try_get("moves")?;
    let themes: String = r.try_get("themes")?;
    Ok(Puzzle {
        id: r.try_get("id")?,
        fen: r.try_get("fen")?,
        moves: moves.split_whitespace().map(str::to_string).collect(),
        rating: r.try_get("rating")?,
        themes: themes.split_whitespace().map(str::to_string).collect(),
    })
}

impl App {
    /// Seeds the puzzles table from `data/raw/lichess_cc0_puzzles.json` when it is empty.
    pub async fn seed_puzzles(&self) -> anyhow::Result<()> {
        let n: i64 = sqlx::query("SELECT COUNT(*) AS n FROM puzzles")
            .fetch_one(&self.db.pool)
            .await?
            .try_get("n")?;
        if n > 0 {
            return Ok(());
        }
        let path = self.config.puzzles_path();
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!(path = %path.display(), error = %e, "puzzle file not found; puzzles disabled");
                return Ok(());
            }
        };
        let raw: Vec<RawPuzzle> = serde_json::from_str(&text)?;
        let mut tx = self.db.pool.begin().await?;
        let mut inserted = 0usize;
        for p in raw {
            // validate: FEN parses and the whole line is legal
            let moves: Vec<String> = p.moves_uci.split_whitespace().map(str::to_string).collect();
            if moves.len() < 2 || chess_core::Game::from_uci_moves(&p.fen, &moves).is_err() {
                continue;
            }
            sqlx::query(
                "INSERT INTO puzzles (id, fen, moves, rating, themes, source) VALUES ($1, $2, $3, $4, $5, $6)",
            )
            .bind(&p.id)
            .bind(&p.fen)
            .bind(moves.join(" "))
            .bind(p.rating)
            .bind(p.themes.split_whitespace().collect::<Vec<_>>().join(" "))
            .bind(if p.source.is_empty() { "lichess".to_string() } else { p.source })
            .execute(&mut *tx)
            .await?;
            inserted += 1;
        }
        tx.commit().await?;
        tracing::info!(inserted, path = %path.display(), "puzzles seeded");
        Ok(())
    }

    pub async fn refresh_theme_counts(&self) -> anyhow::Result<()> {
        let rows = sqlx::query("SELECT themes FROM puzzles")
            .fetch_all(&self.db.pool)
            .await?;
        let mut counts: HashMap<String, i64> = HashMap::new();
        for r in rows {
            let themes: String = r.try_get("themes")?;
            for t in themes.split_whitespace() {
                *counts.entry(t.to_string()).or_default() += 1;
            }
        }
        let mut v: Vec<ThemeCount> = counts
            .into_iter()
            .map(|(theme, count)| ThemeCount { theme, count })
            .collect();
        v.sort_by(|a, b| b.count.cmp(&a.count).then(a.theme.cmp(&b.theme)));
        *self.puzzle_themes.write().expect("themes lock") = v;
        Ok(())
    }

    pub fn puzzle_themes(&self) -> Vec<ThemeCount> {
        self.puzzle_themes.read().expect("themes lock").clone()
    }

    /// A puzzle near the player's puzzle rating that they have not solved yet.
    pub async fn next_puzzle(&self, q: NextPuzzleQuery) -> ApiResult<Puzzle> {
        let (target, player_id) = match q.player_id.as_deref().filter(|p| !p.is_empty()) {
            Some(pid) => (self.get_player(pid).await?.puzzle_rating, Some(pid.to_string())),
            None => (1500.0, None),
        };
        let theme = q.theme.as_deref().map(str::trim).filter(|t| !t.is_empty());
        if let Some(t) = theme
            && !t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(ApiError::bad_request("invalid theme"));
        }
        for exclude_solved in [true, false] {
            let mut sql = String::from("SELECT id, fen, moves, rating, themes FROM puzzles WHERE 1 = 1");
            let mut n = 0;
            if exclude_solved && player_id.is_some() {
                n += 1;
                sql.push_str(&format!(
                    " AND id NOT IN (SELECT puzzle_id FROM puzzle_attempts WHERE player_id = ${n} AND solved = 1)"
                ));
            }
            if theme.is_some() {
                n += 1;
                sql.push_str(&format!(" AND (' ' || themes || ' ') LIKE ${n}"));
            }
            n += 1;
            sql.push_str(&format!(" ORDER BY ABS(rating - ${n}) ASC, id ASC LIMIT 12"));
            let mut query = // SAFETY (SQL): only fixed fragments and $n placeholders are interpolated.
            sqlx::query(sqlx::AssertSqlSafe(sql));
            if exclude_solved && let Some(pid) = &player_id {
                query = query.bind(pid.clone());
            }
            if let Some(t) = theme {
                query = query.bind(format!("% {t} %"));
            }
            let rows = query.bind(target.round() as i64).fetch_all(&self.db.pool).await?;
            if !rows.is_empty() {
                let idx = rand::rng().random_range(0..rows.len().min(5));
                return puzzle_from_row(&rows[idx]);
            }
            if player_id.is_none() {
                break;
            }
        }
        Err(ApiError::not_found("no puzzle matches the request"))
    }

    pub async fn attempt_puzzle(&self, puzzle_id: &str, body: PuzzleAttempt) -> ApiResult<PuzzleAttemptResult> {
        let row = sqlx::query("SELECT rating FROM puzzles WHERE id = $1")
            .bind(puzzle_id)
            .fetch_optional(&self.db.pool)
            .await?
            .ok_or_else(|| ApiError::not_found(format!("puzzle {puzzle_id} not found")))?;
        let rating: i64 = row.try_get("rating")?;
        self.get_player(&body.player_id).await?;
        let (new, delta) = self
            .record_puzzle_rating(&body.player_id, puzzle_id, rating as f64, body.solved, body.time_ms)
            .await?;
        Ok(PuzzleAttemptResult {
            player_puzzle_rating: new,
            delta,
        })
    }

    pub fn explore_opening(&self, fen: Option<&str>) -> ApiResult<OpeningExplorer> {
        let fen = fen.map(str::trim).filter(|f| !f.is_empty()).unwrap_or(chess_core::START_FEN);
        let (normalised, node) = self.openings.explore(fen)?;
        Ok(match node {
            Some(n) => OpeningExplorer {
                fen: normalised,
                opening: (!n.eco.is_empty() || !n.opening.is_empty()).then(|| OpeningRef {
                    eco: n.eco.clone(),
                    name: n.opening.clone(),
                }),
                total_games: n.total_games,
                moves: n
                    .moves
                    .iter()
                    .map(|m| ExplorerMove {
                        uci: m.uci.clone(),
                        san: m.san.clone(),
                        games: m.games,
                        white_win_rate: m.white_win_rate,
                        draw_rate: m.draw_rate,
                        black_win_rate: m.black_win_rate,
                        avg_elo: m.avg_elo,
                    })
                    .collect(),
            },
            None => OpeningExplorer {
                fen: normalised,
                opening: None,
                total_games: 0,
                moves: Vec::new(),
            },
        })
    }
}
