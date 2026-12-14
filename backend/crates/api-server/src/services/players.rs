//! Players, Glicko-2 ratings, rating history and statistics.

use std::collections::BTreeMap;

use chess_core::{Color, GameResult};
use sqlx::Row;
use sqlx::any::AnyRow;

use crate::app::App;
use crate::error::{ApiError, ApiResult};
use crate::glicko::{self, Rating};
use crate::models::*;
use crate::util::{new_id, now_ms};

/// RD assumed for AI opponents in Glicko-2 updates.
pub const AI_OPPONENT_RD: f64 = 50.0;

fn player_from_row(r: &AnyRow) -> ApiResult<Player> {
    Ok(Player {
        id: r.try_get("id")?,
        name: r.try_get("name")?,
        rating: round1(r.try_get("rating")?),
        rating_deviation: round1(r.try_get("rating_deviation")?),
        puzzle_rating: round1(r.try_get("puzzle_rating")?),
        games_played: r.try_get("games_played")?,
        created_at: r.try_get("created_at")?,
    })
}

pub fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

impl App {
    pub async fn create_player(&self, body: CreatePlayer) -> ApiResult<Player> {
        let name = body.name.trim().to_string();
        if name.is_empty() || name.chars().count() > 64 {
            return Err(ApiError::bad_request("name must be 1..64 characters"));
        }
        let now = now_ms();
        let id = new_id();
        let r = Rating::default();
        let mut tx = self.db.pool.begin().await?;
        sqlx::query(
            "INSERT INTO players (id, name, rating, rating_deviation, volatility, puzzle_rating,
                puzzle_rd, puzzle_volatility, games_played, created_at, updated_at)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)",
        )
        .bind(&id)
        .bind(&name)
        .bind(r.rating)
        .bind(r.rd)
        .bind(r.volatility)
        .bind(r.rating)
        .bind(r.rd)
        .bind(r.volatility)
        .bind(0i64)
        .bind(now)
        .bind(now)
        .execute(&mut *tx)
        .await?;
        sqlx::query(
            "INSERT INTO rating_history (id, player_id, kind, rating, rating_deviation, game_id, created_at)
             VALUES ($1, $2, 'initial', $3, $4, NULL, $5)",
        )
        .bind(new_id())
        .bind(&id)
        .bind(r.rating)
        .bind(r.rd)
        .bind(now)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        tracing::info!(player_id = %id, "player created");
        self.get_player(&id).await
    }

    pub async fn list_players(&self) -> ApiResult<Vec<Player>> {
        let rows = sqlx::query("SELECT * FROM players ORDER BY created_at ASC, id ASC")
            .fetch_all(&self.db.pool)
            .await?;
        rows.iter().map(player_from_row).collect()
    }

    pub async fn get_player(&self, id: &str) -> ApiResult<Player> {
        let row = sqlx::query("SELECT * FROM players WHERE id = $1")
            .bind(id)
            .fetch_optional(&self.db.pool)
            .await?
            .ok_or_else(|| ApiError::not_found(format!("player {id} not found")))?;
        player_from_row(&row)
    }

    async fn player_ratings(&self, id: &str) -> ApiResult<(Rating, Rating)> {
        let row = sqlx::query("SELECT * FROM players WHERE id = $1")
            .bind(id)
            .fetch_optional(&self.db.pool)
            .await?
            .ok_or_else(|| ApiError::not_found(format!("player {id} not found")))?;
        Ok((
            Rating {
                rating: row.try_get("rating")?,
                rd: row.try_get("rating_deviation")?,
                volatility: row.try_get("volatility")?,
            },
            Rating {
                rating: row.try_get("puzzle_rating")?,
                rd: row.try_get("puzzle_rd")?,
                volatility: row.try_get("puzzle_volatility")?,
            },
        ))
    }

    /// Glicko-2 update after a finished game against an AI of rating `opponent_rating`.
    pub async fn record_game_rating(
        &self,
        player_id: &str,
        game_id: &str,
        opponent_rating: f64,
        score: f64,
    ) -> ApiResult<Rating> {
        let (current, _) = self.player_ratings(player_id).await?;
        let new = glicko::update(
            current,
            &[glicko::Outcome {
                opponent_rating,
                opponent_rd: AI_OPPONENT_RD,
                score,
            }],
        );
        let now = now_ms();
        let mut tx = self.db.pool.begin().await?;
        sqlx::query(
            "UPDATE players SET rating = $2, rating_deviation = $3, volatility = $4,
                games_played = games_played + 1, updated_at = $5 WHERE id = $1",
        )
        .bind(player_id)
        .bind(new.rating)
        .bind(new.rd)
        .bind(new.volatility)
        .bind(now)
        .execute(&mut *tx)
        .await?;
        sqlx::query(
            "INSERT INTO rating_history (id, player_id, kind, rating, rating_deviation, game_id, created_at)
             VALUES ($1, $2, 'game', $3, $4, $5, $6)",
        )
        .bind(new_id())
        .bind(player_id)
        .bind(new.rating)
        .bind(new.rd)
        .bind(game_id)
        .bind(now)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        tracing::info!(player_id, game_id, old = current.rating, new = new.rating, "rating updated");
        Ok(new)
    }

    /// Glicko-2 update of the puzzle rating. Returns (new rating, delta).
    pub async fn record_puzzle_rating(
        &self,
        player_id: &str,
        puzzle_id: &str,
        puzzle_rating: f64,
        solved: bool,
        time_ms: i64,
    ) -> ApiResult<(f64, f64)> {
        let (_, current) = self.player_ratings(player_id).await?;
        let new = glicko::update(
            current,
            &[glicko::Outcome {
                opponent_rating: puzzle_rating,
                opponent_rd: 75.0,
                score: if solved { 1.0 } else { 0.0 },
            }],
        );
        let now = now_ms();
        let mut tx = self.db.pool.begin().await?;
        sqlx::query(
            "UPDATE players SET puzzle_rating = $2, puzzle_rd = $3, puzzle_volatility = $4, updated_at = $5
             WHERE id = $1",
        )
        .bind(player_id)
        .bind(new.rating)
        .bind(new.rd)
        .bind(new.volatility)
        .bind(now)
        .execute(&mut *tx)
        .await?;
        sqlx::query(
            "INSERT INTO puzzle_attempts (id, puzzle_id, player_id, solved, time_ms, rating_before,
                rating_after, created_at) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
        )
        .bind(new_id())
        .bind(puzzle_id)
        .bind(player_id)
        .bind(solved as i64)
        .bind(time_ms.max(0))
        .bind(current.rating)
        .bind(new.rating)
        .bind(now)
        .execute(&mut *tx)
        .await?;
        sqlx::query(
            "INSERT INTO rating_history (id, player_id, kind, rating, rating_deviation, game_id, created_at)
             VALUES ($1, $2, 'puzzle', $3, $4, NULL, $5)",
        )
        .bind(new_id())
        .bind(player_id)
        .bind(new.rating)
        .bind(new.rd)
        .bind(now)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok((round1(new.rating), round1(new.rating - current.rating)))
    }

    pub async fn rating_history(&self, player_id: &str) -> ApiResult<Vec<RatingPoint>> {
        self.get_player(player_id).await?;
        let rows = sqlx::query(
            "SELECT kind, rating, game_id, created_at FROM rating_history
             WHERE player_id = $1 ORDER BY created_at ASC, id ASC",
        )
        .bind(player_id)
        .fetch_all(&self.db.pool)
        .await?;
        rows.iter()
            .map(|r| {
                Ok(RatingPoint {
                    ts: r.try_get("created_at")?,
                    rating: round1(r.try_get("rating")?),
                    game_id: r.try_get("game_id")?,
                    kind: r.try_get("kind")?,
                })
            })
            .collect()
    }

    pub async fn player_stats(&self, player_id: &str) -> ApiResult<PlayerStats> {
        let player = self.get_player(player_id).await?;
        let rows = sqlx::query(
            "SELECT id, white, black, result, has_analysis, created_at FROM games
             WHERE player_id = $1 AND status = 'finished' ORDER BY created_at DESC, id DESC",
        )
        .bind(player_id)
        .fetch_all(&self.db.pool)
        .await?;

        let (mut wins, mut draws, mut losses) = (0u32, 0u32, 0u32);
        let mut as_white = (0u32, 0.0f64);
        let mut as_black = (0u32, 0.0f64);
        let mut by_profile: BTreeMap<String, (u32, f64)> = BTreeMap::new();
        let mut by_personality: BTreeMap<String, (u32, f64)> = BTreeMap::new();
        let mut recent = Vec::new();
        let mut analysed: Vec<(String, Color)> = Vec::new();
        for r in &rows {
            let white: Side = serde_json::from_str(&r.try_get::<String, _>("white")?)?;
            let black: Side = serde_json::from_str(&r.try_get::<String, _>("black")?)?;
            let color = if white.player_id.as_deref() == Some(player_id) {
                Color::White
            } else if black.player_id.as_deref() == Some(player_id) {
                Color::Black
            } else {
                continue;
            };
            let result_s: String = r.try_get("result")?;
            let Some(score) = GameResult::parse(&result_s).and_then(|g| g.score_for(color)) else {
                continue;
            };
            let form = if score == 1.0 {
                wins += 1;
                "win"
            } else if score == 0.0 {
                losses += 1;
                "loss"
            } else {
                draws += 1;
                "draw"
            };
            if recent.len() < 10 {
                recent.push(form.to_string());
            }
            let slot = if color == Color::White { &mut as_white } else { &mut as_black };
            slot.0 += 1;
            slot.1 += score;
            let opp = if color == Color::White { &black } else { &white };
            if opp.kind == SideKind::Ai {
                let e = by_profile
                    .entry(opp.profile_id.clone().unwrap_or_default())
                    .or_default();
                e.0 += 1;
                e.1 += score;
                let e = by_personality
                    .entry(opp.personality.clone().unwrap_or_else(|| "balanced".into()))
                    .or_default();
                e.0 += 1;
                e.1 += score;
            }
            if r.try_get::<i64, _>("has_analysis")? != 0 {
                analysed.push((r.try_get("id")?, color));
            }
        }
        let games = wins + draws + losses;
        let rate = |n: u32| if games > 0 { n as f64 / games as f64 } else { 0.0 };
        let frac = |(g, s): (u32, f64)| ColorScore {
            games: g,
            score: if g > 0 { s / g as f64 } else { 0.0 },
        };

        // analysis-based metrics
        let (mut acpl_sum, mut acc_sum, mut n_an) = (0.0, 0.0, 0u32);
        let (mut blunders, mut moves_an) = (0u32, 0u32);
        for (gid, color) in &analysed {
            let Some(row) = sqlx::query("SELECT doc FROM game_analyses WHERE game_id = $1")
                .bind(gid)
                .fetch_optional(&self.db.pool)
                .await?
            else {
                continue;
            };
            let doc: GameAnalysis = match serde_json::from_str(&row.try_get::<String, _>("doc")?) {
                Ok(d) => d,
                Err(_) => continue,
            };
            let cname = chess_core::color_name(*color);
            let sum = if *color == Color::White { &doc.summary.white } else { &doc.summary.black };
            let n_moves = doc.moves.iter().filter(|m| m.color == cname).count() as u32;
            if n_moves == 0 {
                continue;
            }
            acpl_sum += sum.acpl;
            acc_sum += sum.accuracy;
            n_an += 1;
            blunders += sum.blunders;
            moves_an += n_moves;
        }
        let attempted: i64 = sqlx::query("SELECT COUNT(*) AS n FROM puzzle_attempts WHERE player_id = $1")
            .bind(player_id)
            .fetch_one(&self.db.pool)
            .await?
            .try_get("n")?;
        let solved: i64 = sqlx::query(
            "SELECT COUNT(*) AS n FROM puzzle_attempts WHERE player_id = $1 AND solved = 1",
        )
        .bind(player_id)
        .fetch_one(&self.db.pool)
        .await?
        .try_get("n")?;

        Ok(PlayerStats {
            puzzles: PuzzleStats {
                attempted,
                solved,
                rating: player.puzzle_rating,
            },
            player,
            games,
            wins,
            draws,
            losses,
            win_rate: rate(wins),
            draw_rate: rate(draws),
            loss_rate: rate(losses),
            as_white: frac(as_white),
            as_black: frac(as_black),
            avg_acpl: (n_an > 0).then(|| round1(acpl_sum / n_an as f64)),
            accuracy: (n_an > 0).then(|| round1(acc_sum / n_an as f64)),
            blunder_rate: (moves_an > 0).then(|| blunders as f64 / moves_an as f64),
            by_profile: by_profile
                .into_iter()
                .map(|(profile_id, (g, s))| ProfileScore {
                    profile_id,
                    games: g,
                    score: if g > 0 { s / g as f64 } else { 0.0 },
                })
                .collect(),
            by_personality: by_personality
                .into_iter()
                .map(|(personality, (g, s))| PersonalityScore {
                    personality,
                    games: g,
                    score: if g > 0 { s / g as f64 } else { 0.0 },
                })
                .collect(),
            recent_form: recent,
        })
    }
}
