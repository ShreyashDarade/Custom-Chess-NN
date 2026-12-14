//! Game sessions: creation, human and AI moves, clocks, draw/resign/abort, persistence,
//! PGN export/import and recovery after restart.

use std::sync::Arc;
use std::time::{Duration, Instant};

use chess_core::pgn::{PgnMove, parse_pgn, write_pgn};
use chess_core::{
    Clock, Color, Game, GameResult, START_FEN, Termination, color_name, parse_color,
};
use ml_client::{EvaluateRequest, PlayerConditioning, SelectMoveRequest};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sqlx::Row;
use sqlx::any::AnyRow;
use tokio::sync::Mutex;

use crate::app::App;
use crate::error::{ApiError, ApiResult};
use crate::hub::game_topic;
use crate::models::*;
use crate::util::{new_id, now_ms, pgn_date};

/// Extra per-game data persisted as JSON.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GameMeta {
    /// Original PGN tags of imported games / extra tags.
    #[serde(default)]
    pub tags: Vec<(String, String)>,
    #[serde(default)]
    pub turn_started_at: Option<i64>,
    #[serde(default)]
    pub event: Option<String>,
}

/// In-memory state of a game.
#[derive(Debug, Clone)]
pub struct GameSession {
    pub id: String,
    pub mode: GameMode,
    pub status: GameStatus,
    pub result: GameResult,
    pub termination: Option<Termination>,
    pub white: Side,
    pub black: Side,
    pub game: Game,
    pub moves: Vec<MoveRecord>,
    pub clock: Option<Clock>,
    pub ai_thinking: bool,
    pub last_ai: Option<AiInsight>,
    pub opening: Option<OpeningRef>,
    pub tournament_id: Option<String>,
    pub has_analysis: bool,
    pub player_id: Option<String>,
    pub rating_applied: bool,
    pub meta: GameMeta,
    pub created_at: i64,
    pub updated_at: i64,
    pub turn_started_at: i64,
    pub ai_epoch: u64,
    pub clock_epoch: u64,
}

impl GameSession {
    pub fn side(&self, c: Color) -> &Side {
        match c {
            Color::White => &self.white,
            Color::Black => &self.black,
        }
    }

    pub fn is_active(&self) -> bool {
        self.status == GameStatus::Active
    }

    pub fn ai_to_move(&self) -> bool {
        self.is_active() && self.side(self.game.turn()).kind == SideKind::Ai
    }

    pub fn to_state(&self, now: i64) -> GameState {
        let active = self.is_active();
        GameState {
            id: self.id.clone(),
            mode: self.mode,
            status: self.status,
            result: self.result.as_str().to_string(),
            termination: self.termination.map(|t| t.as_str().to_string()),
            white: self.white.clone(),
            black: self.black.clone(),
            start_fen: self.game.start_fen().to_string(),
            fen: self.game.fen(),
            turn: color_name(self.game.turn()).to_string(),
            in_check: self.game.in_check(),
            legal_moves: if active { self.game.legal_moves_uci() } else { Vec::new() },
            moves: self.moves.clone(),
            clock: self.clock.as_ref().map(|c| c.snapshot(now)),
            ai_thinking: active && self.ai_thinking,
            last_ai: self.last_ai.clone(),
            opening: self.opening.clone(),
            tournament_id: self.tournament_id.clone(),
            has_analysis: self.has_analysis,
            created_at: self.created_at,
            updated_at: self.updated_at,
        }
    }
}

// ------------------------------------------------------------------ persistence

fn opt_json<T: Serialize>(v: &Option<T>) -> ApiResult<Option<String>> {
    v.as_ref().map(serde_json::to_string).transpose().map_err(Into::into)
}

pub(crate) async fn insert_session(db: &crate::db::Db, s: &GameSession) -> ApiResult<()> {
    let mut meta = s.meta.clone();
    meta.turn_started_at = Some(s.turn_started_at);
    sqlx::query(
        "INSERT INTO games (id, mode, status, result, termination, player_id, white, black, start_fen,
            fen, moves, clock, last_ai, opening_eco, opening_name, tournament_id, ply_count,
            has_analysis, rating_applied, meta, created_at, updated_at)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22)",
    )
    .bind(&s.id)
    .bind(s.mode.as_str())
    .bind(s.status.as_str())
    .bind(s.result.as_str())
    .bind(s.termination.map(|t| t.as_str().to_string()))
    .bind(s.player_id.clone())
    .bind(serde_json::to_string(&s.white)?)
    .bind(serde_json::to_string(&s.black)?)
    .bind(s.game.start_fen().to_string())
    .bind(s.game.fen())
    .bind(serde_json::to_string(&s.moves)?)
    .bind(opt_json(&s.clock)?)
    .bind(opt_json(&s.last_ai)?)
    .bind(s.opening.as_ref().map(|o| o.eco.clone()))
    .bind(s.opening.as_ref().map(|o| o.name.clone()))
    .bind(s.tournament_id.clone())
    .bind(s.moves.len() as i64)
    .bind(s.has_analysis as i64)
    .bind(s.rating_applied as i64)
    .bind(serde_json::to_string(&meta)?)
    .bind(s.created_at)
    .bind(s.updated_at)
    .execute(&db.pool)
    .await?;
    Ok(())
}

pub(crate) async fn save_session(db: &crate::db::Db, s: &GameSession) -> ApiResult<()> {
    let mut meta = s.meta.clone();
    meta.turn_started_at = Some(s.turn_started_at);
    sqlx::query(
        "UPDATE games SET status = $2, result = $3, termination = $4, fen = $5, moves = $6,
            clock = $7, last_ai = $8, opening_eco = $9, opening_name = $10, ply_count = $11,
            has_analysis = $12, rating_applied = $13, meta = $14, updated_at = $15,
            white = $16, black = $17
         WHERE id = $1",
    )
    .bind(&s.id)
    .bind(s.status.as_str())
    .bind(s.result.as_str())
    .bind(s.termination.map(|t| t.as_str().to_string()))
    .bind(s.game.fen())
    .bind(serde_json::to_string(&s.moves)?)
    .bind(opt_json(&s.clock)?)
    .bind(opt_json(&s.last_ai)?)
    .bind(s.opening.as_ref().map(|o| o.eco.clone()))
    .bind(s.opening.as_ref().map(|o| o.name.clone()))
    .bind(s.moves.len() as i64)
    .bind(s.has_analysis as i64)
    .bind(s.rating_applied as i64)
    .bind(serde_json::to_string(&meta)?)
    .bind(s.updated_at)
    .bind(serde_json::to_string(&s.white)?)
    .bind(serde_json::to_string(&s.black)?)
    .execute(&db.pool)
    .await?;
    Ok(())
}

fn parse_json<T: serde::de::DeserializeOwned>(s: &str, what: &str) -> ApiResult<T> {
    serde_json::from_str(s).map_err(|e| ApiError::internal(format!("corrupt {what} column: {e}")))
}

pub(crate) fn session_from_row(row: &AnyRow) -> ApiResult<GameSession> {
    let id: String = row.try_get("id")?;
    let mode_s: String = row.try_get("mode")?;
    let status_s: String = row.try_get("status")?;
    let result_s: String = row.try_get("result")?;
    let termination: Option<String> = row.try_get("termination")?;
    let start_fen: String = row.try_get("start_fen")?;
    let moves: Vec<MoveRecord> = parse_json(&row.try_get::<String, _>("moves")?, "moves")?;
    let clock: Option<String> = row.try_get("clock")?;
    let last_ai: Option<String> = row.try_get("last_ai")?;
    let meta: Option<String> = row.try_get("meta")?;
    let eco: Option<String> = row.try_get("opening_eco")?;
    let name: Option<String> = row.try_get("opening_name")?;
    let ucis: Vec<String> = moves.iter().map(|m| m.uci.clone()).collect();
    let mut game = Game::from_uci_moves(&start_fen, &ucis)
        .map_err(|e| ApiError::internal(format!("stored game {id} does not replay: {e}")))?;
    let result = GameResult::parse(&result_s).unwrap_or(GameResult::Ongoing);
    let termination = termination.as_deref().and_then(Termination::parse);
    let status = GameStatus::parse(&status_s).unwrap_or(GameStatus::Finished);
    if status != GameStatus::Active
        && let Some(t) = termination
    {
        game.set_outcome(result, t);
    }
    let meta: GameMeta = meta
        .as_deref()
        .map(|m| parse_json(m, "meta"))
        .transpose()?
        .unwrap_or_default();
    let updated_at: i64 = row.try_get("updated_at")?;
    Ok(GameSession {
        mode: GameMode::parse(&mode_s).unwrap_or(GameMode::Imported),
        status,
        result,
        termination,
        white: parse_json(&row.try_get::<String, _>("white")?, "white")?,
        black: parse_json(&row.try_get::<String, _>("black")?, "black")?,
        game,
        moves,
        clock: clock.as_deref().map(|c| parse_json(c, "clock")).transpose()?,
        ai_thinking: false,
        last_ai: last_ai.as_deref().map(|c| parse_json(c, "last_ai")).transpose()?,
        opening: match (eco, name) {
            (Some(eco), Some(name)) => Some(OpeningRef { eco, name }),
            _ => None,
        },
        tournament_id: row.try_get("tournament_id")?,
        has_analysis: row.try_get::<i64, _>("has_analysis")? != 0,
        player_id: row.try_get("player_id")?,
        rating_applied: row.try_get::<i64, _>("rating_applied")? != 0,
        turn_started_at: meta.turn_started_at.unwrap_or(updated_at),
        meta,
        created_at: row.try_get("created_at")?,
        updated_at,
        ai_epoch: 0,
        clock_epoch: 0,
        id,
    })
}

fn summary_from_row(row: &AnyRow) -> ApiResult<GameSummary> {
    let eco: Option<String> = row.try_get("opening_eco")?;
    let name: Option<String> = row.try_get("opening_name")?;
    let status: String = row.try_get("status")?;
    let mode: String = row.try_get("mode")?;
    Ok(GameSummary {
        id: row.try_get("id")?,
        mode: GameMode::parse(&mode).unwrap_or(GameMode::Imported),
        status: GameStatus::parse(&status).unwrap_or(GameStatus::Finished),
        result: row.try_get("result")?,
        termination: row.try_get("termination")?,
        white: parse_json(&row.try_get::<String, _>("white")?, "white")?,
        black: parse_json(&row.try_get::<String, _>("black")?, "black")?,
        opening: match (eco, name) {
            (Some(eco), Some(name)) => Some(OpeningRef { eco, name }),
            _ => None,
        },
        created_at: row.try_get("created_at")?,
        updated_at: row.try_get("updated_at")?,
        ply_count: row.try_get("ply_count")?,
        has_analysis: row.try_get::<i64, _>("has_analysis")? != 0,
    })
}

// ------------------------------------------------------------------ helpers

/// Human-like reply delay: `clamp(think_time_ms, 250, 2500)`, shortened when the clock is low.
pub fn reply_delay_ms(think_time_ms: i64, remaining_ms: Option<i64>, scale: f64) -> i64 {
    let mut d = think_time_ms.clamp(250, 2500);
    if let Some(rem) = remaining_ms
        && rem < 20_000
    {
        d = d.min(rem / 20);
    }
    ((d as f64) * scale).round().max(0.0) as i64
}

fn termination_tag(t: Option<Termination>) -> &'static str {
    match t {
        Some(Termination::Timeout) => "Time forfeit",
        Some(Termination::Aborted) => "Abandoned",
        Some(Termination::MaxPlies) => "Adjudication",
        Some(_) => "Normal",
        None => "Unterminated",
    }
}

impl App {
    fn active_session(&self, id: &str) -> Option<Arc<Mutex<GameSession>>> {
        self.games.get(id).map(|e| e.value().clone())
    }

    pub(crate) fn broadcast_state(&self, s: &GameSession) {
        let topic = game_topic(&s.id);
        if self.hub.has_subscribers(&topic) {
            self.hub
                .publish(&topic, &json!({ "type": "state", "game": s.to_state(now_ms()) }));
        }
    }

    fn broadcast_error(&self, id: &str, message: &str) {
        self.hub
            .publish(&game_topic(id), &json!({ "type": "error", "message": message }));
    }

    async fn load_session(&self, id: &str) -> ApiResult<GameSession> {
        let row = sqlx::query("SELECT * FROM games WHERE id = $1")
            .bind(id)
            .fetch_optional(&self.db.pool)
            .await?
            .ok_or_else(|| ApiError::not_found(format!("game {id} not found")))?;
        session_from_row(&row)
    }

    /// Current state of a game (active games from memory, others from the DB).
    pub async fn game_state(&self, id: &str) -> ApiResult<GameState> {
        if let Some(s) = self.active_session(id) {
            let s = s.lock().await;
            return Ok(s.to_state(now_ms()));
        }
        Ok(self.load_session(id).await?.to_state(now_ms()))
    }

    /// Snapshot of a game session (memory or DB).
    pub async fn game_session(&self, id: &str) -> ApiResult<GameSession> {
        if let Some(s) = self.active_session(id) {
            return Ok(s.lock().await.clone());
        }
        self.load_session(id).await
    }

    pub async fn game_exists(&self, id: &str) -> ApiResult<bool> {
        if self.games.contains_key(id) {
            return Ok(true);
        }
        Ok(sqlx::query("SELECT id FROM games WHERE id = $1")
            .bind(id)
            .fetch_optional(&self.db.pool)
            .await?
            .is_some())
    }

    // -------------------------------------------------------------- create

    pub async fn create_game(self: &Arc<Self>, req: CreateGame) -> ApiResult<GameState> {
        let mode = match req.mode.as_str() {
            "human_vs_ai" => GameMode::HumanVsAi,
            "ai_vs_ai" => GameMode::AiVsAi,
            "human_vs_human" => GameMode::HumanVsHuman,
            other => {
                return Err(ApiError::bad_request(format!(
                    "mode must be human_vs_ai, ai_vs_ai or human_vs_human (got '{other}')"
                )));
            }
        };
        let start_fen = req
            .start_fen
            .as_deref()
            .map(str::trim)
            .filter(|f| !f.is_empty())
            .unwrap_or(START_FEN);
        let game = Game::from_fen(start_fen)?;
        if game.is_over() {
            return Err(ApiError::bad_request("start_fen is already a finished position"));
        }
        let clock = match req.time_control {
            Some(tc) => {
                if tc.base_ms < 1_000 || tc.base_ms > 6 * 3_600_000 {
                    return Err(ApiError::bad_request("time_control.base_ms must be within 1000..21600000"));
                }
                if tc.increment_ms < 0 || tc.increment_ms > 180_000 {
                    return Err(ApiError::bad_request("time_control.increment_ms must be within 0..180000"));
                }
                Some(Clock::new(tc.base_ms, tc.increment_ms))
            }
            None => None,
        };

        let player = match req.player_id.as_deref().filter(|p| !p.is_empty()) {
            Some(pid) => Some(self.get_player(pid).await?),
            None => None,
        };
        let human_side = |p: &Option<Player>, fallback: &str| Side {
            kind: SideKind::Human,
            name: p.as_ref().map_or_else(|| fallback.to_string(), |p| p.name.clone()),
            player_id: p.as_ref().map(|p| p.id.clone()),
            profile_id: None,
            personality: None,
            model_id: None,
            elo: p.as_ref().map_or(1500, |p| p.rating.round() as i32),
        };

        let (white, black) = match mode {
            GameMode::HumanVsAi => {
                if player.is_none() {
                    return Err(ApiError::bad_request("player_id is required for human_vs_ai"));
                }
                let spec = req.ai.clone().unwrap_or(AiSpec {
                    profile_id: "intermediate".into(),
                    ..Default::default()
                });
                let ai = self.resolve_ai(&spec).await?;
                let human = human_side(&player, "Player");
                let color = match req.human_color.as_deref().unwrap_or("white") {
                    "random" => {
                        if rand::random::<bool>() { Color::White } else { Color::Black }
                    }
                    c => parse_color(c).ok_or_else(|| {
                        ApiError::bad_request("human_color must be white, black or random")
                    })?,
                };
                match color {
                    Color::White => (human, ai),
                    Color::Black => (ai, human),
                }
            }
            GameMode::AiVsAi => {
                let default = AiSpec {
                    profile_id: "intermediate".into(),
                    ..Default::default()
                };
                let w = self.resolve_ai(req.white_ai.as_ref().unwrap_or(&default)).await?;
                let b = self.resolve_ai(req.black_ai.as_ref().unwrap_or(&default)).await?;
                (w, b)
            }
            GameMode::HumanVsHuman => (human_side(&player, "White"), human_side(&None, "Black")),
            GameMode::Imported => unreachable!(),
        };

        let now = now_ms();
        let session = GameSession {
            id: new_id(),
            mode,
            status: GameStatus::Active,
            result: GameResult::Ongoing,
            termination: None,
            white,
            black,
            game,
            moves: Vec::new(),
            clock,
            ai_thinking: false,
            last_ai: None,
            opening: None,
            tournament_id: None,
            has_analysis: false,
            player_id: player.map(|p| p.id),
            rating_applied: false,
            meta: GameMeta::default(),
            created_at: now,
            updated_at: now,
            turn_started_at: now,
            ai_epoch: 0,
            clock_epoch: 0,
        };
        insert_session(&self.db, &session).await?;
        tracing::info!(game_id = %session.id, mode = mode.as_str(), "game created");
        // register before scheduling so the AI task can find the session
        let id = session.id.clone();
        let handle = Arc::new(Mutex::new(session));
        self.games.insert(id, handle.clone());
        let mut s = handle.lock().await;
        self.schedule_ai_if_needed(&mut s);
        Ok(s.to_state(now))
    }

    // -------------------------------------------------------------- moves

    /// Applies a validated move to the session (clock, records, opening). The caller persists.
    fn apply_move(
        &self,
        s: &mut GameSession,
        uci: &str,
        insight: Option<AiInsight>,
        now: i64,
    ) -> Result<(), chess_core::ChessError> {
        let mover = s.game.turn();
        let played = s.game.play_uci(uci)?;
        let clock_ms = match s.clock.as_mut() {
            Some(c) => c.press(mover, now, played.ply >= 2).ok(),
            None => None,
        };
        s.moves.push(MoveRecord {
            ply: played.ply,
            uci: played.uci,
            san: played.san,
            fen_after: played.fen_after,
            color: color_name(mover).to_string(),
            clock_ms,
            think_ms: (now - s.turn_started_at).max(0),
        });
        s.turn_started_at = now;
        s.updated_at = now;
        if let Some(i) = insight {
            s.last_ai = Some(i);
        }
        if (s.moves.len() <= 40 || s.opening.is_none())
            && let Some(o) = self.openings.classify_game(&s.game)
        {
            s.opening = Some(OpeningRef { eco: o.eco, name: o.name });
        }
        Ok(())
    }

    /// Checks the running clock; finishes the game on flag fall. Returns true if it ended.
    async fn check_flag(self: &Arc<Self>, s: &mut GameSession, now: i64) -> ApiResult<bool> {
        if !s.is_active() {
            return Ok(false);
        }
        let flagged = s.clock.as_mut().and_then(|c| c.check_flag(now));
        if let Some(color) = flagged {
            let result = s.game.timeout_result(color);
            self.finish(s, result, Termination::Timeout, GameStatus::Finished)
                .await?;
            return Ok(true);
        }
        Ok(false)
    }

    /// After a move: finish on rules termination, otherwise persist, arm clock and AI.
    async fn after_move(self: &Arc<Self>, s: &mut GameSession) -> ApiResult<()> {
        if let Some(o) = s.game.outcome() {
            return self
                .finish(s, o.result, o.termination, GameStatus::Finished)
                .await;
        }
        save_session(&self.db, s).await?;
        self.arm_clock(s);
        Ok(())
    }

    pub async fn play_human_move(self: &Arc<Self>, id: &str, uci: &str) -> ApiResult<GameState> {
        let Some(handle) = self.active_session(id) else {
            // exists but finished?
            let s = self.load_session(id).await?;
            return Err(ApiError::game_over(format!(
                "game {} is {}",
                s.id,
                s.status.as_str()
            )));
        };
        let mut s = handle.lock().await;
        let now = now_ms();
        if !s.is_active() {
            return Err(ApiError::game_over("the game is over"));
        }
        if self.check_flag(&mut s, now).await? {
            return Err(ApiError::game_over("time is up: the game ended on time"));
        }
        let mover = s.game.turn();
        if s.side(mover).kind != SideKind::Human {
            return Err(ApiError::not_your_turn(format!(
                "it is {}'s turn (AI)",
                color_name(mover)
            )));
        }
        let uci = uci.trim().to_ascii_lowercase();
        self.apply_move(&mut s, &uci, None, now).map_err(|e| match e {
            chess_core::ChessError::GameOver => ApiError::game_over("the game is over"),
            _ => ApiError::illegal_move(format!("{uci} is not legal in this position")),
        })?;
        self.after_move(&mut s).await?;
        self.schedule_ai_if_needed(&mut s);
        self.broadcast_state(&s);
        Ok(s.to_state(now_ms()))
    }

    // -------------------------------------------------------------- AI loop

    pub(crate) fn schedule_ai_if_needed(self: &Arc<Self>, s: &mut GameSession) {
        if !s.ai_to_move() || s.ai_thinking {
            return;
        }
        s.ai_thinking = true;
        s.ai_epoch += 1;
        let epoch = s.ai_epoch;
        let id = s.id.clone();
        self.hub
            .publish(&game_topic(&id), &json!({ "type": "ai_thinking", "game_id": id }));
        let app = self.clone();
        tokio::spawn(async move {
            app.ai_loop(id, epoch).await;
        });
    }

    async fn ai_loop(self: Arc<Self>, id: String, epoch: u64) {
        let mut failures: u32 = 0;
        let mut illegal: u32 = 0;
        loop {
            let Some(handle) = self.active_session(&id) else { return };
            // 1. snapshot the request
            let (req, ai_color, remaining) = {
                let s = handle.lock().await;
                if s.ai_epoch != epoch || !s.ai_to_move() {
                    return;
                }
                let color = s.game.turn();
                let me = s.side(color);
                let opp = s.side(!color);
                let now = now_ms();
                let remaining = s.clock.as_ref().map(|c| c.remaining(color, now));
                let req = SelectMoveRequest {
                    fen: s.game.fen(),
                    start_fen: s.game.start_fen().to_string(),
                    uci_history: s.game.uci_history(),
                    model_id: me.model_id.clone().unwrap_or_default(),
                    profile_id: me.profile_id.clone().unwrap_or_default(),
                    conditioning: Some(PlayerConditioning {
                        target_elo: me.elo,
                        personality: me.personality.clone().unwrap_or_default(),
                        opponent_elo: opp.elo,
                        clock_base_ms: s.clock.as_ref().map_or(0, |c| c.base_ms),
                        clock_increment_ms: s.clock.as_ref().map_or(0, |c| c.increment_ms),
                        remaining_ms: remaining.unwrap_or(0),
                    }),
                    seed: illegal as u64,
                    coach: false,
                };
                (req, color, remaining)
            };
            // 2. ask the network (no lock held)
            let started = Instant::now();
            let resp = match self.ml.select_move(req).await {
                Ok(r) => {
                    failures = 0;
                    r
                }
                Err(e) => {
                    failures += 1;
                    tracing::warn!(game_id = %id, error = %e, failures, "SelectMove failed");
                    if failures == 1 || failures.is_multiple_of(10) {
                        self.broadcast_error(&id, &format!("AI move failed: {e}; retrying"));
                    }
                    let backoff = Duration::from_millis((500u64 << failures.min(4)).min(5_000));
                    tokio::time::sleep(backoff).await;
                    continue;
                }
            };
            // 3. human-like delay
            let delay = reply_delay_ms(
                resp.think_time_ms as i64,
                remaining,
                self.config.ai_delay_scale,
            );
            let elapsed = started.elapsed().as_millis() as i64;
            if delay > elapsed {
                tokio::time::sleep(Duration::from_millis((delay - elapsed) as u64)).await;
            }
            // 4. apply under the lock (re-validated by chess-core)
            let mut s = handle.lock().await;
            if s.ai_epoch != epoch || !s.ai_to_move() || s.game.turn() != ai_color {
                return;
            }
            let now = now_ms();
            match self.check_flag(&mut s, now).await {
                Ok(true) => return,
                Ok(false) => {}
                Err(e) => {
                    tracing::error!(game_id = %id, error = %e, "flag check failed");
                    return;
                }
            }
            let insight = AiInsight::from(&resp);
            if let Err(e) = self.apply_move(&mut s, &resp.uci, Some(insight), now) {
                illegal += 1;
                tracing::error!(game_id = %id, uci = %resp.uci, error = %e, attempt = illegal, "ML service returned an illegal move");
                if illegal >= 3 {
                    self.broadcast_error(&id, "AI produced illegal moves and forfeits the game");
                    let result = GameResult::win_for(!ai_color);
                    if let Err(e) = self
                        .finish(&mut s, result, Termination::Resignation, GameStatus::Finished)
                        .await
                    {
                        tracing::error!(game_id = %id, error = %e, "failed to finish game");
                    }
                    return;
                }
                continue;
            }
            illegal = 0;
            if let Err(e) = self.after_move(&mut s).await {
                tracing::error!(game_id = %id, error = %e, "failed to persist AI move");
            }
            let again = s.ai_to_move();
            s.ai_thinking = again;
            self.broadcast_state(&s);
            if !again {
                return;
            }
            drop(s);
            self.hub
                .publish(&game_topic(&id), &json!({ "type": "ai_thinking", "game_id": id }));
        }
    }

    // -------------------------------------------------------------- clocks

    pub(crate) fn arm_clock(self: &Arc<Self>, s: &mut GameSession) {
        s.clock_epoch += 1;
        if !s.is_active() {
            return;
        }
        let Some((_, ms)) = s.clock.as_ref().and_then(|c| c.ms_until_flag(now_ms())) else {
            return;
        };
        let epoch = s.clock_epoch;
        let id = s.id.clone();
        let app = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(ms.max(0) as u64 + 5)).await;
            let Some(handle) = app.active_session(&id) else { return };
            let mut s = handle.lock().await;
            if s.clock_epoch != epoch {
                return;
            }
            match app.check_flag(&mut s, now_ms()).await {
                Ok(true) => tracing::info!(game_id = %id, "flag fell"),
                Ok(false) => app.arm_clock(&mut s),
                Err(e) => tracing::error!(game_id = %id, error = %e, "flag check failed"),
            }
        });
    }

    // -------------------------------------------------------------- finishing

    /// Ends a game: persists it, applies ratings (human vs AI) and notifies clients.
    pub(crate) async fn finish(
        self: &Arc<Self>,
        s: &mut GameSession,
        result: GameResult,
        termination: Termination,
        status: GameStatus,
    ) -> ApiResult<()> {
        let now = now_ms();
        s.game.set_outcome(result, termination);
        s.status = status;
        s.result = result;
        s.termination = Some(termination);
        if let Some(c) = s.clock.as_mut() {
            c.stop(now);
        }
        s.ai_thinking = false;
        s.ai_epoch += 1;
        s.clock_epoch += 1;
        s.updated_at = now;
        save_session(&self.db, s).await?;
        tracing::info!(game_id = %s.id, result = result.as_str(), termination = termination.as_str(), "game finished");
        if s.mode == GameMode::HumanVsAi
            && status == GameStatus::Finished
            && !s.rating_applied
            && let Err(e) = self.apply_game_rating(s).await
        {
            tracing::error!(game_id = %s.id, error = %e, "failed to update rating");
        }
        self.broadcast_state(s);
        self.games.remove(&s.id);
        Ok(())
    }

    async fn apply_game_rating(self: &Arc<Self>, s: &mut GameSession) -> ApiResult<()> {
        let (human_color, human, ai) = if s.white.kind == SideKind::Human {
            (Color::White, s.white.clone(), s.black.clone())
        } else {
            (Color::Black, s.black.clone(), s.white.clone())
        };
        let Some(pid) = human.player_id.clone() else { return Ok(()) };
        let Some(score) = s.result.score_for(human_color) else { return Ok(()) };
        self.record_game_rating(&pid, &s.id, ai.elo as f64, score).await?;
        s.rating_applied = true;
        sqlx::query("UPDATE games SET rating_applied = 1 WHERE id = $1")
            .bind(&s.id)
            .execute(&self.db.pool)
            .await?;
        // adaptive calibration on the ML side (best effort)
        let report = ml_client::GameResultReport {
            profile_id: ai.profile_id.clone().unwrap_or_default(),
            personality: ai.personality.clone().unwrap_or_default(),
            model_id: ai.model_id.clone().unwrap_or_default(),
            opponent_rating: human.elo as f64,
            ai_score: 1.0 - score,
            game_id: s.id.clone(),
        };
        let app = self.clone();
        tokio::spawn(async move {
            if let Err(e) = app.ml.report_game_result(report).await {
                tracing::warn!(error = %e, "ReportGameResult failed");
            }
        });
        Ok(())
    }

    // -------------------------------------------------------------- resign / draw / abort

    pub async fn resign(self: &Arc<Self>, id: &str, body: ResignBody) -> ApiResult<GameState> {
        let handle = self.require_active(id).await?;
        let mut s = handle.lock().await;
        if !s.is_active() {
            return Err(ApiError::game_over("the game is over"));
        }
        let requested = match body.color.as_deref() {
            Some(c) => Some(parse_color(c).ok_or_else(|| ApiError::bad_request("color must be white or black"))?),
            None => None,
        };
        let color = match s.mode {
            GameMode::HumanVsAi => {
                let human = if s.white.kind == SideKind::Human { Color::White } else { Color::Black };
                if let Some(c) = requested
                    && c != human
                {
                    return Err(ApiError::bad_request("only the human side can resign"));
                }
                human
            }
            _ => requested.unwrap_or_else(|| s.game.turn()),
        };
        self.finish(&mut s, GameResult::win_for(!color), Termination::Resignation, GameStatus::Finished)
            .await?;
        Ok(s.to_state(now_ms()))
    }

    pub async fn offer_draw(self: &Arc<Self>, id: &str) -> ApiResult<GameState> {
        let handle = self.require_active(id).await?;
        let (mode, ply, ai_color, eval_req) = {
            let s = handle.lock().await;
            if !s.is_active() {
                return Err(ApiError::game_over("the game is over"));
            }
            let ai_color = if s.white.kind == SideKind::Ai { Color::White } else { Color::Black };
            let ai = s.side(ai_color);
            let req = EvaluateRequest {
                fen: s.game.fen(),
                start_fen: s.game.start_fen().to_string(),
                uci_history: s.game.uci_history(),
                model_id: ai.model_id.clone().unwrap_or_default(),
                conditioning: Some(PlayerConditioning {
                    target_elo: ai.elo,
                    personality: ai.personality.clone().unwrap_or_default(),
                    opponent_elo: s.side(!ai_color).elo,
                    ..Default::default()
                }),
                top_k: 1,
                score_moves: Vec::new(),
            };
            (s.mode, s.game.ply(), ai_color, req)
        };
        match mode {
            GameMode::HumanVsHuman => {}
            GameMode::AiVsAi | GameMode::Imported => {
                return Err(ApiError::conflict("draw offers are only possible against a human or AI opponent in a human game"));
            }
            GameMode::HumanVsAi => {
                if ply < 40 {
                    return Err(ApiError::conflict("the AI declines the draw offer (too early: ply < 40)"));
                }
                let side_to_move = {
                    let s = handle.lock().await;
                    s.game.turn()
                };
                let ai_score = match self.ml.evaluate(eval_req).await {
                    Ok(r) => r.eval.map(|e| {
                        let es = e.expected_score as f64;
                        if side_to_move == ai_color { es } else { 1.0 - es }
                    }),
                    Err(e) => {
                        tracing::warn!(error = %e, "Evaluate failed during draw offer; using last AI eval");
                        handle.lock().await.last_ai.as_ref().map(|a| a.eval.expected_score)
                    }
                };
                match ai_score {
                    Some(es) if (0.40..=0.60).contains(&es) => {}
                    Some(es) => {
                        return Err(ApiError::conflict(format!(
                            "the AI declines the draw offer (expected score {es:.2})"
                        )));
                    }
                    None => return Err(ApiError::conflict("the AI declines the draw offer")),
                }
            }
        }
        let mut s = handle.lock().await;
        if !s.is_active() {
            return Err(ApiError::game_over("the game is over"));
        }
        self.finish(&mut s, GameResult::Draw, Termination::Agreement, GameStatus::Finished)
            .await?;
        Ok(s.to_state(now_ms()))
    }

    pub async fn abort(self: &Arc<Self>, id: &str) -> ApiResult<GameState> {
        let handle = self.require_active(id).await?;
        let mut s = handle.lock().await;
        if !s.is_active() {
            return Err(ApiError::game_over("the game is over"));
        }
        if s.game.ply() >= 2 {
            return Err(ApiError::conflict("a game can only be aborted before ply 2"));
        }
        self.finish(&mut s, GameResult::Ongoing, Termination::Aborted, GameStatus::Aborted)
            .await?;
        Ok(s.to_state(now_ms()))
    }

    async fn require_active(&self, id: &str) -> ApiResult<Arc<Mutex<GameSession>>> {
        match self.active_session(id) {
            Some(h) => Ok(h),
            None => {
                let s = self.load_session(id).await?;
                Err(ApiError::game_over(format!("game {} is {}", s.id, s.status.as_str())))
            }
        }
    }

    // -------------------------------------------------------------- listing

    pub async fn list_games(&self, q: GamesQuery) -> ApiResult<GameList> {
        let limit = q.limit.unwrap_or(50).clamp(1, 500);
        let offset = q.offset.unwrap_or(0).max(0);
        let mut where_parts: Vec<String> = Vec::new();
        let mut args: Vec<String> = Vec::new();
        if let Some(p) = q.player_id.filter(|p| !p.is_empty()) {
            args.push(p);
            where_parts.push(format!("player_id = ${}", args.len()));
        }
        if let Some(st) = q.status.filter(|p| !p.is_empty()) {
            if GameStatus::parse(&st).is_none() {
                return Err(ApiError::bad_request("status must be active, finished or aborted"));
            }
            args.push(st);
            where_parts.push(format!("status = ${}", args.len()));
        }
        if let Some(m) = q.mode.filter(|p| !p.is_empty()) {
            if GameMode::parse(&m).is_none() {
                return Err(ApiError::bad_request("unknown mode"));
            }
            args.push(m);
            where_parts.push(format!("mode = ${}", args.len()));
        }
        let where_sql = if where_parts.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", where_parts.join(" AND "))
        };
        let count_sql = format!("SELECT COUNT(*) AS n FROM games {where_sql}");
        let mut cq = // SAFETY (SQL): only fixed fragments and $n placeholders are interpolated.
        sqlx::query(sqlx::AssertSqlSafe(count_sql));
        for a in &args {
            cq = cq.bind(a.clone());
        }
        let total: i64 = cq.fetch_one(&self.db.pool).await?.try_get("n")?;
        let list_sql = format!(
            "SELECT id, mode, status, result, termination, white, black, opening_eco, opening_name,
                    created_at, updated_at, ply_count, has_analysis
             FROM games {where_sql} ORDER BY created_at DESC, id DESC LIMIT ${} OFFSET ${}",
            args.len() + 1,
            args.len() + 2
        );
        let mut lq = sqlx::query(sqlx::AssertSqlSafe(list_sql));
        for a in &args {
            lq = lq.bind(a.clone());
        }
        let rows = lq.bind(limit).bind(offset).fetch_all(&self.db.pool).await?;
        let games = rows.iter().map(summary_from_row).collect::<ApiResult<Vec<_>>>()?;
        Ok(GameList { games, total })
    }

    // -------------------------------------------------------------- PGN

    pub async fn export_pgn(&self, id: &str) -> ApiResult<String> {
        let s = self.game_session(id).await?;
        let mut tags: Vec<(String, String)> = Vec::new();
        if s.mode == GameMode::Imported && !s.meta.tags.is_empty() {
            tags = s.meta.tags.clone();
            tags.retain(|(k, _)| !k.eq_ignore_ascii_case("Result"));
        } else {
            let event = s.meta.event.clone().unwrap_or_else(|| match s.mode {
                GameMode::HumanVsAi => "Human vs AI".into(),
                GameMode::AiVsAi => "AI vs AI".into(),
                GameMode::HumanVsHuman => "Human vs Human".into(),
                GameMode::Imported => "Imported game".into(),
            });
            let tc = s.clock.as_ref().map_or_else(
                || "-".to_string(),
                |c| format!("{}+{}", c.base_ms / 1000, c.increment_ms / 1000),
            );
            tags.extend([
                ("Event".to_string(), event),
                ("Site".to_string(), "Neural Chess Trainer".to_string()),
                ("Date".to_string(), pgn_date(s.created_at)),
                ("Round".to_string(), "-".to_string()),
                ("White".to_string(), s.white.name.clone()),
                ("Black".to_string(), s.black.name.clone()),
                ("WhiteElo".to_string(), s.white.elo.to_string()),
                ("BlackElo".to_string(), s.black.elo.to_string()),
                ("TimeControl".to_string(), tc),
                ("Termination".to_string(), termination_tag(s.termination).to_string()),
                ("GameId".to_string(), s.id.clone()),
            ]);
            if let Some(o) = &s.opening {
                tags.push(("ECO".into(), o.eco.clone()));
                tags.push(("Opening".into(), o.name.clone()));
            }
        }
        let moves: Vec<PgnMove> = s
            .moves
            .iter()
            .map(|m| PgnMove { san: m.san.clone(), clock_ms: m.clock_ms })
            .collect();
        Ok(write_pgn(&tags, s.game.start_fen(), &moves, s.result))
    }

    pub async fn import_pgn(&self, body: ImportBody) -> ApiResult<Vec<GameState>> {
        if body.pgn.trim().is_empty() {
            return Err(ApiError::bad_request("pgn is empty"));
        }
        if body.pgn.len() > 20 * 1024 * 1024 {
            return Err(ApiError::bad_request("pgn is too large (max 20 MB)"));
        }
        let player = match body.player_id.as_deref().filter(|p| !p.is_empty()) {
            Some(pid) => Some(self.get_player(pid).await?),
            None => None,
        };
        let parsed = parse_pgn(&body.pgn);
        let mut states = Vec::new();
        let mut errors = Vec::new();
        for (idx, pg) in parsed.into_iter().enumerate() {
            if pg.moves.is_empty() && pg.error.is_some() {
                errors.push(format!("game {}: {}", idx + 1, pg.error.unwrap_or_default()));
                continue;
            }
            let game = match pg.to_game() {
                Ok(g) => g,
                Err(e) => {
                    errors.push(format!("game {}: {e}", idx + 1));
                    continue;
                }
            };
            if let Some(e) = &pg.error {
                tracing::warn!(game = idx + 1, error = %e, "PGN game truncated at an illegal move");
            }
            let tag = |k: &str| pg.tag(k).map(str::to_string).filter(|v| !v.is_empty() && v != "?");
            let elo = |k: &str| tag(k).and_then(|v| v.parse::<i32>().ok()).unwrap_or(1500);
            let mk_side = |name: Option<String>, elo: i32| {
                let name = name.unwrap_or_else(|| "?".into());
                let pid = player
                    .as_ref()
                    .filter(|p| p.name.eq_ignore_ascii_case(&name))
                    .map(|p| p.id.clone());
                Side {
                    kind: SideKind::Human,
                    name,
                    player_id: pid,
                    profile_id: None,
                    personality: None,
                    model_id: None,
                    elo,
                }
            };
            let white = mk_side(tag("White"), elo("WhiteElo"));
            let black = mk_side(tag("Black"), elo("BlackElo"));
            let rules = game.outcome();
            let mut result = pg.result;
            let termination = match rules {
                Some(o) => {
                    result = o.result;
                    Some(o.termination)
                }
                None => match result {
                    GameResult::Ongoing => None,
                    GameResult::Draw => Some(Termination::Agreement),
                    _ => match tag("Termination").map(|t| t.to_ascii_lowercase()) {
                        Some(t) if t.contains("time") => Some(Termination::Timeout),
                        Some(t) if t.contains("abandon") => Some(Termination::Aborted),
                        _ => Some(Termination::Resignation),
                    },
                },
            };
            let mut game = game;
            if let Some(t) = termination {
                game.set_outcome(result, t);
            }
            let created_at = now_ms();
            let moves: Vec<MoveRecord> = game
                .moves()
                .iter()
                .zip(pg.moves.iter())
                .map(|(m, pm)| MoveRecord {
                    ply: m.ply,
                    uci: m.uci.clone(),
                    san: m.san.clone(),
                    fen_after: m.fen_after.clone(),
                    color: color_name(m.color).to_string(),
                    clock_ms: pm.clock_ms,
                    think_ms: 0,
                })
                .collect();
            let opening = match (tag("ECO"), tag("Opening")) {
                (Some(eco), Some(name)) => Some(OpeningRef { eco, name }),
                _ => self
                    .openings
                    .classify_game(&game)
                    .map(|o| OpeningRef { eco: o.eco, name: o.name }),
            };
            let session = GameSession {
                id: new_id(),
                mode: GameMode::Imported,
                status: GameStatus::Finished,
                result,
                termination,
                white,
                black,
                game,
                moves,
                clock: None,
                ai_thinking: false,
                last_ai: None,
                opening,
                tournament_id: None,
                has_analysis: false,
                player_id: player.as_ref().map(|p| p.id.clone()),
                rating_applied: true,
                meta: GameMeta { tags: pg.tags.clone(), turn_started_at: None, event: tag("Event") },
                created_at,
                updated_at: created_at,
                turn_started_at: created_at,
                ai_epoch: 0,
                clock_epoch: 0,
            };
            insert_session(&self.db, &session).await?;
            states.push(session.to_state(created_at));
        }
        if states.is_empty() {
            let detail = if errors.is_empty() { "no games found".to_string() } else { errors.join("; ") };
            return Err(ApiError::bad_request(format!("could not import PGN: {detail}")));
        }
        tracing::info!(imported = states.len(), skipped = errors.len(), "PGN imported");
        Ok(states)
    }

    // -------------------------------------------------------------- recovery

    /// Reloads active games after a restart; clocks continue from stored timestamps.
    pub async fn recover_games(self: &Arc<Self>) -> anyhow::Result<()> {
        let rows = sqlx::query("SELECT * FROM games WHERE status = 'active'")
            .fetch_all(&self.db.pool)
            .await?;
        let mut recovered = 0;
        for row in rows {
            let mut s = match session_from_row(&row) {
                Ok(s) => s,
                Err(e) => {
                    tracing::error!(error = %e, "cannot recover game");
                    continue;
                }
            };
            let id = s.id.clone();
            let now = now_ms();
            if let Some(o) = s.game.outcome() {
                self.finish(&mut s, o.result, o.termination, GameStatus::Finished)
                    .await
                    .map_err(|e| anyhow::anyhow!(e))?;
                continue;
            }
            if self.check_flag(&mut s, now).await.map_err(|e| anyhow::anyhow!(e))? {
                continue;
            }
            let handle = Arc::new(Mutex::new(s));
            self.games.insert(id, handle.clone());
            let mut s = handle.lock().await;
            self.arm_clock(&mut s);
            self.schedule_ai_if_needed(&mut s);
            recovered += 1;
        }
        if recovered > 0 {
            tracing::info!(recovered, "active games reloaded");
        }
        Ok(())
    }

    /// Marks a game as analysed (memory + DB).
    pub(crate) async fn set_has_analysis(&self, id: &str) -> ApiResult<()> {
        sqlx::query("UPDATE games SET has_analysis = 1 WHERE id = $1")
            .bind(id)
            .execute(&self.db.pool)
            .await?;
        if let Some(h) = self.active_session(id) {
            h.lock().await.has_analysis = true;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::reply_delay_ms;

    #[test]
    fn delay_rules() {
        assert_eq!(reply_delay_ms(100, None, 1.0), 250);
        assert_eq!(reply_delay_ms(1_000, None, 1.0), 1_000);
        assert_eq!(reply_delay_ms(9_000, None, 1.0), 2_500);
        assert_eq!(reply_delay_ms(9_000, Some(10_000), 1.0), 500);
        assert_eq!(reply_delay_ms(9_000, Some(600_000), 1.0), 2_500);
        assert_eq!(reply_delay_ms(1_000, None, 0.5), 500);
    }
}
