//! Arena tournaments: persisted, run by the `arena` crate with gRPC move pickers, live WS feed.

use std::sync::Arc;
use std::time::{Duration, Instant};

use arena::{
    ArenaEvent, GameRecord, GrpcMovePicker, MovePicker, RunStatus, TournamentConfig, TournamentRunner,
    compute_standings,
};
use chess_core::{Clock, Game, color_name};
use serde_json::json;
use sqlx::Row;
use tokio::sync::{Mutex, mpsc};
use tokio_util::sync::CancellationToken;

use crate::app::App;
use crate::error::{ApiError, ApiResult};
use crate::hub::arena_topic;
use crate::models::*;
use crate::services::games::{GameMeta, GameSession, insert_session};
use crate::util::{new_id, now_ms};

pub struct TournamentHandle {
    pub cancel: CancellationToken,
    pub state: Mutex<Tournament>,
    pub records: Mutex<Vec<GameRecord>>,
    pub sides: Vec<Side>,
}

const BROADCAST_INTERVAL: Duration = Duration::from_millis(250);

fn tournament_value(t: &Tournament, with_crosstable: bool) -> serde_json::Value {
    let mut v = serde_json::to_value(t).unwrap_or_else(|_| json!({}));
    if !with_crosstable && let Some(obj) = v.as_object_mut() {
        obj.remove("crosstable");
    }
    v
}

impl App {
    async fn save_tournament(&self, t: &Tournament) -> ApiResult<()> {
        sqlx::query("UPDATE tournaments SET status = $2, doc = $3, updated_at = $4, name = $5 WHERE id = $1")
            .bind(&t.id)
            .bind(&t.status)
            .bind(serde_json::to_string(t)?)
            .bind(t.updated_at)
            .bind(&t.name)
            .execute(&self.db.pool)
            .await?;
        Ok(())
    }

    pub async fn create_tournament(self: &Arc<Self>, mut config: TournamentConfig) -> ApiResult<Tournament> {
        config.validate().map_err(ApiError::bad_request)?;
        if config.name.trim().is_empty() {
            config.name = format!("Arena {}", crate::util::pgn_date(now_ms()));
        }
        let mut sides = Vec::with_capacity(config.participants.len());
        for p in &config.participants {
            let side = self
                .resolve_ai(&AiSpec {
                    profile_id: p.profile_id.clone(),
                    personality: p.personality.clone(),
                    model_id: p.model_id.clone(),
                    elo: p.elo,
                })
                .await?;
            sides.push(Side {
                name: if p.label.trim().is_empty() { side.name.clone() } else { p.label.clone() },
                ..side
            });
        }
        for (p, s) in config.participants.iter_mut().zip(&sides) {
            if p.label.trim().is_empty() {
                p.label = s.name.clone();
            }
        }
        let labels: Vec<String> = config.participants.iter().map(|p| p.label.clone()).collect();
        let now = now_ms();
        let t = Tournament {
            id: new_id(),
            name: config.name.clone(),
            status: "running".into(),
            games_total: config.total_games(),
            games_finished: 0,
            games_running: 0,
            standings: compute_standings(&labels, &[]),
            crosstable: Vec::new(),
            avg_game_ms: 0.0,
            moves_per_sec: 0.0,
            created_at: now,
            updated_at: now,
            config: config.clone(),
        };
        sqlx::query(
            "INSERT INTO tournaments (id, name, status, doc, created_at, updated_at) VALUES ($1, $2, $3, $4, $5, $6)",
        )
        .bind(&t.id)
        .bind(&t.name)
        .bind(&t.status)
        .bind(serde_json::to_string(&t)?)
        .bind(t.created_at)
        .bind(t.updated_at)
        .execute(&self.db.pool)
        .await?;

        let elos: Vec<i32> = sides.iter().map(|s| s.elo).collect();
        let pickers: Vec<Arc<dyn MovePicker>> = sides
            .iter()
            .map(|s| {
                Arc::new(TournamentPicker {
                    inner: GrpcMovePicker {
                        client: self.ml.clone(),
                        profile_id: s.profile_id.clone().unwrap_or_default(),
                        personality: s.personality.clone().unwrap_or_default(),
                        model_id: s.model_id.clone().unwrap_or_default(),
                        elo: s.elo,
                        opponent_elo: 0,
                    },
                    elos: elos.clone(),
                }) as Arc<dyn MovePicker>
            })
            .collect();
        let handle = Arc::new(TournamentHandle {
            cancel: CancellationToken::new(),
            state: Mutex::new(t.clone()),
            records: Mutex::new(Vec::new()),
            sides,
        });
        self.tournaments.insert(t.id.clone(), handle.clone());
        let (tx, rx) = mpsc::unbounded_channel();
        let runner = TournamentRunner::new(config, pickers)
            .with_events(tx)
            .with_cancel(handle.cancel.clone())
            .with_seed(rand::random());
        let app = self.clone();
        let id = t.id.clone();
        tokio::spawn(async move {
            let consumer = tokio::spawn(app.clone().consume_arena_events(id.clone(), handle.clone(), rx));
            let outcome = runner.run().await;
            let _ = consumer.await;
            app.finish_tournament(&id, &handle, outcome.status, outcome.elapsed_ms).await;
        });
        tracing::info!(tournament_id = %t.id, games = t.games_total, "tournament started");
        Ok(t)
    }

    async fn consume_arena_events(
        self: Arc<Self>,
        id: String,
        handle: Arc<TournamentHandle>,
        mut rx: mpsc::UnboundedReceiver<ArenaEvent>,
    ) {
        let topic = arena_topic(&id);
        let started = Instant::now();
        let mut total_plies: u64 = 0;
        let mut dirty = false;
        let mut last_sent = Instant::now() - BROADCAST_INTERVAL;
        let mut ticker = tokio::time::interval(BROADCAST_INTERVAL);
        loop {
            tokio::select! {
                ev = rx.recv() => {
                    let Some(ev) = ev else { break };
                    match ev {
                        ArenaEvent::GameStarted { .. } => {
                            handle.state.lock().await.games_running += 1;
                            dirty = true;
                        }
                        ArenaEvent::Move { game_id, ply, uci, san, fen, .. } => {
                            total_plies += 1;
                            self.hub.publish(&topic, &json!({
                                "type": "move", "game_id": game_id, "fen": fen, "uci": uci, "san": san, "ply": ply
                            }));
                        }
                        ArenaEvent::GameFinished(record) => {
                            if let Err(e) = self.persist_arena_game(&id, &handle, &record).await {
                                tracing::error!(tournament_id = %id, error = %e, "failed to persist arena game");
                            }
                            let mut records = handle.records.lock().await;
                            records.push((*record).clone());
                            let mut t = handle.state.lock().await;
                            t.games_running = t.games_running.saturating_sub(1);
                            t.games_finished = records.len();
                            t.crosstable.push(CrosstableEntry {
                                white: record.white,
                                black: record.black,
                                result: record.result.as_str().to_string(),
                                game_id: record.game_id.clone(),
                                plies: record.plies,
                                opening: record.opening.clone(),
                            });
                            let labels: Vec<String> = t.config.participants.iter().map(|p| p.label.clone()).collect();
                            t.standings = compute_standings(&labels, &records);
                            t.avg_game_ms = records.iter().map(|r| r.duration_ms as f64).sum::<f64>() / records.len() as f64;
                            let secs = started.elapsed().as_secs_f64().max(1e-3);
                            t.moves_per_sec = ((total_plies as f64 / secs) * 100.0).round() / 100.0;
                            t.updated_at = now_ms();
                            if let Err(e) = self.save_tournament(&t).await {
                                tracing::error!(tournament_id = %id, error = %e, "failed to persist tournament");
                            }
                            dirty = true;
                        }
                    }
                }
                _ = ticker.tick() => {}
            }
            if dirty && last_sent.elapsed() >= BROADCAST_INTERVAL {
                let t = handle.state.lock().await;
                self.hub.publish(&topic, &json!({ "type": "tournament", "tournament": &*t }));
                last_sent = Instant::now();
                dirty = false;
            }
        }
    }

    async fn persist_arena_game(&self, tournament_id: &str, handle: &TournamentHandle, r: &GameRecord) -> ApiResult<()> {
        let ucis: Vec<String> = r.moves.iter().map(|m| m.uci.clone()).collect();
        let mut game = Game::from_uci_moves(&r.start_fen, &ucis)?;
        game.set_outcome(r.result, r.termination);
        let name = handle.state.lock().await.name.clone();
        let moves = r
            .moves
            .iter()
            .map(|m| MoveRecord {
                ply: m.ply,
                uci: m.uci.clone(),
                san: m.san.clone(),
                fen_after: m.fen_after.clone(),
                color: color_name(m.color).to_string(),
                clock_ms: None,
                think_ms: 0,
            })
            .collect();
        let opening = match (&r.opening_eco, &r.opening) {
            (Some(eco), Some(name)) => Some(OpeningRef { eco: eco.clone(), name: name.clone() }),
            _ => self.openings.classify_game(&game).map(|o| OpeningRef { eco: o.eco, name: o.name }),
        };
        let session = GameSession {
            id: r.game_id.clone(),
            mode: GameMode::AiVsAi,
            status: GameStatus::Finished,
            result: r.result,
            termination: Some(r.termination),
            white: handle.sides[r.white].clone(),
            black: handle.sides[r.black].clone(),
            game,
            moves,
            clock: None::<Clock>,
            ai_thinking: false,
            last_ai: None,
            opening,
            tournament_id: Some(tournament_id.to_string()),
            has_analysis: false,
            player_id: None,
            rating_applied: true,
            meta: GameMeta { tags: Vec::new(), turn_started_at: None, event: Some(name) },
            created_at: r.started_at,
            updated_at: r.finished_at,
            turn_started_at: r.finished_at,
            ai_epoch: 0,
            clock_epoch: 0,
        };
        insert_session(&self.db, &session).await
    }

    async fn finish_tournament(&self, id: &str, handle: &TournamentHandle, status: RunStatus, elapsed_ms: u64) {
        let mut t = handle.state.lock().await;
        t.status = match &status {
            RunStatus::Finished => "finished",
            RunStatus::Cancelled => "cancelled",
            RunStatus::Failed(_) => "failed",
        }
        .to_string();
        t.games_running = 0;
        if elapsed_ms > 0 {
            let plies: u64 = handle.records.lock().await.iter().map(|r| r.plies as u64).sum();
            t.moves_per_sec = (plies as f64 / (elapsed_ms as f64 / 1000.0) * 100.0).round() / 100.0;
        }
        t.updated_at = now_ms();
        if let RunStatus::Failed(e) = &status {
            tracing::error!(tournament_id = %id, error = %e, "tournament failed");
        } else {
            tracing::info!(tournament_id = %id, status = %t.status, "tournament ended");
        }
        if let Err(e) = self.save_tournament(&t).await {
            tracing::error!(tournament_id = %id, error = %e, "failed to persist tournament");
        }
        self.hub.publish(&arena_topic(id), &json!({ "type": "tournament", "tournament": &*t }));
        drop(t);
        self.tournaments.remove(id);
    }

    pub async fn get_tournament(&self, id: &str) -> ApiResult<Tournament> {
        if let Some(h) = self.tournaments.get(id).map(|e| e.value().clone()) {
            return Ok(h.state.lock().await.clone());
        }
        let row = sqlx::query("SELECT doc FROM tournaments WHERE id = $1")
            .bind(id)
            .fetch_optional(&self.db.pool)
            .await?
            .ok_or_else(|| ApiError::not_found(format!("tournament {id} not found")))?;
        Ok(serde_json::from_str(&row.try_get::<String, _>("doc")?)?)
    }

    pub async fn get_tournament_value(&self, id: &str) -> ApiResult<serde_json::Value> {
        Ok(tournament_value(&self.get_tournament(id).await?, true))
    }

    pub async fn list_tournaments(&self) -> ApiResult<Vec<serde_json::Value>> {
        let rows = sqlx::query("SELECT id, doc FROM tournaments ORDER BY created_at DESC, id DESC LIMIT 200")
            .fetch_all(&self.db.pool)
            .await?;
        let mut out = Vec::with_capacity(rows.len());
        for r in rows {
            let id: String = r.try_get("id")?;
            let t: Tournament = match self.tournaments.get(&id).map(|e| e.value().clone()) {
                Some(h) => h.state.lock().await.clone(),
                None => serde_json::from_str(&r.try_get::<String, _>("doc")?)?,
            };
            out.push(tournament_value(&t, false));
        }
        Ok(out)
    }

    pub async fn cancel_tournament(&self, id: &str) -> ApiResult<serde_json::Value> {
        let Some(h) = self.tournaments.get(id).map(|e| e.value().clone()) else {
            let t = self.get_tournament(id).await?;
            return Err(ApiError::conflict(format!("tournament is already {}", t.status)));
        };
        h.cancel.cancel();
        let mut t = h.state.lock().await;
        if t.status == "running" {
            t.status = "cancelled".into();
            t.updated_at = now_ms();
            self.save_tournament(&t).await?;
        }
        Ok(tournament_value(&t, true))
    }

    /// Tournaments interrupted by a restart cannot resume: mark them failed.
    pub async fn recover_tournaments(&self) -> anyhow::Result<()> {
        let rows = sqlx::query("SELECT id, doc FROM tournaments WHERE status = 'running'")
            .fetch_all(&self.db.pool)
            .await?;
        for r in rows {
            let id: String = r.try_get("id")?;
            let doc: String = r.try_get("doc")?;
            if let Ok(mut t) = serde_json::from_str::<Tournament>(&doc) {
                t.status = "failed".into();
                t.games_running = 0;
                t.updated_at = now_ms();
                self.save_tournament(&t).await.map_err(|e| anyhow::anyhow!(e))?;
                tracing::warn!(tournament_id = %id, "tournament interrupted by restart marked as failed");
            }
        }
        Ok(())
    }
}

/// gRPC picker that sets the opponent Elo from the actual pairing.
struct TournamentPicker {
    inner: GrpcMovePicker,
    elos: Vec<i32>,
}

#[async_trait::async_trait]
impl MovePicker for TournamentPicker {
    async fn pick(&self, req: &arena::MoveRequest) -> Result<arena::PickedMove, arena::PickError> {
        let mut p = self.inner.clone();
        p.opponent_elo = self.elos.get(req.opponent).copied().unwrap_or(0);
        p.pick(req).await
    }
}
