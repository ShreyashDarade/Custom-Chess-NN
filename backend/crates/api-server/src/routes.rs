//! REST handlers (docs/API.md).

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::Value;

use crate::app::AppState;
use crate::error::{ApiError, ApiJson, ApiQuery, ApiResult, optional_json};
use crate::models::*;

// ------------------------------------------------------------------ system

pub async fn health(
    State(app): State<AppState>,
    view: Option<axum::Extension<crate::access::PublicView>>,
) -> Json<Health> {
    let (db_ok, ml) = tokio::join!(app.db.ping(), app.ml.health());
    let ml_service = match ml {
        Ok(h) => MlHealth {
            status: "up".into(),
            device: Some(h.device).filter(|d| !d.is_empty()),
            default_model_id: Some(h.default_model_id).filter(|d| !d.is_empty()),
            error: None,
        },
        Err(e) => MlHealth {
            status: "down".into(),
            device: None,
            default_model_id: None,
            error: Some(e.to_string()),
        },
    };
    let stockfish = StockfishHealth {
        available: app.stockfish.is_available(),
        name: app.stockfish.name(),
    };
    let ok = db_ok && ml_service.status == "up" && stockfish.available;
    Json(Health {
        status: if ok { "ok" } else { "degraded" }.into(),
        version: env!("CARGO_PKG_VERSION").into(),
        database: app.db.kind.as_str().into(),
        ml_service,
        stockfish,
        public_mode: view.map_or(app.config.public_mode, |axum::Extension(v)| v.0),
    })
}

pub async fn api_not_found() -> ApiError {
    ApiError::not_found("no such API endpoint")
}

// ------------------------------------------------------------------ ML proxies

pub async fn opponents(State(app): State<AppState>) -> ApiResult<Json<ml_client::OpponentCatalog>> {
    let c = app.ml.opponent_catalog().await?;
    *app.catalog_cache.lock().expect("catalog lock") = Some((std::time::Instant::now(), c.clone()));
    Ok(Json(c))
}

pub async fn list_models(State(app): State<AppState>) -> ApiResult<Json<ml_client::ListModelsResponse>> {
    Ok(Json(app.ml.list_models().await?))
}

pub async fn set_default_model(
    State(app): State<AppState>,
    ApiJson(body): ApiJson<SetDefaultModel>,
) -> ApiResult<Json<ml_client::ListModelsResponse>> {
    if body.model_id.trim().is_empty() {
        return Err(ApiError::bad_request("model_id is required"));
    }
    Ok(Json(app.ml.set_default_model(body.model_id.trim()).await?))
}

// ------------------------------------------------------------------ players

pub async fn create_player(
    State(app): State<AppState>,
    ApiJson(body): ApiJson<CreatePlayer>,
) -> ApiResult<(StatusCode, Json<Player>)> {
    Ok((StatusCode::CREATED, Json(app.create_player(body).await?)))
}

pub async fn list_players(State(app): State<AppState>) -> ApiResult<Json<Vec<Player>>> {
    Ok(Json(app.list_players().await?))
}

pub async fn get_player(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<Player>> {
    Ok(Json(app.get_player(&id).await?))
}

pub async fn player_stats(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<PlayerStats>> {
    Ok(Json(app.player_stats(&id).await?))
}

pub async fn rating_history(
    State(app): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<Json<Vec<RatingPoint>>> {
    Ok(Json(app.rating_history(&id).await?))
}

// ------------------------------------------------------------------ games

pub async fn create_game(
    State(app): State<AppState>,
    ApiJson(body): ApiJson<CreateGame>,
) -> ApiResult<(StatusCode, Json<GameState>)> {
    Ok((StatusCode::CREATED, Json(app.create_game(body).await?)))
}

pub async fn list_games(
    State(app): State<AppState>,
    ApiQuery(q): ApiQuery<GamesQuery>,
) -> ApiResult<Json<GameList>> {
    Ok(Json(app.list_games(q).await?))
}

#[tracing::instrument(skip_all, fields(game_id = %id))]
pub async fn get_game(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<GameState>> {
    Ok(Json(app.game_state(&id).await?))
}

#[tracing::instrument(skip_all, fields(game_id = %id))]
pub async fn play_move(
    State(app): State<AppState>,
    Path(id): Path<String>,
    ApiJson(body): ApiJson<MoveBody>,
) -> ApiResult<Json<GameState>> {
    Ok(Json(app.play_human_move(&id, &body.uci).await?))
}

#[tracing::instrument(skip_all, fields(game_id = %id))]
pub async fn resign(State(app): State<AppState>, Path(id): Path<String>, body: Bytes) -> ApiResult<Json<GameState>> {
    let body: ResignBody = optional_json(&body)?;
    Ok(Json(app.resign(&id, body).await?))
}

#[tracing::instrument(skip_all, fields(game_id = %id))]
pub async fn offer_draw(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<GameState>> {
    Ok(Json(app.offer_draw(&id).await?))
}

#[tracing::instrument(skip_all, fields(game_id = %id))]
pub async fn abort(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<GameState>> {
    Ok(Json(app.abort(&id).await?))
}

#[tracing::instrument(skip_all, fields(game_id = %id))]
pub async fn export_pgn(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Response> {
    let pgn = app.export_pgn(&id).await?;
    let mut resp = pgn.into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; charset=utf-8"),
    );
    let disposition = format!("attachment; filename=\"game-{id}.pgn\"");
    resp.headers_mut().insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_str(&disposition).unwrap_or(HeaderValue::from_static("attachment")),
    );
    Ok(resp)
}

pub async fn import_pgn(
    State(app): State<AppState>,
    ApiJson(body): ApiJson<ImportBody>,
) -> ApiResult<(StatusCode, Json<Vec<GameState>>)> {
    Ok((StatusCode::CREATED, Json(app.import_pgn(body).await?)))
}

// ------------------------------------------------------------------ analysis

pub async fn suggest_move(
    State(app): State<AppState>,
    ApiJson(body): ApiJson<MoveSuggestionRequest>,
) -> ApiResult<Json<MoveSuggestion>> {
    Ok(Json(app.suggest_move(body).await?))
}

pub async fn analyse_position(
    State(app): State<AppState>,
    ApiJson(body): ApiJson<PositionAnalysisRequest>,
) -> ApiResult<Json<PositionAnalysis>> {
    Ok(Json(app.analyse_position(body).await?))
}

#[tracing::instrument(skip_all, fields(game_id = %id))]
pub async fn analyse_game(
    State(app): State<AppState>,
    Path(id): Path<String>,
    body: Bytes,
) -> ApiResult<Json<GameAnalysis>> {
    let body: GameAnalysisRequest = optional_json(&body)?;
    Ok(Json(app.analyse_game(&id, body.depth).await?))
}

#[tracing::instrument(skip_all, fields(game_id = %id))]
pub async fn get_analysis(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<GameAnalysis>> {
    Ok(Json(app.get_game_analysis(&id).await?))
}

// ------------------------------------------------------------------ openings / puzzles

pub async fn explore_opening(
    State(app): State<AppState>,
    ApiQuery(q): ApiQuery<ExploreQuery>,
) -> ApiResult<Json<OpeningExplorer>> {
    Ok(Json(app.explore_opening(q.fen.as_deref())?))
}

pub async fn next_puzzle(
    State(app): State<AppState>,
    ApiQuery(q): ApiQuery<NextPuzzleQuery>,
) -> ApiResult<Json<Puzzle>> {
    Ok(Json(app.next_puzzle(q).await?))
}

pub async fn puzzle_themes(State(app): State<AppState>) -> Json<Vec<ThemeCount>> {
    Json(app.puzzle_themes())
}

pub async fn attempt_puzzle(
    State(app): State<AppState>,
    Path(id): Path<String>,
    ApiJson(body): ApiJson<PuzzleAttempt>,
) -> ApiResult<Json<PuzzleAttemptResult>> {
    Ok(Json(app.attempt_puzzle(&id, body).await?))
}

// ------------------------------------------------------------------ arena

pub async fn create_tournament(
    State(app): State<AppState>,
    ApiJson(body): ApiJson<arena::TournamentConfig>,
) -> ApiResult<(StatusCode, Json<Tournament>)> {
    Ok((StatusCode::CREATED, Json(app.create_tournament(body).await?)))
}

pub async fn list_tournaments(State(app): State<AppState>) -> ApiResult<Json<Vec<Value>>> {
    Ok(Json(app.list_tournaments().await?))
}

pub async fn get_tournament(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    Ok(Json(app.get_tournament_value(&id).await?))
}

pub async fn cancel_tournament(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    Ok(Json(app.cancel_tournament(&id).await?))
}

// ------------------------------------------------------------------ training proxy

/// Recursively overlays `patch` on `base` (objects merge, everything else replaces).
pub fn merge_json(base: &mut Value, patch: Value) {
    match (base, patch) {
        (Value::Object(b), Value::Object(p)) => {
            for (k, v) in p {
                match b.get_mut(&k) {
                    Some(existing) if existing.is_object() && v.is_object() => merge_json(existing, v),
                    _ => {
                        b.insert(k, v);
                    }
                }
            }
        }
        (b, p) => *b = p,
    }
}

pub async fn default_evolution_config(
    State(app): State<AppState>,
) -> ApiResult<Json<ml_client::EvolutionConfig>> {
    Ok(Json(app.ml.default_evolution_config().await?))
}

pub async fn list_runs(State(app): State<AppState>) -> ApiResult<Json<ml_client::ListRunsResponse>> {
    Ok(Json(app.ml.list_runs().await?))
}

pub async fn start_run(
    State(app): State<AppState>,
    body: Bytes,
) -> ApiResult<(StatusCode, Json<ml_client::RunStatus>)> {
    let patch: Value = if body.iter().all(|b| b.is_ascii_whitespace()) {
        Value::Object(Default::default())
    } else {
        serde_json::from_slice(&body).map_err(|e| ApiError::bad_request(format!("invalid JSON body: {e}")))?
    };
    if !patch.is_object() {
        return Err(ApiError::bad_request("body must be a JSON object (EvolutionConfig)"));
    }
    let defaults = app.ml.default_evolution_config().await?;
    let mut merged = serde_json::to_value(&defaults)?;
    merge_json(&mut merged, patch);
    let config: ml_client::EvolutionConfig = serde_json::from_value(merged)
        .map_err(|e| ApiError::bad_request(format!("invalid EvolutionConfig: {e}")))?;
    Ok((StatusCode::CREATED, Json(app.ml.start_evolution(config).await?)))
}

pub async fn run_detail(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<ml_client::RunDetail>> {
    Ok(Json(app.ml.run_detail(&id).await?))
}

pub async fn pause_run(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<ml_client::RunStatus>> {
    Ok(Json(app.ml.pause_run(&id).await?))
}

pub async fn resume_run(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<ml_client::RunStatus>> {
    Ok(Json(app.ml.resume_run(&id).await?))
}

pub async fn stop_run(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<ml_client::RunStatus>> {
    Ok(Json(app.ml.stop_run(&id).await?))
}

pub async fn save_run(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<ml_client::RunStatus>> {
    Ok(Json(app.ml.save_run(&id).await?))
}

pub async fn hardware(State(app): State<AppState>) -> ApiResult<Json<ml_client::HardwareStats>> {
    Ok(Json(app.ml.hardware_stats().await?))
}

pub async fn start_human_job(
    State(app): State<AppState>,
    ApiJson(body): ApiJson<ml_client::HumanTrainingConfig>,
) -> ApiResult<(StatusCode, Json<ml_client::JobStatus>)> {
    Ok((StatusCode::CREATED, Json(app.ml.start_human_training(body).await?)))
}

pub async fn list_jobs(State(app): State<AppState>) -> ApiResult<Json<ml_client::ListJobsResponse>> {
    Ok(Json(app.ml.list_jobs().await?))
}

pub async fn get_job(State(app): State<AppState>, Path(id): Path<String>) -> ApiResult<Json<ml_client::JobStatus>> {
    Ok(Json(app.ml.get_job(&id).await?))
}

#[cfg(test)]
mod tests {
    use super::merge_json;
    use serde_json::json;

    #[test]
    fn merges_nested() {
        let mut base = json!({"a": 1, "w": {"x": 1.0, "y": 2.0}, "s": "d"});
        merge_json(&mut base, json!({"a": 5, "w": {"y": 3.0}}));
        assert_eq!(base, json!({"a": 5, "w": {"x": 1.0, "y": 3.0}, "s": "d"}));
    }
}
