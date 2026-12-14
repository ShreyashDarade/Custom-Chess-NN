//! `chess-server`: axum REST + WebSocket API for the chess training platform.

pub mod access;
pub mod app;
pub mod config;
pub mod db;
pub mod error;
pub mod glicko;
pub mod hub;
pub mod models;
pub mod routes;
pub mod services;
pub mod util;
pub mod ws;

use std::future::Future;

use axum::Router;
use axum::routing::{get, post};
use tower::ServiceBuilder;
use tower_http::compression::CompressionLayer;
use tower_http::cors::CorsLayer;
use tower_http::services::{ServeDir, ServeFile};
use tower_http::trace::TraceLayer;

pub use app::{App, AppState};
pub use config::Config;

/// Builds the HTTP router: `/api/*` REST, `/api/ws/*` WebSockets and the SPA from
/// `WEB_DIST_DIR` (with `index.html` fallback for client-side routes).
pub fn router(app: AppState) -> Router {
    use routes as r;
    let api = Router::new()
        .route("/health", get(r::health))
        .route("/opponents", get(r::opponents))
        .route("/models", get(r::list_models))
        .route("/models/default", post(r::set_default_model))
        .route("/players", post(r::create_player).get(r::list_players))
        .route("/players/{id}", get(r::get_player))
        .route("/players/{id}/stats", get(r::player_stats))
        .route("/players/{id}/rating-history", get(r::rating_history))
        .route("/games", post(r::create_game).get(r::list_games))
        .route("/games/import", post(r::import_pgn))
        .route("/games/{id}", get(r::get_game))
        .route("/games/{id}/moves", post(r::play_move))
        .route("/games/{id}/resign", post(r::resign))
        .route("/games/{id}/draw", post(r::offer_draw))
        .route("/games/{id}/abort", post(r::abort))
        .route("/games/{id}/pgn", get(r::export_pgn))
        .route("/games/{id}/analysis", post(r::analyse_game).get(r::get_analysis))
        .route("/analysis/position", post(r::analyse_position))
        .route("/analysis/suggest", post(r::suggest_move))
        .route("/openings/explore", get(r::explore_opening))
        .route("/puzzles/next", get(r::next_puzzle))
        .route("/puzzles/themes", get(r::puzzle_themes))
        .route("/puzzles/{id}/attempt", post(r::attempt_puzzle))
        .route("/arena/tournaments", post(r::create_tournament).get(r::list_tournaments))
        .route("/arena/tournaments/{id}", get(r::get_tournament))
        .route("/arena/tournaments/{id}/cancel", post(r::cancel_tournament))
        .route("/training/config/default", get(r::default_evolution_config))
        .route("/training/runs", get(r::list_runs).post(r::start_run))
        .route("/training/runs/{id}", get(r::run_detail))
        .route("/training/runs/{id}/pause", post(r::pause_run))
        .route("/training/runs/{id}/resume", post(r::resume_run))
        .route("/training/runs/{id}/stop", post(r::stop_run))
        .route("/training/runs/{id}/save", post(r::save_run))
        .route("/training/hardware", get(r::hardware))
        .route("/training/human-jobs", post(r::start_human_job))
        .route("/training/jobs", get(r::list_jobs))
        .route("/training/jobs/{id}", get(r::get_job))
        .fallback(r::api_not_found)
        .layer(axum::middleware::from_fn_with_state(app.clone(), access::public_mode_guard))
        .layer(CompressionLayer::new());
    // WebSockets are kept out of the compression layer.
    let sockets = Router::new()
        .route("/ws/games/{id}", get(ws::game_ws))
        .route("/ws/arena/{id}", get(ws::arena_ws))
        .route("/ws/training/{run_id}", get(ws::training_ws));

    let dist = app.config.web_dist_dir.clone();
    let spa = ServeDir::new(&dist)
        .append_index_html_on_directories(true)
        .fallback(ServeFile::new(dist.join("index.html")));

    Router::new()
        .nest("/api", sockets.merge(api))
        .fallback_service(ServiceBuilder::new().layer(CompressionLayer::new()).service(spa))
        .layer(TraceLayer::new_for_http())
        .layer(CorsLayer::very_permissive())
        .with_state(app)
}

/// Serves the app until `shutdown` resolves.
pub async fn serve(
    app: AppState,
    listener: tokio::net::TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    axum::serve(
        listener,
        router(app).into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown)
        .await
}

/// Initialises `tracing` (JSON when `json` is true). Safe to call more than once.
pub fn init_tracing(json: bool) {
    use tracing_subscriber::EnvFilter;
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,sqlx=warn,tower_http=info,h2=warn,tonic=warn,hyper=warn"));
    let builder = tracing_subscriber::fmt().with_env_filter(filter);
    let _ = if json {
        builder.json().flatten_event(true).with_current_span(true).try_init()
    } else {
        builder.try_init()
    };
}
