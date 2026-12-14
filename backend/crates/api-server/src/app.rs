//! Shared application state and startup.

use std::sync::{Arc, Mutex as StdMutex, RwLock};
use std::time::Instant;

use chess_core::OpeningTree;
use dashmap::DashMap;
use ml_client::{MlClient, OpponentCatalog};
use stockfish_uci::StockfishPool;
use tokio::sync::Mutex;

use crate::config::Config;
use crate::db::Db;
use crate::hub::Hub;
use crate::models::ThemeCount;
use crate::services::arena::TournamentHandle;
use crate::services::games::GameSession;

pub struct App {
    pub config: Config,
    pub db: Db,
    pub ml: MlClient,
    pub stockfish: StockfishPool,
    pub hub: Hub,
    pub openings: OpeningTree,
    /// Active games (write-through to the DB on every change).
    pub games: DashMap<String, Arc<Mutex<GameSession>>>,
    pub tournaments: DashMap<String, Arc<TournamentHandle>>,
    pub puzzle_themes: RwLock<Vec<ThemeCount>>,
    pub catalog_cache: StdMutex<Option<(Instant, OpponentCatalog)>>,
    pub started_at: Instant,
}

pub type AppState = Arc<App>;

impl App {
    /// Connects to every dependency, runs migrations, seeds data and recovers state.
    pub async fn build(config: Config) -> anyhow::Result<AppState> {
        let db = Db::connect(&config.database_url).await?;
        tracing::info!(database = db.kind.as_str(), "database ready");
        let ml = MlClient::new(&config.ml_grpc_url)?;
        let stockfish =
            StockfishPool::start(config.stockfish_path.clone(), config.stockfish_pool_size).await;
        let tree_path = config.opening_tree_path();
        let openings = match OpeningTree::load(&tree_path) {
            Ok(t) => {
                tracing::info!(positions = t.len(), path = %tree_path.display(), "opening tree loaded");
                t
            }
            Err(e) => {
                tracing::warn!(path = %tree_path.display(), error = %e, "opening tree not loaded; explorer will be empty");
                OpeningTree::default()
            }
        };
        let app = Arc::new(App {
            config,
            db,
            ml,
            stockfish,
            hub: Hub::default(),
            openings,
            games: DashMap::new(),
            tournaments: DashMap::new(),
            puzzle_themes: RwLock::new(Vec::new()),
            catalog_cache: StdMutex::new(None),
            started_at: Instant::now(),
        });
        app.seed_puzzles().await?;
        app.refresh_theme_counts().await?;
        app.recover_games().await?;
        app.recover_tournaments().await?;
        Ok(app)
    }
}
