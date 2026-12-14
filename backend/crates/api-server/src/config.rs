//! Configuration from environment variables with sane local defaults.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct Config {
    pub bind_addr: String,
    pub database_url: String,
    pub ml_grpc_url: String,
    pub stockfish_path: Option<PathBuf>,
    pub stockfish_pool_size: usize,
    pub web_dist_dir: PathBuf,
    pub data_dir: PathBuf,
    pub repo_root: Option<PathBuf>,
    pub json_logs: bool,
    /// Scale factor for the human-like AI reply delay (1.0 = as specified; tests may lower it).
    pub ai_delay_scale: f64,
    /// `PUBLIC_MODE=1`: a read-and-play deployment. Endpoints that start training, tournaments or
    /// change the default model are refused unless the request carries `ADMIN_TOKEN`.
    pub public_mode: bool,
    /// `ADMIN_TOKEN`: lets the owner use admin endpoints in public mode (header `x-admin-token`).
    pub admin_token: Option<String>,
}

/// `CHESS_REPO_ROOT`, else the first ancestor of the executable or the working directory
/// that contains a `proto/` directory.
pub fn find_repo_root() -> Option<PathBuf> {
    if let Ok(r) = std::env::var("CHESS_REPO_ROOT") {
        let p = PathBuf::from(r.trim());
        if p.is_dir() {
            return Some(p);
        }
    }
    let mut starts = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        starts.push(exe);
    }
    if let Ok(cwd) = std::env::current_dir() {
        starts.push(cwd);
    }
    for start in starts {
        let mut cur: Option<&Path> = Some(start.as_path());
        while let Some(dir) = cur {
            if dir.join("proto").is_dir() {
                return Some(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }
    None
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// `sqlite:<path>?mode=rwc` with forward slashes (works on Windows drive paths too).
pub fn sqlite_url(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    format!("sqlite:{s}?mode=rwc")
}

impl Config {
    pub fn from_env() -> Config {
        let repo_root = find_repo_root();
        let base = repo_root.clone().unwrap_or_else(|| PathBuf::from("."));
        let data_dir = env_nonempty("DATA_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| base.join("data"));
        let database_url = env_nonempty("DATABASE_URL")
            .unwrap_or_else(|| sqlite_url(&base.join("data").join("app").join("chess.db")));
        let stockfish_path = stockfish_uci::detect_path(repo_root.as_deref());
        Config {
            bind_addr: env_nonempty("BIND_ADDR").unwrap_or_else(|| "127.0.0.1:8080".into()),
            database_url,
            ml_grpc_url: env_nonempty("ML_GRPC_URL")
                .unwrap_or_else(|| "http://127.0.0.1:50051".into()),
            stockfish_path,
            stockfish_pool_size: env_nonempty("STOCKFISH_POOL_SIZE")
                .and_then(|v| v.parse().ok())
                .unwrap_or(2)
                .max(1),
            web_dist_dir: env_nonempty("WEB_DIST_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| base.join("frontend").join("dist")),
            data_dir,
            repo_root,
            json_logs: env_nonempty("LOG_FORMAT").is_some_and(|v| v.eq_ignore_ascii_case("json")),
            ai_delay_scale: 1.0,
            public_mode: env_nonempty("PUBLIC_MODE")
                .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")),
            admin_token: env_nonempty("ADMIN_TOKEN"),
        }
    }

    /// `OPENING_TREE` if set, else the largest built tree: v3 (407k Lichess games), then v2
    /// (12k games), then the original file. Bigger trees keep the explorer "in book" for longer.
    pub fn opening_tree_path(&self) -> PathBuf {
        if let Some(p) = env_nonempty("OPENING_TREE") {
            return PathBuf::from(p);
        }
        let processed = self.data_dir.join("processed");
        ["v3", "v2"]
            .iter()
            .map(|v| processed.join(v).join("opening_tree.json"))
            .find(|p| p.is_file())
            .unwrap_or_else(|| processed.join("opening_tree.json"))
    }

    pub fn puzzles_path(&self) -> PathBuf {
        self.data_dir.join("raw").join("lichess_cc0_puzzles.json")
    }

    pub fn is_sqlite(&self) -> bool {
        self.database_url.starts_with("sqlite:")
    }
}
