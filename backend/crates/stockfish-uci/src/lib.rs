//! Async UCI driver for Stockfish: a pool of engine processes with deadlines and automatic
//! restart on crash. Scores are reported from White's point of view; PVs in UCI and SAN.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use shakmaty::fen::Fen;
use shakmaty::san::SanPlus;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Color, EnPassantMode, Position};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Semaphore;
use tokio::time::Instant;

#[derive(Debug, Error, Clone)]
pub enum UciError {
    #[error("stockfish is not available")]
    Unavailable,
    #[error("invalid FEN: {0}")]
    InvalidFen(String),
    #[error("failed to start engine: {0}")]
    Spawn(String),
    #[error("engine I/O error: {0}")]
    Io(String),
    #[error("engine exited unexpectedly")]
    Crashed,
    #[error("engine did not answer before the deadline")]
    Timeout,
    #[error("engine protocol error: {0}")]
    Protocol(String),
}

/// One principal variation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PvLine {
    pub multipv: u32,
    /// Centipawns from White's point of view (None when a mate score is reported).
    pub cp: Option<i32>,
    /// Mate in N from White's point of view (positive = White mates).
    pub mate: Option<i32>,
    pub pv_uci: Vec<String>,
    pub pv_san: Vec<String>,
    pub depth: u32,
}

/// Terminal state of the analysed position (no engine call needed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Terminal {
    /// The side to move is checkmated.
    Checkmate,
    /// Stalemate or insufficient material.
    Draw,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Analysis {
    pub fen: String,
    pub depth: u32,
    pub best_move: Option<String>,
    pub best_move_san: Option<String>,
    pub lines: Vec<PvLine>,
    pub terminal: Option<Terminal>,
    /// Side to move in `fen`.
    pub white_to_move: bool,
}

/// Centipawn value used for mate scores.
pub const MATE_CP: i32 = 10_000;

impl Analysis {
    /// Evaluation of the best line from White's point of view, mate mapped to ±10000.
    pub fn white_cp(&self) -> Option<i32> {
        match self.terminal {
            Some(Terminal::Checkmate) => Some(if self.white_to_move { -MATE_CP } else { MATE_CP }),
            Some(Terminal::Draw) => Some(0),
            None => {
                let l = self.lines.first()?;
                match (l.cp, l.mate) {
                    (_, Some(m)) if m > 0 => Some(MATE_CP),
                    (_, Some(m)) if m < 0 => Some(-MATE_CP),
                    (_, Some(_)) => Some(if self.white_to_move { -MATE_CP } else { MATE_CP }),
                    (Some(cp), None) => Some(cp),
                    (None, None) => None,
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AnalyseOptions {
    pub depth: u32,
    pub multipv: u32,
    pub timeout: Duration,
}

impl Default for AnalyseOptions {
    fn default() -> Self {
        AnalyseOptions {
            depth: 14,
            multipv: 1,
            timeout: Duration::from_secs(30),
        }
    }
}

/// `STOCKFISH_PATH` if set (and existing), else `<repo>/bin/stockfish/stockfish(.exe)`.
pub fn detect_path(repo_root: Option<&Path>) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("STOCKFISH_PATH") {
        let p = p.trim();
        if !p.is_empty() {
            let path = PathBuf::from(p);
            if path.is_file() {
                return Some(path);
            }
            tracing::warn!(path = %p, "STOCKFISH_PATH does not point to a file");
        }
    }
    let root = repo_root?;
    let dir = root.join("bin").join("stockfish");
    ["stockfish.exe", "stockfish"]
        .iter()
        .map(|n| dir.join(n))
        .find(|p| p.is_file())
}

fn parse_position(fen: &str) -> Result<Chess, UciError> {
    let f = Fen::from_str(fen.trim()).map_err(|e| UciError::InvalidFen(e.to_string()))?;
    f.into_position::<Chess>(CastlingMode::Standard)
        .map_err(|e| UciError::InvalidFen(e.to_string()))
}

fn pv_to_san(pos: &Chess, pv: &[String]) -> (Vec<String>, Vec<String>) {
    let mut p = pos.clone();
    let mut ucis = Vec::new();
    let mut sans = Vec::new();
    for u in pv {
        let Ok(um) = UciMove::from_str(u) else { break };
        let Ok(m) = um.to_move(&p) else { break };
        if !p.is_legal(m) {
            break;
        }
        sans.push(SanPlus::from_move(p.clone(), m).to_string());
        ucis.push(m.to_uci(CastlingMode::Standard).to_string());
        p.play_unchecked(m);
    }
    (ucis, sans)
}

/// A single Stockfish process.
pub struct Engine {
    child: Child,
    stdin: ChildStdin,
    lines: Lines<BufReader<ChildStdout>>,
    name: String,
    multipv: u32,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine").field("name", &self.name).finish()
    }
}

#[derive(Default)]
struct RawInfo {
    depth: u32,
    multipv: u32,
    cp: Option<i32>,
    mate: Option<i32>,
    bound: bool,
    pv: Vec<String>,
}

fn parse_info(line: &str) -> Option<RawInfo> {
    let mut it = line.split_whitespace();
    if it.next()? != "info" {
        return None;
    }
    let mut info = RawInfo {
        multipv: 1,
        ..Default::default()
    };
    let mut has_score = false;
    while let Some(tok) = it.next() {
        match tok {
            "depth" => info.depth = it.next()?.parse().ok()?,
            "multipv" => info.multipv = it.next()?.parse().ok()?,
            "score" => {
                has_score = true;
                match it.next()? {
                    "cp" => info.cp = Some(it.next()?.parse().ok()?),
                    "mate" => info.mate = Some(it.next()?.parse().ok()?),
                    _ => return None,
                }
            }
            "lowerbound" | "upperbound" => info.bound = true,
            "pv" => {
                info.pv = it.by_ref().map(str::to_string).collect();
                break;
            }
            "string" => return None,
            _ => {}
        }
    }
    (has_score && !info.pv.is_empty()).then_some(info)
}

impl Engine {
    /// Starts an engine process and completes the UCI handshake.
    pub async fn spawn(path: &Path, threads: u32, hash_mb: u32) -> Result<Engine, UciError> {
        let mut cmd = Command::new(path);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| UciError::Spawn(format!("{}: {e}", path.display())))?;
        let stdin = child.stdin.take().ok_or(UciError::Spawn("no stdin".into()))?;
        let stdout = child.stdout.take().ok_or(UciError::Spawn("no stdout".into()))?;
        let mut engine = Engine {
            child,
            stdin,
            lines: BufReader::new(stdout).lines(),
            name: String::from("Stockfish"),
            multipv: 1,
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        engine.send("uci").await?;
        loop {
            let line = engine.read_line(deadline).await?;
            if let Some(name) = line.strip_prefix("id name ") {
                engine.name = name.trim().to_string();
            }
            if line.trim() == "uciok" {
                break;
            }
        }
        engine
            .send(&format!("setoption name Threads value {}", threads.max(1)))
            .await?;
        engine
            .send(&format!("setoption name Hash value {}", hash_mb.max(1)))
            .await?;
        engine.sync(deadline).await?;
        Ok(engine)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    async fn send(&mut self, cmd: &str) -> Result<(), UciError> {
        self.stdin
            .write_all(format!("{cmd}\n").as_bytes())
            .await
            .map_err(|e| UciError::Io(e.to_string()))?;
        self.stdin
            .flush()
            .await
            .map_err(|e| UciError::Io(e.to_string()))
    }

    async fn read_line(&mut self, deadline: Instant) -> Result<String, UciError> {
        match tokio::time::timeout_at(deadline, self.lines.next_line()).await {
            Err(_) => Err(UciError::Timeout),
            Ok(Err(e)) => Err(UciError::Io(e.to_string())),
            Ok(Ok(None)) => Err(UciError::Crashed),
            Ok(Ok(Some(l))) => Ok(l),
        }
    }

    async fn sync(&mut self, deadline: Instant) -> Result<(), UciError> {
        self.send("isready").await?;
        loop {
            if self.read_line(deadline).await?.trim() == "readyok" {
                return Ok(());
            }
        }
    }

    /// Clears hash tables between unrelated games.
    pub async fn new_game(&mut self) -> Result<(), UciError> {
        self.send("ucinewgame").await?;
        self.sync(Instant::now() + Duration::from_secs(10)).await
    }

    /// Analyses `fen` to `opts.depth` with `opts.multipv` lines. When the deadline passes the
    /// search is stopped and the deepest completed information is returned.
    pub async fn analyse(&mut self, fen: &str, opts: AnalyseOptions) -> Result<Analysis, UciError> {
        let pos = parse_position(fen)?;
        let fen_norm = Fen::from_position(&pos, EnPassantMode::Legal).to_string();
        let white_to_move = pos.turn() == Color::White;
        if let Some(t) = terminal_of(&pos) {
            return Ok(Analysis {
                fen: fen_norm,
                depth: 0,
                best_move: None,
                best_move_san: None,
                lines: Vec::new(),
                terminal: Some(t),
                white_to_move,
            });
        }
        let legal_count = pos.legal_moves().len() as u32;
        let multipv = opts.multipv.clamp(1, legal_count.clamp(1, 500));
        let deadline = Instant::now() + opts.timeout;
        if multipv != self.multipv {
            self.send(&format!("setoption name MultiPV value {multipv}"))
                .await?;
            self.multipv = multipv;
        }
        self.send(&format!("position fen {fen_norm}")).await?;
        self.send(&format!("go depth {}", opts.depth.clamp(1, 60)))
            .await?;

        let mut latest: Vec<Option<RawInfo>> = (0..multipv).map(|_| None).collect();
        let mut stopped = false;
        let best = loop {
            let line = match self.read_line(deadline).await {
                Ok(l) => l,
                Err(UciError::Timeout) if !stopped => {
                    stopped = true;
                    self.send("stop").await?;
                    // give the engine a moment to report its best move
                    match self
                        .read_line(Instant::now() + Duration::from_secs(2))
                        .await
                    {
                        Ok(l) => l,
                        Err(e) => return Err(e),
                    }
                }
                Err(UciError::Timeout) => {
                    match self
                        .read_line(Instant::now() + Duration::from_secs(2))
                        .await
                    {
                        Ok(l) => l,
                        Err(_) => return Err(UciError::Timeout),
                    }
                }
                Err(e) => return Err(e),
            };
            if let Some(rest) = line.strip_prefix("bestmove") {
                break rest.split_whitespace().next().map(str::to_string);
            }
            if let Some(info) = parse_info(&line) {
                let idx = info.multipv.saturating_sub(1) as usize;
                if idx < latest.len() {
                    let replace = match &latest[idx] {
                        None => true,
                        Some(prev) => !info.bound || info.depth > prev.depth,
                    };
                    if replace {
                        latest[idx] = Some(info);
                    }
                }
            }
        };

        let flip = if white_to_move { 1 } else { -1 };
        let mut lines = Vec::new();
        for (i, info) in latest.into_iter().enumerate() {
            let Some(info) = info else { continue };
            let (pv_uci, pv_san) = pv_to_san(&pos, &info.pv);
            if pv_uci.is_empty() {
                continue;
            }
            lines.push(PvLine {
                multipv: i as u32 + 1,
                cp: if info.mate.is_some() {
                    None
                } else {
                    info.cp.map(|c| c * flip)
                },
                mate: info.mate.map(|m| m * flip),
                pv_uci,
                pv_san,
                depth: info.depth,
            });
        }
        let best = best.filter(|b| b != "(none)");
        let (best_move, best_move_san) = match best {
            Some(b) => {
                let (u, s) = pv_to_san(&pos, std::slice::from_ref(&b));
                (u.into_iter().next(), s.into_iter().next())
            }
            None => (None, None),
        };
        let (best_move, best_move_san) = match (best_move, lines.first()) {
            (Some(b), _) => (Some(b), best_move_san),
            (None, Some(l)) => (l.pv_uci.first().cloned(), l.pv_san.first().cloned()),
            (None, None) => (None, None),
        };
        let depth = lines.iter().map(|l| l.depth).max().unwrap_or(0);
        Ok(Analysis {
            fen: fen_norm,
            depth,
            best_move,
            best_move_san,
            lines,
            terminal: None,
            white_to_move,
        })
    }

    /// Asks the engine to quit and waits briefly for the process to exit.
    pub async fn quit(mut self) {
        let _ = self.send("quit").await;
        let _ = tokio::time::timeout(Duration::from_secs(1), self.child.wait()).await;
    }
}

fn terminal_of(pos: &Chess) -> Option<Terminal> {
    if pos.is_checkmate() {
        Some(Terminal::Checkmate)
    } else if pos.is_stalemate() || pos.is_insufficient_material() {
        Some(Terminal::Draw)
    } else {
        None
    }
}

struct PoolInner {
    path: PathBuf,
    idle: Mutex<Vec<Engine>>,
    permits: Semaphore,
    size: usize,
    threads: u32,
    hash_mb: u32,
    name: String,
}

/// A pool of engine processes. Cheap to clone. A pool created without a binary reports
/// [`UciError::Unavailable`] for every request (graceful degradation).
#[derive(Clone)]
pub struct StockfishPool {
    inner: Option<Arc<PoolInner>>,
}

impl std::fmt::Debug for StockfishPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StockfishPool")
            .field("available", &self.is_available())
            .field("name", &self.name())
            .finish()
    }
}

impl StockfishPool {
    /// A pool that is permanently unavailable.
    pub fn unavailable() -> StockfishPool {
        StockfishPool { inner: None }
    }

    /// Starts a pool of `size` engines (one is spawned eagerly to validate the binary; the
    /// others start on demand). Returns an unavailable pool if the binary does not work.
    pub async fn start(path: Option<PathBuf>, size: usize) -> StockfishPool {
        let Some(path) = path else {
            tracing::warn!("stockfish binary not found; analysis is disabled");
            return StockfishPool::unavailable();
        };
        let size = size.max(1);
        match Engine::spawn(&path, 1, 64).await {
            Ok(engine) => {
                tracing::info!(path = %path.display(), name = engine.name(), size, "stockfish pool ready");
                let name = engine.name().to_string();
                StockfishPool {
                    inner: Some(Arc::new(PoolInner {
                        path,
                        idle: Mutex::new(vec![engine]),
                        permits: Semaphore::new(size),
                        size,
                        threads: 1,
                        hash_mb: 64,
                        name,
                    })),
                }
            }
            Err(e) => {
                tracing::warn!(path = %path.display(), error = %e, "stockfish failed to start; analysis is disabled");
                StockfishPool::unavailable()
            }
        }
    }

    pub fn is_available(&self) -> bool {
        self.inner.is_some()
    }

    pub fn name(&self) -> Option<String> {
        self.inner.as_ref().map(|i| i.name.clone())
    }

    pub fn size(&self) -> usize {
        self.inner.as_ref().map_or(0, |i| i.size)
    }

    /// Analyses a position on a pooled engine. A crashed or hung engine is discarded and the
    /// request retried once on a freshly spawned process.
    pub async fn analyse(&self, fen: &str, opts: AnalyseOptions) -> Result<Analysis, UciError> {
        let inner = self.inner.as_ref().ok_or(UciError::Unavailable)?;
        // validate before touching an engine: bad FENs can crash Stockfish
        parse_position(fen)?;
        let _permit = inner
            .permits
            .acquire()
            .await
            .map_err(|_| UciError::Unavailable)?;
        let mut attempts = 0;
        loop {
            attempts += 1;
            let pooled = inner.idle.lock().expect("pool lock").pop();
            let mut engine = match pooled {
                Some(e) => e,
                None => Engine::spawn(&inner.path, inner.threads, inner.hash_mb).await?,
            };
            match engine.analyse(fen, opts).await {
                Ok(a) => {
                    inner.idle.lock().expect("pool lock").push(engine);
                    return Ok(a);
                }
                Err(UciError::InvalidFen(e)) => {
                    inner.idle.lock().expect("pool lock").push(engine);
                    return Err(UciError::InvalidFen(e));
                }
                Err(e) => {
                    tracing::warn!(error = %e, attempt = attempts, "stockfish engine failed; restarting it");
                    drop(engine); // kill_on_drop terminates the process
                    if attempts >= 2 {
                        return Err(e);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_info_lines() {
        let i = parse_info("info depth 12 seldepth 18 multipv 2 score cp -35 nodes 1000 nps 1 pv e7e5 g1f3").unwrap();
        assert_eq!(i.depth, 12);
        assert_eq!(i.multipv, 2);
        assert_eq!(i.cp, Some(-35));
        assert_eq!(i.pv, vec!["e7e5", "g1f3"]);
        let m = parse_info("info depth 5 score mate -2 pv a1a2").unwrap();
        assert_eq!(m.mate, Some(-2));
        assert!(parse_info("info string NNUE evaluation").is_none());
        assert!(parse_info("info depth 3 currmove e2e4 currmovenumber 1").is_none());
    }

    #[test]
    fn white_cp_mapping() {
        let mut a = Analysis {
            fen: String::new(),
            depth: 1,
            best_move: None,
            best_move_san: None,
            lines: vec![PvLine {
                multipv: 1,
                cp: None,
                mate: Some(-3),
                pv_uci: vec![],
                pv_san: vec![],
                depth: 1,
            }],
            terminal: None,
            white_to_move: true,
        };
        assert_eq!(a.white_cp(), Some(-MATE_CP));
        a.terminal = Some(Terminal::Checkmate);
        a.white_to_move = false;
        assert_eq!(a.white_cp(), Some(MATE_CP));
    }

    #[tokio::test]
    async fn unavailable_pool_degrades() {
        let pool = StockfishPool::start(None, 2).await;
        assert!(!pool.is_available());
        let err = pool
            .analyse(shakmaty_start(), AnalyseOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(err, UciError::Unavailable));
    }

    fn shakmaty_start() -> &'static str {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    }
}
