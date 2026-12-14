//! Round-robin tournament runner.

use std::sync::Arc;
use std::time::{Duration, Instant};

use chess_core::{
    Color, Game, GameResult, OPENING_SUITE, OpeningLine, PlayedMove, START_FEN, Termination,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};
use tokio::sync::{Semaphore, mpsc};
use tokio_util::sync::CancellationToken;

use crate::elo::estimate_elo;
use crate::picker::{MovePicker, MoveRequest, PickError};

/// A tournament participant (an AI configuration).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Participant {
    pub label: String,
    pub profile_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub personality: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elo: Option<i32>,
}

fn default_games_per_pair() -> u32 {
    2
}
fn default_concurrency() -> u32 {
    8
}
fn default_true() -> bool {
    true
}
fn default_max_plies() -> u32 {
    300
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TournamentConfig {
    #[serde(default)]
    pub name: String,
    pub participants: Vec<Participant>,
    #[serde(default = "default_games_per_pair")]
    pub games_per_pair: u32,
    #[serde(default = "default_concurrency")]
    pub max_concurrency: u32,
    #[serde(default = "default_true")]
    pub opening_variety: bool,
    #[serde(default = "default_max_plies")]
    pub max_plies: u32,
}

impl TournamentConfig {
    /// Validates the configuration (2..16 participants, even `games_per_pair` ≥ 2, etc.).
    pub fn validate(&self) -> Result<(), String> {
        let n = self.participants.len();
        if !(2..=16).contains(&n) {
            return Err(format!("participants must have 2..16 entries (got {n})"));
        }
        if self.games_per_pair == 0 || !self.games_per_pair.is_multiple_of(2) {
            return Err("games_per_pair must be a positive even number".into());
        }
        if self.games_per_pair > 1000 {
            return Err("games_per_pair must be at most 1000".into());
        }
        if self.max_concurrency == 0 || self.max_concurrency > 1024 {
            return Err("max_concurrency must be in 1..=1024".into());
        }
        if self.max_plies < 10 || self.max_plies > 2000 {
            return Err("max_plies must be in 10..=2000".into());
        }
        for p in &self.participants {
            if p.profile_id.trim().is_empty() {
                return Err(format!("participant '{}' has an empty profile_id", p.label));
            }
        }
        Ok(())
    }

    pub fn total_games(&self) -> usize {
        let n = self.participants.len();
        n * n.saturating_sub(1) / 2 * self.games_per_pair as usize
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScheduledGame {
    pub index: usize,
    pub white: usize,
    pub black: usize,
    pub opening: Option<OpeningLine>,
}

/// Round-robin schedule. Each pair plays `games_per_pair` games, alternating colours; games
/// `2k` and `2k+1` of a pair share the same opening. Games are interleaved across pairs so
/// that partial results stay balanced.
pub fn schedule(config: &TournamentConfig, seed: u64) -> Vec<ScheduledGame> {
    let n = config.participants.len();
    let mut pairs = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            pairs.push((i, j));
        }
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..OPENING_SUITE.len()).collect();
    for k in (1..order.len()).rev() {
        let r = rng.random_range(0..=k);
        order.swap(k, r);
    }
    let mut games = Vec::new();
    for round in 0..config.games_per_pair as usize {
        for (p, &(i, j)) in pairs.iter().enumerate() {
            let (white, black) = if round % 2 == 0 { (i, j) } else { (j, i) };
            let opening = config.opening_variety.then(|| {
                let slot = (round / 2) * pairs.len() + p;
                OPENING_SUITE[order[slot % order.len()]]
            });
            games.push(ScheduledGame {
                index: games.len(),
                white,
                black,
                opening,
            });
        }
    }
    games
}

/// Result of one tournament game.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameRecord {
    pub index: usize,
    pub game_id: String,
    pub white: usize,
    pub black: usize,
    pub result: GameResult,
    pub termination: Termination,
    pub plies: u32,
    pub opening: Option<String>,
    pub opening_eco: Option<String>,
    pub start_fen: String,
    pub moves: Vec<PlayedMove>,
    pub started_at: i64,
    pub finished_at: i64,
    pub duration_ms: u64,
    /// Set when the game was forfeited because of an illegal move / picker failure.
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub enum ArenaEvent {
    GameStarted {
        index: usize,
        game_id: String,
        white: usize,
        black: usize,
    },
    Move {
        index: usize,
        game_id: String,
        ply: u32,
        uci: String,
        san: String,
        fen: String,
    },
    GameFinished(Box<GameRecord>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Finished,
    Cancelled,
    Failed(String),
}

#[derive(Debug, Clone)]
pub struct TournamentOutcome {
    pub status: RunStatus,
    pub records: Vec<GameRecord>,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Standing {
    pub participant: usize,
    pub label: String,
    pub played: u32,
    pub wins: u32,
    pub draws: u32,
    pub losses: u32,
    pub points: f64,
    pub score: f64,
    pub elo: f64,
    pub elo_ci: f64,
}

/// Standings sorted by points (then Elo). `score` = points / played.
pub fn compute_standings(labels: &[String], records: &[GameRecord]) -> Vec<Standing> {
    let n = labels.len();
    let mut games = vec![vec![0.0; n]; n];
    let mut points = vec![vec![0.0; n]; n];
    let mut st: Vec<Standing> = labels
        .iter()
        .enumerate()
        .map(|(i, l)| Standing {
            participant: i,
            label: l.clone(),
            played: 0,
            wins: 0,
            draws: 0,
            losses: 0,
            points: 0.0,
            score: 0.0,
            elo: 0.0,
            elo_ci: 0.0,
        })
        .collect();
    for r in records {
        if r.white >= n || r.black >= n {
            continue;
        }
        let Some(ws) = r.result.score_for(Color::White) else {
            continue;
        };
        let (w, b) = (r.white, r.black);
        games[w][b] += 1.0;
        games[b][w] += 1.0;
        points[w][b] += ws;
        points[b][w] += 1.0 - ws;
        for (idx, s) in [(w, ws), (b, 1.0 - ws)] {
            let e = &mut st[idx];
            e.played += 1;
            e.points += s;
            if s == 1.0 {
                e.wins += 1;
            } else if s == 0.0 {
                e.losses += 1;
            } else {
                e.draws += 1;
            }
        }
    }
    let elo = estimate_elo(&games, &points);
    for (e, est) in st.iter_mut().zip(elo) {
        e.score = if e.played > 0 {
            e.points / e.played as f64
        } else {
            0.0
        };
        e.elo = (est.elo * 10.0).round() / 10.0;
        e.elo_ci = (est.ci * 10.0).round() / 10.0;
    }
    st.sort_by(|a, b| {
        b.points
            .partial_cmp(&a.points)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(b.elo.partial_cmp(&a.elo).unwrap_or(std::cmp::Ordering::Equal))
            .then(a.participant.cmp(&b.participant))
    });
    st
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Runs a round-robin tournament.
pub struct TournamentRunner {
    pub config: TournamentConfig,
    pub pickers: Vec<Arc<dyn MovePicker>>,
    pub cancel: CancellationToken,
    pub events: Option<mpsc::UnboundedSender<ArenaEvent>>,
    pub seed: u64,
    /// Retries for an unavailable picker before the tournament fails.
    pub unavailable_retries: u32,
}

enum GameEnd {
    Done(Box<GameRecord>),
    Cancelled,
    Fatal(String),
}

impl TournamentRunner {
    pub fn new(config: TournamentConfig, pickers: Vec<Arc<dyn MovePicker>>) -> TournamentRunner {
        TournamentRunner {
            config,
            pickers,
            cancel: CancellationToken::new(),
            events: None,
            seed: 0x5EED,
            unavailable_retries: 3,
        }
    }

    pub fn with_events(mut self, tx: mpsc::UnboundedSender<ArenaEvent>) -> Self {
        self.events = Some(tx);
        self
    }

    pub fn with_cancel(mut self, cancel: CancellationToken) -> Self {
        self.cancel = cancel;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub async fn run(self) -> TournamentOutcome {
        let started = Instant::now();
        if let Err(e) = self.config.validate() {
            return TournamentOutcome {
                status: RunStatus::Failed(e),
                records: Vec::new(),
                elapsed_ms: 0,
            };
        }
        if self.pickers.len() != self.config.participants.len() {
            return TournamentOutcome {
                status: RunStatus::Failed("one move picker per participant is required".into()),
                records: Vec::new(),
                elapsed_ms: 0,
            };
        }
        let games = schedule(&self.config, self.seed);
        let semaphore = Arc::new(Semaphore::new(self.config.max_concurrency as usize));
        let shared = Arc::new(Shared {
            pickers: self.pickers,
            events: self.events,
            cancel: self.cancel.clone(),
            max_plies: self.config.max_plies,
            unavailable_retries: self.unavailable_retries,
        });
        let mut set = tokio::task::JoinSet::new();
        for g in games {
            let sem = semaphore.clone();
            let shared = shared.clone();
            set.spawn(async move {
                let _permit = tokio::select! {
                    p = sem.acquire_owned() => match p { Ok(p) => p, Err(_) => return GameEnd::Cancelled },
                    _ = shared.cancel.cancelled() => return GameEnd::Cancelled,
                };
                play_game(&shared, g).await
            });
        }
        let mut records = Vec::new();
        let mut failure: Option<String> = None;
        while let Some(res) = set.join_next().await {
            match res {
                Ok(GameEnd::Done(r)) => records.push(*r),
                Ok(GameEnd::Cancelled) => {}
                Ok(GameEnd::Fatal(e)) => {
                    if failure.is_none() {
                        tracing::error!(error = %e, "arena tournament failed");
                        failure = Some(e);
                        shared.cancel.cancel();
                    }
                }
                Err(e) => {
                    if failure.is_none() {
                        failure = Some(format!("game task panicked: {e}"));
                        shared.cancel.cancel();
                    }
                }
            }
        }
        records.sort_by_key(|r| r.index);
        let status = match failure {
            Some(e) => RunStatus::Failed(e),
            None if self.cancel.is_cancelled() => RunStatus::Cancelled,
            None => RunStatus::Finished,
        };
        TournamentOutcome {
            status,
            records,
            elapsed_ms: started.elapsed().as_millis() as u64,
        }
    }
}

struct Shared {
    pickers: Vec<Arc<dyn MovePicker>>,
    events: Option<mpsc::UnboundedSender<ArenaEvent>>,
    cancel: CancellationToken,
    max_plies: u32,
    unavailable_retries: u32,
}

impl Shared {
    fn emit(&self, ev: ArenaEvent) {
        if let Some(tx) = &self.events {
            let _ = tx.send(ev);
        }
    }
}

async fn play_game(shared: &Shared, g: ScheduledGame) -> GameEnd {
    let game_id = uuid::Uuid::now_v7().to_string();
    let started_at = now_ms();
    let clock = Instant::now();
    let mut game = match &g.opening {
        Some(line) => line.to_game(),
        None => Game::new(),
    }
    .with_max_plies(Some(shared.max_plies));
    shared.emit(ArenaEvent::GameStarted {
        index: g.index,
        game_id: game_id.clone(),
        white: g.white,
        black: g.black,
    });
    let mut error = None;
    while !game.is_over() {
        if shared.cancel.is_cancelled() {
            return GameEnd::Cancelled;
        }
        let color = game.turn();
        let (me, opp) = match color {
            Color::White => (g.white, g.black),
            Color::Black => (g.black, g.white),
        };
        let req = MoveRequest {
            game_id: game_id.clone(),
            start_fen: START_FEN.to_string(),
            fen: game.fen(),
            uci_history: game.uci_history(),
            ply: game.ply(),
            color,
            participant: me,
            opponent: opp,
        };
        let mut attempt = 0;
        let picked = loop {
            let res = tokio::select! {
                r = shared.pickers[me].pick(&req) => r,
                _ = shared.cancel.cancelled() => return GameEnd::Cancelled,
            };
            match res {
                Err(PickError::Unavailable(e)) => {
                    attempt += 1;
                    if attempt > shared.unavailable_retries {
                        return GameEnd::Fatal(e);
                    }
                    let wait = Duration::from_millis(250 * (1 << attempt.min(5)));
                    tokio::select! {
                        _ = tokio::time::sleep(wait) => {}
                        _ = shared.cancel.cancelled() => return GameEnd::Cancelled,
                    }
                }
                other => break other,
            }
        };
        let played = match picked {
            Ok(m) => game.play_uci(&m.uci).map_err(|e| {
                format!("participant {me} ({color:?}) played an illegal move '{}': {e}", m.uci)
            }),
            Err(e) => Err(format!("participant {me} ({color:?}) failed to move: {e}")),
        };
        match played {
            Ok(pm) => shared.emit(ArenaEvent::Move {
                index: g.index,
                game_id: game_id.clone(),
                ply: pm.ply,
                uci: pm.uci,
                san: pm.san,
                fen: pm.fen_after,
            }),
            Err(e) => {
                tracing::error!(game_id = %game_id, error = %e, "arena game forfeited");
                game.set_outcome(GameResult::win_for(!color), Termination::Resignation);
                error = Some(e);
            }
        }
    }
    let outcome = game.outcome().expect("loop ends only when the game is over");
    let opening = g.opening.map(|o| (o.name.to_string(), o.eco.to_string()));
    let record = GameRecord {
        index: g.index,
        game_id,
        white: g.white,
        black: g.black,
        result: outcome.result,
        termination: outcome.termination,
        plies: game.ply(),
        opening: opening.as_ref().map(|o| o.0.clone()),
        opening_eco: opening.map(|o| o.1),
        start_fen: game.start_fen().to_string(),
        moves: game.moves().to_vec(),
        started_at,
        finished_at: now_ms(),
        duration_ms: clock.elapsed().as_millis() as u64,
        error,
    };
    shared.emit(ArenaEvent::GameFinished(Box::new(record.clone())));
    GameEnd::Done(Box::new(record))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(n: usize, gpp: u32) -> TournamentConfig {
        TournamentConfig {
            name: "t".into(),
            participants: (0..n)
                .map(|i| Participant {
                    label: format!("p{i}"),
                    profile_id: "casual".into(),
                    personality: None,
                    model_id: None,
                    elo: None,
                })
                .collect(),
            games_per_pair: gpp,
            max_concurrency: 4,
            opening_variety: true,
            max_plies: 100,
        }
    }

    #[test]
    fn schedule_is_colour_balanced() {
        let c = cfg(4, 4);
        let s = schedule(&c, 1);
        assert_eq!(s.len(), c.total_games());
        let mut whites = [0; 4];
        for g in &s {
            whites[g.white] += 1;
            assert_ne!(g.white, g.black);
        }
        assert!(whites.iter().all(|w| *w == 6), "{whites:?}");
        // colour-reversed games share an opening
        let pairs = 6;
        for k in 0..pairs {
            assert_eq!(s[k].opening, s[k + pairs].opening);
            assert_eq!(s[k].white, s[k + pairs].black);
        }
    }

    #[test]
    fn validation() {
        assert!(cfg(1, 2).validate().is_err());
        assert!(cfg(2, 3).validate().is_err());
        assert!(cfg(17, 2).validate().is_err());
        assert!(cfg(2, 2).validate().is_ok());
        let json = r#"{"name":"x","participants":[{"label":"a","profile_id":"casual"},{"label":"b","profile_id":"master","elo":2000}]}"#;
        let c: TournamentConfig = serde_json::from_str(json).unwrap();
        assert_eq!(c.games_per_pair, 2);
        assert_eq!(c.max_concurrency, 8);
        assert_eq!(c.max_plies, 300);
        assert!(c.opening_variety);
    }
}
