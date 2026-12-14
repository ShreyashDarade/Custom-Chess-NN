//! Move choice abstraction: a random legal mover (tests) and the gRPC-backed neural picker.

use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use chess_core::{Color, Game};
use ml_client::{MlClient, PlayerConditioning, SelectMoveRequest};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use thiserror::Error;

/// Everything a picker needs to choose a move.
#[derive(Debug, Clone)]
pub struct MoveRequest {
    pub game_id: String,
    pub start_fen: String,
    pub fen: String,
    pub uci_history: Vec<String>,
    pub ply: u32,
    pub color: Color,
    /// Index of the participant to move.
    pub participant: usize,
    /// Index of the opponent.
    pub opponent: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PickedMove {
    pub uci: String,
    pub think_time_ms: i32,
}

#[derive(Debug, Clone, Error)]
pub enum PickError {
    /// The backing service is unreachable (retried, then the tournament fails).
    #[error("move picker unavailable: {0}")]
    Unavailable(String),
    /// The picker failed for this position (the game is forfeited).
    #[error("move picker failed: {0}")]
    Failed(String),
}

#[async_trait]
pub trait MovePicker: Send + Sync {
    async fn pick(&self, req: &MoveRequest) -> Result<PickedMove, PickError>;
}

/// Plays a uniformly random legal move. Deterministic for a given seed and request.
#[derive(Debug)]
pub struct RandomMover {
    counter: AtomicU64,
    seed: u64,
}

impl RandomMover {
    pub fn new(seed: u64) -> RandomMover {
        RandomMover {
            counter: AtomicU64::new(0),
            seed,
        }
    }
}

#[async_trait]
impl MovePicker for RandomMover {
    async fn pick(&self, req: &MoveRequest) -> Result<PickedMove, PickError> {
        // yield so that hundreds of concurrent games interleave on the runtime
        tokio::task::yield_now().await;
        let game = Game::from_fen(&req.fen).map_err(|e| PickError::Failed(e.to_string()))?;
        let moves = game.legal_moves_uci();
        if moves.is_empty() {
            return Err(PickError::Failed("no legal moves".into()));
        }
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        let mut rng = StdRng::seed_from_u64(self.seed ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let idx = rng.random_range(0..moves.len());
        Ok(PickedMove {
            uci: moves[idx].clone(),
            think_time_ms: 0,
        })
    }
}

/// Neural move choice through the ML service's `SelectMove`.
#[derive(Debug, Clone)]
pub struct GrpcMovePicker {
    pub client: MlClient,
    pub profile_id: String,
    pub personality: String,
    pub model_id: String,
    /// Conditioning Elo (0 = profile default).
    pub elo: i32,
    /// Opponent rating estimate (0 = same as `elo`).
    pub opponent_elo: i32,
}

#[async_trait]
impl MovePicker for GrpcMovePicker {
    async fn pick(&self, req: &MoveRequest) -> Result<PickedMove, PickError> {
        let request = SelectMoveRequest {
            fen: req.fen.clone(),
            start_fen: req.start_fen.clone(),
            uci_history: req.uci_history.clone(),
            model_id: self.model_id.clone(),
            profile_id: self.profile_id.clone(),
            conditioning: Some(PlayerConditioning {
                target_elo: self.elo,
                personality: self.personality.clone(),
                opponent_elo: self.opponent_elo,
                clock_base_ms: 0,
                clock_increment_ms: 0,
                remaining_ms: 0,
            }),
            seed: 0,
            coach: false,
        };
        match self.client.select_move(request).await {
            Ok(resp) => Ok(PickedMove {
                uci: resp.uci,
                think_time_ms: resp.think_time_ms,
            }),
            Err(e) if e.is_unavailable() => Err(PickError::Unavailable(e.to_string())),
            Err(e) => Err(PickError::Failed(e.to_string())),
        }
    }
}
