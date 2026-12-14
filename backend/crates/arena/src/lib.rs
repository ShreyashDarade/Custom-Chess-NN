//! AI-vs-AI match runner and round-robin tournaments.
//!
//! * Concurrency is bounded by a tokio [`Semaphore`](tokio::sync::Semaphore) (`max_concurrency`).
//! * Pairings are colour-balanced: every pair plays `games_per_pair` (even) games, half with each
//!   colour, and both games of a colour-reversed pair start from the same book opening.
//! * Every move returned by a [`MovePicker`] is legality-checked by `chess-core` before it is
//!   applied; an illegal move forfeits the game and is logged as an error.
//! * Ratings: see [`elo`] for the method (Bradley–Terry / logistic MLE with a 95% CI).

pub mod elo;
pub mod picker;
pub mod tournament;

pub use elo::{EloEstimate, estimate_elo};
pub use picker::{GrpcMovePicker, MovePicker, MoveRequest, PickError, PickedMove, RandomMover};
pub use tournament::{
    ArenaEvent, GameRecord, Participant, RunStatus, ScheduledGame, Standing, TournamentConfig,
    TournamentOutcome, TournamentRunner, compute_standings, schedule,
};
