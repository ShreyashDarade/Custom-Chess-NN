//! Chess rules, clocks, FEN/PGN/SAN handling and opening data for the chess platform.
//!
//! Move generation and legality come from [`shakmaty`]; this crate adds game-level
//! bookkeeping on top of it: move history, repetition tracking (Zobrist hashes),
//! fifty-move / max-plies adjudication, server-authoritative clocks, PGN import/export,
//! the arena opening suite and ECO lookup through the human opening tree.

pub mod clock;
pub mod eco;
pub mod error;
pub mod game;
pub mod openings;
pub mod pgn;

pub use clock::{Clock, ClockSnapshot};
pub use eco::{OpeningInfo, OpeningTree, TreeMove, TreeNode};
pub use error::ChessError;
pub use game::{Game, GameOutcome, GameResult, PlayedMove, Termination};
pub use openings::{OPENING_SUITE, OpeningLine};
pub use shakmaty;
pub use shakmaty::Color;

/// FEN of the standard starting position.
pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// `"white"` / `"black"` as used by the HTTP API.
pub fn color_name(color: Color) -> &'static str {
    match color {
        Color::White => "white",
        Color::Black => "black",
    }
}

/// Parses `"white"` / `"black"` (case-insensitive, also `w` / `b`).
pub fn parse_color(s: &str) -> Option<Color> {
    match s.trim().to_ascii_lowercase().as_str() {
        "white" | "w" => Some(Color::White),
        "black" | "b" => Some(Color::Black),
        _ => None,
    }
}

/// Validates a FEN and returns it normalised (legal en-passant square only).
pub fn normalize_fen(fen: &str) -> Result<String, ChessError> {
    let pos = game::parse_fen(fen)?;
    Ok(game::fen_of(&pos))
}

/// Key used by the opening tree: the first four FEN fields (board, turn, castling, ep).
pub fn position_key(fen: &str) -> String {
    fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ")
}
