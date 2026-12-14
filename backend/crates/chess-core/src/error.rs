use thiserror::Error;

#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum ChessError {
    #[error("invalid FEN: {0}")]
    InvalidFen(String),
    #[error("invalid move syntax: {0}")]
    InvalidMove(String),
    #[error("{0} is not legal in this position")]
    IllegalMove(String),
    #[error("the game is already over")]
    GameOver,
    #[error("PGN error: {0}")]
    Pgn(String),
}
