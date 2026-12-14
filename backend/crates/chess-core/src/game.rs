//! A chess game with history, repetition tracking and automatic termination.

use std::str::FromStr;

use serde::{Deserialize, Serialize};
use shakmaty::fen::Fen;
use shakmaty::san::{San, SanPlus};
use shakmaty::uci::UciMove;
use shakmaty::zobrist::Zobrist64;
use shakmaty::{CastlingMode, Chess, Color, EnPassantMode, Move, Position};

use crate::error::ChessError;

/// Final (or current) game result in PGN notation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GameResult {
    #[serde(rename = "1-0")]
    WhiteWins,
    #[serde(rename = "0-1")]
    BlackWins,
    #[serde(rename = "1/2-1/2")]
    Draw,
    #[serde(rename = "*")]
    Ongoing,
}

impl GameResult {
    pub fn as_str(self) -> &'static str {
        match self {
            GameResult::WhiteWins => "1-0",
            GameResult::BlackWins => "0-1",
            GameResult::Draw => "1/2-1/2",
            GameResult::Ongoing => "*",
        }
    }

    pub fn parse(s: &str) -> Option<GameResult> {
        match s.trim() {
            "1-0" => Some(GameResult::WhiteWins),
            "0-1" => Some(GameResult::BlackWins),
            "1/2-1/2" | "½-½" => Some(GameResult::Draw),
            "*" => Some(GameResult::Ongoing),
            _ => None,
        }
    }

    pub fn win_for(color: Color) -> GameResult {
        match color {
            Color::White => GameResult::WhiteWins,
            Color::Black => GameResult::BlackWins,
        }
    }

    /// Score (1 / 0.5 / 0) for `color`; `None` while ongoing.
    pub fn score_for(self, color: Color) -> Option<f64> {
        match (self, color) {
            (GameResult::Ongoing, _) => None,
            (GameResult::Draw, _) => Some(0.5),
            (GameResult::WhiteWins, Color::White) | (GameResult::BlackWins, Color::Black) => {
                Some(1.0)
            }
            _ => Some(0.0),
        }
    }
}

impl std::fmt::Display for GameResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Why a game ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Termination {
    Checkmate,
    Stalemate,
    Resignation,
    Timeout,
    ThreefoldRepetition,
    FiftyMoveRule,
    InsufficientMaterial,
    Agreement,
    Aborted,
    MaxPlies,
}

impl Termination {
    pub fn as_str(self) -> &'static str {
        match self {
            Termination::Checkmate => "checkmate",
            Termination::Stalemate => "stalemate",
            Termination::Resignation => "resignation",
            Termination::Timeout => "timeout",
            Termination::ThreefoldRepetition => "threefold_repetition",
            Termination::FiftyMoveRule => "fifty_move_rule",
            Termination::InsufficientMaterial => "insufficient_material",
            Termination::Agreement => "agreement",
            Termination::Aborted => "aborted",
            Termination::MaxPlies => "max_plies",
        }
    }

    pub fn parse(s: &str) -> Option<Termination> {
        Some(match s {
            "checkmate" => Termination::Checkmate,
            "stalemate" => Termination::Stalemate,
            "resignation" => Termination::Resignation,
            "timeout" => Termination::Timeout,
            "threefold_repetition" => Termination::ThreefoldRepetition,
            "fifty_move_rule" => Termination::FiftyMoveRule,
            "insufficient_material" => Termination::InsufficientMaterial,
            "agreement" => Termination::Agreement,
            "aborted" => Termination::Aborted,
            "max_plies" => Termination::MaxPlies,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameOutcome {
    pub result: GameResult,
    pub termination: Termination,
}

/// A move that has been applied to a [`Game`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlayedMove {
    pub ply: u32,
    pub uci: String,
    pub san: String,
    pub fen_after: String,
    #[serde(with = "crate::clock::color_serde")]
    pub color: Color,
}

pub(crate) fn parse_fen(fen: &str) -> Result<Chess, ChessError> {
    let parsed = Fen::from_str(fen.trim()).map_err(|e| ChessError::InvalidFen(e.to_string()))?;
    parsed
        .into_position::<Chess>(CastlingMode::Standard)
        .map_err(|e| ChessError::InvalidFen(e.to_string()))
}

pub(crate) fn fen_of(pos: &Chess) -> String {
    Fen::from_position(pos, EnPassantMode::Legal).to_string()
}

fn hash_of(pos: &Chess) -> Zobrist64 {
    pos.zobrist_hash(EnPassantMode::Legal)
}

/// UCI string of a move (standard castling notation, e.g. `e1g1`).
pub fn move_to_uci(m: Move) -> String {
    m.to_uci(CastlingMode::Standard).to_string()
}

/// Parses a UCI move and checks it is legal in `pos`.
pub fn parse_uci_move(pos: &Chess, uci: &str) -> Result<Move, ChessError> {
    let trimmed = uci.trim();
    let parsed = UciMove::from_str(trimmed)
        .map_err(|_| ChessError::InvalidMove(format!("'{trimmed}' is not a UCI move")))?;
    let m = parsed
        .to_move(pos)
        .map_err(|_| ChessError::IllegalMove(trimmed.to_string()))?;
    if !pos.is_legal(m) {
        return Err(ChessError::IllegalMove(trimmed.to_string()));
    }
    Ok(m)
}

/// Parses a SAN move (tolerates `0-0`, check/mate suffixes and annotation glyphs).
pub fn parse_san_move(pos: &Chess, san: &str) -> Result<Move, ChessError> {
    let cleaned: String = san
        .trim()
        .trim_end_matches(['!', '?', '+', '#'])
        .replace('0', "O")
        .replace("ep", "")
        .replace("e.p.", "");
    let cleaned = cleaned.trim();
    let parsed = San::from_str(cleaned)
        .map_err(|_| ChessError::InvalidMove(format!("'{san}' is not SAN")))?;
    parsed
        .to_move(pos)
        .map_err(|_| ChessError::IllegalMove(san.to_string()))
}

/// SAN (with check/mate suffix) of a legal move in `pos`.
pub fn san_of(pos: &Chess, m: Move) -> String {
    SanPlus::from_move(pos.clone(), m).to_string()
}

/// Converts a sequence of UCI moves from `fen` into SAN. Stops at the first illegal move.
pub fn uci_line_to_san(fen: &str, ucis: &[String]) -> Vec<String> {
    let Ok(mut pos) = parse_fen(fen) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(ucis.len());
    for u in ucis {
        let Ok(m) = parse_uci_move(&pos, u) else { break };
        out.push(san_of(&pos, m));
        pos.play_unchecked(m);
    }
    out
}

/// A game: start position, current position, move history and outcome.
#[derive(Debug, Clone)]
pub struct Game {
    start_fen: String,
    start_pos: Chess,
    pos: Chess,
    moves: Vec<PlayedMove>,
    hashes: Vec<Zobrist64>,
    max_plies: Option<u32>,
    outcome: Option<GameOutcome>,
}

impl Default for Game {
    fn default() -> Self {
        Game::new()
    }
}

impl Game {
    /// A game from the standard starting position.
    pub fn new() -> Game {
        let pos = Chess::default();
        Game {
            start_fen: fen_of(&pos),
            hashes: vec![hash_of(&pos)],
            start_pos: pos.clone(),
            pos,
            moves: Vec::new(),
            max_plies: None,
            outcome: None,
        }
    }

    /// A game from an arbitrary (validated) FEN.
    pub fn from_fen(fen: &str) -> Result<Game, ChessError> {
        let pos = parse_fen(fen)?;
        let mut g = Game {
            start_fen: fen_of(&pos),
            hashes: vec![hash_of(&pos)],
            start_pos: pos.clone(),
            pos,
            moves: Vec::new(),
            max_plies: None,
            outcome: None,
        };
        g.update_outcome();
        Ok(g)
    }

    /// Replays `ucis` from `start_fen`.
    pub fn from_uci_moves(start_fen: &str, ucis: &[String]) -> Result<Game, ChessError> {
        let mut g = Game::from_fen(start_fen)?;
        for u in ucis {
            g.play_uci(u)?;
        }
        Ok(g)
    }

    /// Adjudicate a draw once `ply >= max_plies`.
    pub fn with_max_plies(mut self, max_plies: Option<u32>) -> Game {
        self.max_plies = max_plies.filter(|m| *m > 0);
        self.update_outcome();
        self
    }

    pub fn set_max_plies(&mut self, max_plies: Option<u32>) {
        self.max_plies = max_plies.filter(|m| *m > 0);
        if self.outcome.is_none() {
            self.update_outcome();
        }
    }

    pub fn start_fen(&self) -> &str {
        &self.start_fen
    }

    pub fn start_position(&self) -> &Chess {
        &self.start_pos
    }

    pub fn position(&self) -> &Chess {
        &self.pos
    }

    pub fn fen(&self) -> String {
        fen_of(&self.pos)
    }

    pub fn turn(&self) -> Color {
        self.pos.turn()
    }

    pub fn in_check(&self) -> bool {
        self.pos.is_check()
    }

    /// Number of half-moves played.
    pub fn ply(&self) -> u32 {
        self.moves.len() as u32
    }

    pub fn moves(&self) -> &[PlayedMove] {
        &self.moves
    }

    pub fn uci_history(&self) -> Vec<String> {
        self.moves.iter().map(|m| m.uci.clone()).collect()
    }

    pub fn outcome(&self) -> Option<GameOutcome> {
        self.outcome
    }

    pub fn is_over(&self) -> bool {
        self.outcome.is_some()
    }

    pub fn result(&self) -> GameResult {
        self.outcome.map_or(GameResult::Ongoing, |o| o.result)
    }

    /// Legal moves in UCI notation (empty once the game is over).
    pub fn legal_moves_uci(&self) -> Vec<String> {
        if self.outcome.is_some() {
            return Vec::new();
        }
        self.pos.legal_moves().into_iter().map(move_to_uci).collect()
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        if self.outcome.is_some() {
            return Vec::new();
        }
        self.pos.legal_moves().into_iter().collect()
    }

    /// How many times the current position has occurred (including now).
    pub fn repetition_count(&self) -> usize {
        let current = *self.hashes.last().expect("hash history is never empty");
        self.hashes.iter().filter(|h| **h == current).count()
    }

    /// Validates and plays a UCI move.
    pub fn play_uci(&mut self, uci: &str) -> Result<PlayedMove, ChessError> {
        if self.outcome.is_some() {
            return Err(ChessError::GameOver);
        }
        let m = parse_uci_move(&self.pos, uci)?;
        Ok(self.apply(m))
    }

    /// Validates and plays a SAN move.
    pub fn play_san(&mut self, san: &str) -> Result<PlayedMove, ChessError> {
        if self.outcome.is_some() {
            return Err(ChessError::GameOver);
        }
        let m = parse_san_move(&self.pos, san)?;
        Ok(self.apply(m))
    }

    /// Plays an already-legal [`Move`] (must come from `legal_moves`).
    pub fn play_move(&mut self, m: Move) -> Result<PlayedMove, ChessError> {
        if self.outcome.is_some() {
            return Err(ChessError::GameOver);
        }
        if !self.pos.is_legal(m) {
            return Err(ChessError::IllegalMove(move_to_uci(m)));
        }
        Ok(self.apply(m))
    }

    fn apply(&mut self, m: Move) -> PlayedMove {
        let color = self.pos.turn();
        let san = san_of(&self.pos, m);
        let uci = move_to_uci(m);
        self.pos.play_unchecked(m);
        self.hashes.push(hash_of(&self.pos));
        let played = PlayedMove {
            ply: self.moves.len() as u32 + 1,
            uci,
            san,
            fen_after: fen_of(&self.pos),
            color,
        };
        self.moves.push(played.clone());
        self.update_outcome();
        played
    }

    /// Ends the game with an externally decided outcome (resignation, timeout, agreement, abort).
    pub fn set_outcome(&mut self, result: GameResult, termination: Termination) {
        self.outcome = Some(GameOutcome {
            result,
            termination,
        });
    }

    /// Termination that the rules impose on the current position, if any.
    pub fn rules_outcome(&self) -> Option<GameOutcome> {
        let pos = &self.pos;
        let draw = |termination| {
            Some(GameOutcome {
                result: GameResult::Draw,
                termination,
            })
        };
        if pos.is_checkmate() {
            return Some(GameOutcome {
                result: GameResult::win_for(!pos.turn()),
                termination: Termination::Checkmate,
            });
        }
        if pos.is_stalemate() {
            return draw(Termination::Stalemate);
        }
        if pos.is_insufficient_material() {
            return draw(Termination::InsufficientMaterial);
        }
        if self.repetition_count() >= 3 {
            return draw(Termination::ThreefoldRepetition);
        }
        if pos.halfmoves() >= 100 {
            return draw(Termination::FiftyMoveRule);
        }
        if let Some(max) = self.max_plies
            && self.ply() >= max
        {
            return draw(Termination::MaxPlies);
        }
        None
    }

    fn update_outcome(&mut self) {
        if self.outcome.is_none() {
            self.outcome = self.rules_outcome();
        }
    }

    /// True if `color` cannot possibly deliver mate (used for timeout adjudication).
    pub fn has_insufficient_material(&self, color: Color) -> bool {
        self.pos.has_insufficient_material(color)
    }

    /// Result when `flagged` runs out of time: a draw if the opponent cannot mate.
    pub fn timeout_result(&self, flagged: Color) -> GameResult {
        if self.pos.has_insufficient_material(!flagged) {
            GameResult::Draw
        } else {
            GameResult::win_for(!flagged)
        }
    }
}
