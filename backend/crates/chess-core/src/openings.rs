//! Balanced opening suite used to give arena games variety.

use crate::START_FEN;
use crate::game::Game;

/// A named opening line in UCI notation, starting from the standard position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpeningLine {
    pub eco: &'static str,
    pub name: &'static str,
    pub uci: &'static str,
}

impl OpeningLine {
    pub fn moves(&self) -> Vec<String> {
        self.uci.split_whitespace().map(str::to_string).collect()
    }

    /// Plays the line from the start position.
    pub fn to_game(&self) -> Game {
        Game::from_uci_moves(START_FEN, &self.moves()).expect("opening suite lines are legal")
    }
}

macro_rules! line {
    ($eco:expr, $name:expr, $uci:expr) => {
        OpeningLine {
            eco: $eco,
            name: $name,
            uci: $uci,
        }
    };
}

/// ~40 roughly balanced, well-known opening lines (validated by tests).
pub const OPENING_SUITE: &[OpeningLine] = &[
    line!("C84", "Ruy Lopez: Closed", "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6"),
    line!("C67", "Ruy Lopez: Berlin Defense", "e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4"),
    line!("C54", "Italian Game: Giuoco Piano", "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6"),
    line!("C55", "Italian Game: Two Knights Defense", "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3"),
    line!("C45", "Scotch Game", "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4"),
    line!("C42", "Petrov's Defense", "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4"),
    line!("C47", "Four Knights Game", "e2e4 e7e5 g1f3 b8c6 b1c3 g8f6"),
    line!("C26", "Vienna Game", "e2e4 e7e5 b1c3 g8f6"),
    line!("C41", "Philidor Defense", "e2e4 e7e5 g1f3 d7d6 d2d4 g8f6 b1c3"),
    line!("B90", "Sicilian Defense: Najdorf Variation", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6"),
    line!("B70", "Sicilian Defense: Dragon Variation", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6"),
    line!("B46", "Sicilian Defense: Taimanov Variation", "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 b8c6"),
    line!("B33", "Sicilian Defense: Sveshnikov Variation", "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5"),
    line!("B22", "Sicilian Defense: Alapin Variation", "e2e4 c7c5 c2c3 g8f6 e4e5 f6d5"),
    line!("C15", "French Defense: Winawer Variation", "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4"),
    line!("C02", "French Defense: Advance Variation", "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5 c2c3"),
    line!("C07", "French Defense: Tarrasch Variation", "e2e4 e7e6 d2d4 d7d5 b1d2 g8f6"),
    line!("B18", "Caro-Kann Defense: Classical Variation", "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5"),
    line!("B12", "Caro-Kann Defense: Advance Variation", "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5"),
    line!("B07", "Pirc Defense", "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6"),
    line!("B01", "Scandinavian Defense", "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5"),
    line!("B04", "Alekhine Defense: Modern Variation", "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6"),
    line!("D53", "Queen's Gambit Declined", "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7"),
    line!("D27", "Queen's Gambit Accepted", "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3 e7e6"),
    line!("D15", "Slav Defense", "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4"),
    line!("D43", "Semi-Slav Defense", "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 e7e6"),
    line!("D32", "Tarrasch Defense", "d2d4 d7d5 c2c4 e7e6 b1c3 c7c5"),
    line!("E20", "Nimzo-Indian Defense", "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4"),
    line!("E12", "Queen's Indian Defense", "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6"),
    line!("E11", "Bogo-Indian Defense", "d2d4 g8f6 c2c4 e7e6 g1f3 f8b4 c1d2"),
    line!("E90", "King's Indian Defense", "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6"),
    line!("D80", "Grunfeld Defense", "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5"),
    line!("E01", "Catalan Opening", "d2d4 g8f6 c2c4 e7e6 g2g3 d7d5 f1g2"),
    line!("A60", "Modern Benoni", "d2d4 g8f6 c2c4 c7c5 d4d5 e7e6 b1c3 e6d5 c4d5 d7d6"),
    line!("A81", "Dutch Defense", "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6"),
    line!("D02", "London System", "d2d4 d7d5 c1f4 g8f6 e2e3 e7e6 g1f3"),
    line!("A45", "Trompowsky Attack", "d2d4 g8f6 c1g5 e7e6 e2e4 h7h6"),
    line!("A36", "English Opening: Symmetrical Variation", "c2c4 c7c5 b1c3 b8c6 g2g3 g7g6"),
    line!("A29", "English Opening: Reversed Sicilian", "c2c4 e7e5 b1c3 g8f6 g2g3 d7d5"),
    line!("A13", "Reti Opening", "g1f3 d7d5 c2c4 e7e6 g2g3 g8f6"),
    line!("A07", "King's Indian Attack", "g1f3 d7d5 g2g3 g8f6 f1g2 c7c6 e1g1"),
    line!("A03", "Bird Opening", "f2f4 d7d5 g1f3 g8f6 e2e3 g7g6"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suite_is_legal_and_ongoing() {
        assert!(OPENING_SUITE.len() >= 40);
        for line in OPENING_SUITE {
            let g = Game::from_uci_moves(START_FEN, &line.moves())
                .unwrap_or_else(|e| panic!("{}: {e}", line.name));
            assert!(!g.is_over(), "{} ends the game", line.name);
        }
    }
}
