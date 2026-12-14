//! Opening tree (built by the ML pipeline from human games) and ECO / name lookup.

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use shakmaty::Position;

use crate::game::{Game, fen_of, parse_fen, parse_uci_move};
use crate::position_key;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TreeMove {
    pub uci: String,
    #[serde(default)]
    pub san: String,
    #[serde(default)]
    pub games: u64,
    #[serde(default)]
    pub white_win_rate: f64,
    #[serde(default)]
    pub draw_rate: f64,
    #[serde(default)]
    pub black_win_rate: f64,
    #[serde(default)]
    pub avg_elo: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TreeNode {
    #[serde(default)]
    pub eco: String,
    #[serde(default)]
    pub opening: String,
    #[serde(default)]
    pub total_games: u64,
    #[serde(default)]
    pub moves: Vec<TreeMove>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpeningInfo {
    pub eco: String,
    pub name: String,
}

/// Positions keyed by the first four FEN fields.
#[derive(Debug, Clone, Default)]
pub struct OpeningTree {
    nodes: HashMap<String, TreeNode>,
}

impl OpeningTree {
    pub fn from_nodes(nodes: HashMap<String, TreeNode>) -> OpeningTree {
        // Normalise keys so that lookups with shakmaty-generated FENs always match.
        let nodes = nodes
            .into_iter()
            .map(|(k, v)| (position_key(&k), v))
            .collect();
        OpeningTree { nodes }
    }

    pub fn from_json(json: &str) -> Result<OpeningTree, serde_json::Error> {
        let nodes: HashMap<String, TreeNode> = serde_json::from_str(json)?;
        Ok(OpeningTree::from_nodes(nodes))
    }

    pub fn load(path: &Path) -> std::io::Result<OpeningTree> {
        let text = std::fs::read_to_string(path)?;
        OpeningTree::from_json(&text)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Node for a FEN (any number of fields). Retries without the en-passant square,
    /// since tree builders differ in how they print it.
    pub fn get(&self, fen: &str) -> Option<&TreeNode> {
        let key = position_key(fen);
        if let Some(n) = self.nodes.get(&key) {
            return Some(n);
        }
        let mut parts: Vec<&str> = key.split(' ').collect();
        if parts.len() == 4 && parts[3] != "-" {
            parts[3] = "-";
            return self.nodes.get(&parts.join(" "));
        }
        None
    }

    /// Lookup after normalising the FEN through shakmaty (validates it too).
    pub fn explore(&self, fen: &str) -> Result<(String, Option<&TreeNode>), crate::ChessError> {
        let pos = parse_fen(fen)?;
        let normalised = fen_of(&pos);
        let node = self.get(&normalised);
        Ok((normalised, node))
    }

    /// Opening of a game: the deepest position (after at least one move) found in the tree
    /// with a non-empty name.
    pub fn classify(&self, start_fen: &str, ucis: &[String]) -> Option<OpeningInfo> {
        let mut pos = parse_fen(start_fen).ok()?;
        let mut best = None;
        let mut misses = 0;
        for u in ucis {
            let m = parse_uci_move(&pos, u).ok()?;
            pos.play_unchecked(m);
            match self.get(&fen_of(&pos)) {
                Some(node) if !node.opening.is_empty() || !node.eco.is_empty() => {
                    best = Some(OpeningInfo {
                        eco: node.eco.clone(),
                        name: node.opening.clone(),
                    });
                    misses = 0;
                }
                _ => {
                    misses += 1;
                    if misses >= 4 {
                        break;
                    }
                }
            }
        }
        best
    }

    pub fn classify_game(&self, game: &Game) -> Option<OpeningInfo> {
        self.classify(game.start_fen(), &game.uci_history())
    }

    /// True if `uci` is a known book move from `fen` with at least `min_games` games.
    pub fn is_book_move(&self, fen: &str, uci: &str, min_games: u64) -> bool {
        self.get(fen)
            .is_some_and(|n| n.moves.iter().any(|m| m.uci == uci && m.games >= min_games))
    }
}
