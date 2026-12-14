//! PGN export and robust PGN import (multiple games, comments, NAGs and variations skipped).

use shakmaty::{Chess, Color, Position};

use crate::START_FEN;
use crate::error::ChessError;
use crate::game::{Game, GameResult, move_to_uci, parse_fen, parse_san_move, san_of};

/// One move for PGN export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PgnMove {
    pub san: String,
    /// Mover's remaining clock after the move, written as `{ [%clk h:mm:ss] }`.
    pub clock_ms: Option<i64>,
}

/// Formats milliseconds as `h:mm:ss` (tenths appended when not a whole second).
pub fn format_clock(ms: i64) -> String {
    let ms = ms.max(0);
    let total_s = ms / 1000;
    let tenths = (ms % 1000) / 100;
    let (h, m, s) = (total_s / 3600, (total_s / 60) % 60, total_s % 60);
    if tenths > 0 {
        format!("{h}:{m:02}:{s:02}.{tenths}")
    } else {
        format!("{h}:{m:02}:{s:02}")
    }
}

/// Parses `h:mm:ss(.f)` into milliseconds.
pub fn parse_clock(s: &str) -> Option<i64> {
    let parts: Vec<&str> = s.trim().split(':').collect();
    if parts.is_empty() || parts.len() > 3 {
        return None;
    }
    let mut total = 0.0f64;
    for p in &parts {
        let v: f64 = p.parse().ok()?;
        if v < 0.0 {
            return None;
        }
        total = total * 60.0 + v;
    }
    Some((total * 1000.0).round() as i64)
}

fn escape_tag(v: &str) -> String {
    v.replace('\\', "\\\\").replace('"', "\\\"")
}

const ROSTER: [&str; 7] = ["Event", "Site", "Date", "Round", "White", "Black", "Result"];

/// Writes a PGN game. `tags` may contain any tags; the seven-tag roster is emitted first
/// (with `?` defaults) and `Result` always matches `result`. `SetUp`/`FEN` are added for
/// non-standard start positions.
pub fn write_pgn(
    tags: &[(String, String)],
    start_fen: &str,
    moves: &[PgnMove],
    result: GameResult,
) -> String {
    let mut out = String::new();
    let get = |name: &str| {
        tags.iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.clone())
    };
    for name in ROSTER {
        let value = if name == "Result" {
            result.as_str().to_string()
        } else {
            get(name).unwrap_or_else(|| "?".into())
        };
        out.push_str(&format!("[{name} \"{}\"]\n", escape_tag(&value)));
    }
    let standard_start = crate::position_key(start_fen) == crate::position_key(START_FEN);
    for (k, v) in tags {
        if ROSTER.iter().any(|r| r.eq_ignore_ascii_case(k))
            || k.eq_ignore_ascii_case("FEN")
            || k.eq_ignore_ascii_case("SetUp")
        {
            continue;
        }
        out.push_str(&format!("[{k} \"{}\"]\n", escape_tag(v)));
    }
    if !standard_start {
        out.push_str("[SetUp \"1\"]\n");
        out.push_str(&format!("[FEN \"{}\"]\n", escape_tag(start_fen)));
    }
    out.push('\n');

    let (mut fullmove, mut turn) = match parse_fen(start_fen) {
        Ok(pos) => (pos.fullmoves().get(), pos.turn()),
        Err(_) => (1, Color::White),
    };
    let mut tokens: Vec<String> = Vec::with_capacity(moves.len() * 2 + 1);
    for (i, m) in moves.iter().enumerate() {
        if turn == Color::White {
            tokens.push(format!("{fullmove}."));
        } else if i == 0 {
            tokens.push(format!("{fullmove}..."));
        }
        tokens.push(m.san.clone());
        if let Some(c) = m.clock_ms {
            tokens.push(format!("{{ [%clk {}] }}", format_clock(c)));
        }
        if turn == Color::Black {
            fullmove += 1;
        }
        turn = !turn;
    }
    tokens.push(result.as_str().to_string());

    // Wrap movetext at 80 columns.
    let mut line = String::new();
    for t in tokens {
        if !line.is_empty() && line.len() + 1 + t.len() > 80 {
            out.push_str(&line);
            out.push('\n');
            line.clear();
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(&t);
    }
    out.push_str(&line);
    out.push_str("\n\n");
    out
}

/// A move parsed from PGN.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedMove {
    pub uci: String,
    pub san: String,
    pub clock_ms: Option<i64>,
}

/// A game parsed from PGN. Parsing stops at the first illegal move (recorded in `error`).
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedGame {
    pub tags: Vec<(String, String)>,
    pub start_fen: String,
    pub moves: Vec<ParsedMove>,
    pub result: GameResult,
    pub error: Option<String>,
}

impl ParsedGame {
    pub fn tag(&self, name: &str) -> Option<&str> {
        self.tags
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Rebuilds the game through chess-core (all moves re-validated).
    pub fn to_game(&self) -> Result<Game, ChessError> {
        let ucis: Vec<String> = self.moves.iter().map(|m| m.uci.clone()).collect();
        Game::from_uci_moves(&self.start_fen, &ucis)
    }
}

#[derive(Default)]
struct Builder {
    tags: Vec<(String, String)>,
    pos: Option<Chess>,
    start_fen: Option<String>,
    moves: Vec<ParsedMove>,
    result: Option<GameResult>,
    error: Option<String>,
    has_movetext: bool,
}

impl Builder {
    fn is_empty(&self) -> bool {
        self.tags.is_empty() && self.moves.is_empty() && !self.has_movetext
    }

    fn ensure_pos(&mut self) {
        if self.pos.is_some() || self.error.is_some() {
            return;
        }
        let fen = self
            .tags
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("FEN"))
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| START_FEN.to_string());
        match parse_fen(&fen) {
            Ok(pos) => {
                self.start_fen = Some(crate::game::fen_of(&pos));
                self.pos = Some(pos);
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn san(&mut self, token: &str) {
        self.has_movetext = true;
        self.ensure_pos();
        if self.error.is_some() {
            return;
        }
        let pos = self.pos.as_mut().expect("position initialised");
        match parse_san_move(pos, token) {
            Ok(m) => {
                let san = san_of(pos, m);
                let uci = move_to_uci(m);
                pos.play_unchecked(m);
                self.moves.push(ParsedMove {
                    uci,
                    san,
                    clock_ms: None,
                });
            }
            Err(e) => {
                self.error = Some(format!("move {}: {e}", self.moves.len() + 1));
            }
        }
    }

    fn comment(&mut self, text: &str) {
        if let Some(idx) = text.find("[%clk")
            && let Some(m) = self.moves.last_mut()
            && m.clock_ms.is_none()
        {
            let rest = &text[idx + 5..];
            let end = rest.find(']').unwrap_or(rest.len());
            m.clock_ms = parse_clock(rest[..end].trim());
        }
    }

    fn finish(mut self) -> Option<ParsedGame> {
        if self.is_empty() {
            return None;
        }
        self.ensure_pos();
        let tag_result = self
            .tags
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("Result"))
            .and_then(|(_, v)| GameResult::parse(v));
        Some(ParsedGame {
            start_fen: self.start_fen.unwrap_or_else(|| START_FEN.to_string()),
            result: self.result.or(tag_result).unwrap_or(GameResult::Ongoing),
            tags: self.tags,
            moves: self.moves,
            error: self.error,
        })
    }
}

fn is_delim(c: char) -> bool {
    c.is_whitespace() || matches!(c, '{' | '}' | '(' | ')' | '[' | ']' | ';' | '$')
}

/// Strips a leading move number (`12.`, `12...`) from a token.
fn strip_move_number(tok: &str) -> &str {
    let digits = tok.chars().take_while(|c| c.is_ascii_digit()).count();
    if digits > 0 && tok[digits..].starts_with('.') {
        tok[digits..].trim_start_matches('.')
    } else {
        tok
    }
}

/// Parses every game in a PGN text.
pub fn parse_pgn(text: &str) -> Vec<ParsedGame> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut games = Vec::new();
    let mut cur = Builder::default();
    let mut depth = 0usize; // variation nesting
    let mut i = 0usize;
    let mut at_line_start = true;

    while i < n {
        let c = chars[i];
        if at_line_start && c == '%' {
            while i < n && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        at_line_start = c == '\n';
        match c {
            _ if c.is_whitespace() => i += 1,
            '{' => {
                let start = i + 1;
                i += 1;
                while i < n && chars[i] != '}' {
                    i += 1;
                }
                if depth == 0 {
                    let body: String = chars[start..i.min(n)].iter().collect();
                    cur.comment(&body);
                }
                i += 1;
            }
            ';' => {
                while i < n && chars[i] != '\n' {
                    i += 1;
                }
            }
            '(' => {
                depth += 1;
                i += 1;
            }
            ')' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            '[' if depth == 0 => {
                // Tag pair. A tag after movetext starts a new game.
                if (cur.has_movetext || cur.result.is_some())
                    && let Some(g) = std::mem::take(&mut cur).finish()
                {
                    games.push(g);
                }
                i += 1;
                let mut name = String::new();
                while i < n && chars[i].is_whitespace() {
                    i += 1;
                }
                while i < n && !chars[i].is_whitespace() && chars[i] != '"' && chars[i] != ']' {
                    name.push(chars[i]);
                    i += 1;
                }
                while i < n && chars[i] != '"' && chars[i] != ']' {
                    i += 1;
                }
                let mut value = String::new();
                if i < n && chars[i] == '"' {
                    i += 1;
                    while i < n && chars[i] != '"' {
                        if chars[i] == '\\' && i + 1 < n {
                            i += 1;
                        }
                        value.push(chars[i]);
                        i += 1;
                    }
                    i += 1;
                }
                while i < n && chars[i] != ']' && chars[i] != '\n' {
                    i += 1;
                }
                if i < n && chars[i] == ']' {
                    i += 1;
                }
                if !name.is_empty() {
                    cur.tags.push((name, value));
                }
            }
            '[' | ']' => i += 1,
            '$' => {
                i += 1;
                while i < n && chars[i].is_ascii_digit() {
                    i += 1;
                }
            }
            _ => {
                let start = i;
                while i < n && !is_delim(chars[i]) {
                    i += 1;
                }
                if depth > 0 {
                    continue;
                }
                let tok: String = chars[start..i].iter().collect();
                if let Some(r) = GameResult::parse(&tok) {
                    cur.result = Some(r);
                    cur.has_movetext = true;
                    if let Some(g) = std::mem::take(&mut cur).finish() {
                        games.push(g);
                    }
                    continue;
                }
                let tok = strip_move_number(&tok);
                let tok = tok.trim_end_matches(['!', '?']);
                if tok.is_empty() || tok.chars().all(|c| c.is_ascii_digit() || c == '.') {
                    if !tok.is_empty() {
                        cur.has_movetext = true;
                    }
                    continue;
                }
                if matches!(tok, "--" | "Z0" | "e.p." | "ep") {
                    continue;
                }
                cur.san(tok);
            }
        }
    }
    if let Some(g) = cur.finish() {
        games.push(g);
    }
    games
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_format_roundtrip() {
        assert_eq!(format_clock(299_000), "0:04:59");
        assert_eq!(format_clock(3_723_400), "1:02:03.4");
        assert_eq!(parse_clock("0:04:59"), Some(299_000));
        assert_eq!(parse_clock("1:02:03.4"), Some(3_723_400));
    }

    #[test]
    fn strips_numbers() {
        assert_eq!(strip_move_number("12.e4"), "e4");
        assert_eq!(strip_move_number("12..."), "");
        assert_eq!(strip_move_number("e4"), "e4");
    }
}
