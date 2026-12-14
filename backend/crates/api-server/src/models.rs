//! JSON types of the HTTP/WebSocket API (docs/API.md).

use chess_core::ClockSnapshot;
use serde::{Deserialize, Serialize};

// ------------------------------------------------------------------ system

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Health {
    pub status: String,
    pub version: String,
    pub database: String,
    pub ml_service: MlHealth,
    pub stockfish: StockfishHealth,
    /// True on a public deployment: training, tournaments and model changes are disabled.
    #[serde(default)]
    pub public_mode: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlHealth {
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_model_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StockfishHealth {
    pub available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

// ------------------------------------------------------------------ players

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Player {
    pub id: String,
    pub name: String,
    pub rating: f64,
    pub rating_deviation: f64,
    pub puzzle_rating: f64,
    pub games_played: i64,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorScore {
    pub games: u32,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PuzzleStats {
    pub attempted: i64,
    pub solved: i64,
    pub rating: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileScore {
    pub profile_id: String,
    pub games: u32,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonalityScore {
    pub personality: String,
    pub games: u32,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerStats {
    pub player: Player,
    pub games: u32,
    pub wins: u32,
    pub draws: u32,
    pub losses: u32,
    pub win_rate: f64,
    pub draw_rate: f64,
    pub loss_rate: f64,
    pub as_white: ColorScore,
    pub as_black: ColorScore,
    pub avg_acpl: Option<f64>,
    pub accuracy: Option<f64>,
    pub blunder_rate: Option<f64>,
    pub puzzles: PuzzleStats,
    pub by_profile: Vec<ProfileScore>,
    pub by_personality: Vec<PersonalityScore>,
    pub recent_form: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RatingPoint {
    pub ts: i64,
    pub rating: f64,
    pub game_id: Option<String>,
    pub kind: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CreatePlayer {
    pub name: String,
}

// ------------------------------------------------------------------ games

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SideKind {
    Human,
    Ai,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Side {
    pub kind: SideKind,
    pub name: String,
    pub player_id: Option<String>,
    pub profile_id: Option<String>,
    pub personality: Option<String>,
    pub model_id: Option<String>,
    pub elo: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GameMode {
    HumanVsAi,
    AiVsAi,
    HumanVsHuman,
    Imported,
}

impl GameMode {
    pub fn as_str(self) -> &'static str {
        match self {
            GameMode::HumanVsAi => "human_vs_ai",
            GameMode::AiVsAi => "ai_vs_ai",
            GameMode::HumanVsHuman => "human_vs_human",
            GameMode::Imported => "imported",
        }
    }
    pub fn parse(s: &str) -> Option<GameMode> {
        Some(match s {
            "human_vs_ai" => GameMode::HumanVsAi,
            "ai_vs_ai" => GameMode::AiVsAi,
            "human_vs_human" => GameMode::HumanVsHuman,
            "imported" => GameMode::Imported,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GameStatus {
    Active,
    Finished,
    Aborted,
}

impl GameStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            GameStatus::Active => "active",
            GameStatus::Finished => "finished",
            GameStatus::Aborted => "aborted",
        }
    }
    pub fn parse(s: &str) -> Option<GameStatus> {
        Some(match s {
            "active" => GameStatus::Active,
            "finished" => GameStatus::Finished,
            "aborted" => GameStatus::Aborted,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoveRecord {
    pub ply: u32,
    pub uci: String,
    pub san: String,
    pub fen_after: String,
    pub color: String,
    pub clock_ms: Option<i64>,
    pub think_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateMove {
    pub uci: String,
    pub san: String,
    pub probability: f64,
    pub prior: f64,
    pub q_value: f64,
    pub visits: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct Wdl {
    pub win: f64,
    pub draw: f64,
    pub loss: f64,
    pub expected_score: f64,
}

impl From<&ml_client::WdlEval> for Wdl {
    fn from(w: &ml_client::WdlEval) -> Self {
        Wdl {
            win: w.win as f64,
            draw: w.draw as f64,
            loss: w.loss as f64,
            expected_score: w.expected_score as f64,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AiInsight {
    pub candidates: Vec<CandidateMove>,
    pub eval: Wdl,
    pub think_time_ms: i64,
    pub decision_source: String,
    pub model_id: String,
    pub inference_ms: f64,
}

impl From<&ml_client::SelectMoveResponse> for AiInsight {
    fn from(r: &ml_client::SelectMoveResponse) -> Self {
        AiInsight {
            candidates: r
                .candidates
                .iter()
                .map(|c| CandidateMove {
                    uci: c.uci.clone(),
                    san: c.san.clone(),
                    probability: c.probability as f64,
                    prior: c.prior as f64,
                    q_value: c.q_value as f64,
                    visits: c.visits,
                })
                .collect(),
            eval: r.eval.as_ref().map(Wdl::from).unwrap_or_default(),
            think_time_ms: r.think_time_ms as i64,
            decision_source: r.decision_source.clone(),
            model_id: r.model_id.clone(),
            inference_ms: r.inference_ms as f64,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpeningRef {
    pub eco: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameState {
    pub id: String,
    pub mode: GameMode,
    pub status: GameStatus,
    pub result: String,
    pub termination: Option<String>,
    pub white: Side,
    pub black: Side,
    pub start_fen: String,
    pub fen: String,
    pub turn: String,
    pub in_check: bool,
    pub legal_moves: Vec<String>,
    pub moves: Vec<MoveRecord>,
    pub clock: Option<ClockSnapshot>,
    pub ai_thinking: bool,
    pub last_ai: Option<AiInsight>,
    pub opening: Option<OpeningRef>,
    pub tournament_id: Option<String>,
    pub has_analysis: bool,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameSummary {
    pub id: String,
    pub mode: GameMode,
    pub status: GameStatus,
    pub result: String,
    pub termination: Option<String>,
    pub white: Side,
    pub black: Side,
    pub opening: Option<OpeningRef>,
    pub created_at: i64,
    pub updated_at: i64,
    pub ply_count: i64,
    pub has_analysis: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameList {
    pub games: Vec<GameSummary>,
    pub total: i64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct AiSpec {
    pub profile_id: String,
    #[serde(default)]
    pub personality: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub elo: Option<i32>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct TimeControl {
    pub base_ms: i64,
    #[serde(default)]
    pub increment_ms: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CreateGame {
    pub mode: String,
    #[serde(default)]
    pub player_id: Option<String>,
    #[serde(default)]
    pub human_color: Option<String>,
    #[serde(default)]
    pub ai: Option<AiSpec>,
    #[serde(default)]
    pub white_ai: Option<AiSpec>,
    #[serde(default)]
    pub black_ai: Option<AiSpec>,
    #[serde(default)]
    pub time_control: Option<TimeControl>,
    #[serde(default)]
    pub start_fen: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MoveBody {
    pub uci: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ResignBody {
    #[serde(default)]
    pub color: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ImportBody {
    pub pgn: String,
    #[serde(default)]
    pub player_id: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct GamesQuery {
    pub player_id: Option<String>,
    pub status: Option<String>,
    pub mode: Option<String>,
    pub limit: Option<i64>,
    pub offset: Option<i64>,
}

// ------------------------------------------------------------------ analysis

#[derive(Debug, Clone, Deserialize)]
pub struct MoveSuggestionRequest {
    pub fen: String,
    /// Skill tier whose move selector makes the suggestion (default: intermediate).
    #[serde(default)]
    pub profile_id: Option<String>,
    #[serde(default)]
    pub personality: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub elo: Option<i32>,
    #[serde(default)]
    pub start_fen: Option<String>,
    #[serde(default)]
    pub uci_history: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoveSuggestion {
    pub fen: String,
    pub uci: String,
    pub san: String,
    pub profile_id: String,
    pub insight: AiInsight,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PositionAnalysisRequest {
    pub fen: String,
    #[serde(default)]
    pub depth: Option<u32>,
    #[serde(default)]
    pub multipv: Option<u32>,
    #[serde(default)]
    pub elo: Option<i32>,
    #[serde(default)]
    pub personality: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SfLine {
    pub multipv: u32,
    pub cp: Option<i32>,
    pub mate: Option<i32>,
    pub pv_uci: Vec<String>,
    pub pv_san: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SfAnalysis {
    pub depth: u32,
    pub best_move: String,
    pub best_move_san: String,
    pub lines: Vec<SfLine>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralMove {
    pub uci: String,
    pub san: String,
    pub probability: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralAnalysis {
    pub top_moves: Vec<NeuralMove>,
    pub eval: Wdl,
    pub predicted_elo: f64,
    pub model_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PositionAnalysis {
    pub fen: String,
    pub stockfish: Option<SfAnalysis>,
    pub neural: Option<NeuralAnalysis>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct GameAnalysisRequest {
    #[serde(default)]
    pub depth: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalysedMove {
    pub ply: u32,
    pub color: String,
    pub san: String,
    pub uci: String,
    pub cp_before: Option<i32>,
    pub cp_after: Option<i32>,
    pub cp_loss: i32,
    pub classification: String,
    pub best_move_uci: String,
    pub best_move_san: String,
    pub human_probability: Option<f64>,
    pub human_rank: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ColorSummary {
    pub acpl: f64,
    pub accuracy: f64,
    pub blunders: u32,
    pub mistakes: u32,
    pub inaccuracies: u32,
    pub human_likeness: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalysisSummary {
    pub white: ColorSummary,
    pub black: ColorSummary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameAnalysis {
    pub game_id: String,
    pub depth: u32,
    pub created_at: i64,
    pub moves: Vec<AnalysedMove>,
    pub summary: AnalysisSummary,
}

// ------------------------------------------------------------------ openings / puzzles

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExplorerMove {
    pub uci: String,
    pub san: String,
    pub games: u64,
    pub white_win_rate: f64,
    pub draw_rate: f64,
    pub black_win_rate: f64,
    pub avg_elo: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpeningExplorer {
    pub fen: String,
    pub opening: Option<OpeningRef>,
    pub total_games: u64,
    pub moves: Vec<ExplorerMove>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExploreQuery {
    pub fen: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Puzzle {
    pub id: String,
    pub fen: String,
    pub moves: Vec<String>,
    pub rating: i64,
    pub themes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThemeCount {
    pub theme: String,
    pub count: i64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct NextPuzzleQuery {
    pub player_id: Option<String>,
    pub theme: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PuzzleAttempt {
    pub player_id: String,
    pub solved: bool,
    #[serde(default)]
    pub time_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PuzzleAttemptResult {
    pub player_puzzle_rating: f64,
    pub delta: f64,
}

// ------------------------------------------------------------------ arena

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrosstableEntry {
    pub white: usize,
    pub black: usize,
    pub result: String,
    pub game_id: String,
    pub plies: u32,
    pub opening: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tournament {
    pub id: String,
    pub name: String,
    pub status: String,
    pub config: arena::TournamentConfig,
    pub games_total: usize,
    pub games_finished: usize,
    pub games_running: usize,
    pub standings: Vec<arena::Standing>,
    pub crosstable: Vec<CrosstableEntry>,
    pub avg_game_ms: f64,
    pub moves_per_sec: f64,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SetDefaultModel {
    pub model_id: String,
}
