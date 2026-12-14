//! Position and game analysis: Stockfish (centipawn loss, classification, Lichess accuracy)
//! plus neural "human-likeness" through gRPC `EvaluateBatch`.

use std::sync::Arc;
use std::time::Duration;

use chess_core::{Color, START_FEN};
use futures_util::future::join_all;
use ml_client::{EvaluateBatchRequest, EvaluateRequest, PlayerConditioning, SelectMoveRequest};
use sqlx::Row;
use stockfish_uci::{AnalyseOptions, Analysis, UciError};

use crate::app::App;
use crate::error::{ApiError, ApiResult};
use crate::models::*;
use crate::util::now_ms;

/// Evaluations are capped to ±1000 cp (win-probability saturation) before computing losses.
const CP_CAP: i32 = 1000;

/// Lichess win% of a White-POV centipawn score.
pub fn win_percent(cp: i32) -> f64 {
    let cp = cp.clamp(-CP_CAP, CP_CAP) as f64;
    50.0 + 50.0 * (2.0 / (1.0 + (-0.003_682_08 * cp).exp()) - 1.0)
}

/// Lichess per-move accuracy from the mover's win% before and after the move.
pub fn move_accuracy(win_before: f64, win_after: f64) -> f64 {
    if win_after >= win_before {
        return 100.0;
    }
    let diff = win_before - win_after;
    (103.1668 * (-0.04354 * diff).exp() - 3.1669 + 1.0).clamp(0.0, 100.0)
}

fn std_dev(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    (xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / xs.len() as f64).sqrt()
}

/// Lichess game accuracy: mean of the volatility-weighted mean and the harmonic mean of the
/// per-move accuracies. `win_white` has one entry per position (start + after each move);
/// `movers[i]` is the colour that played move `i`.
pub fn game_accuracy(win_white: &[f64], movers: &[Color]) -> (Option<f64>, Option<f64>) {
    let n_moves = movers.len();
    if n_moves == 0 || win_white.len() != n_moves + 1 {
        return (None, None);
    }
    let window = (n_moves / 10).clamp(2, 8).min(win_white.len());
    let mut windows: Vec<&[f64]> = Vec::new();
    for _ in 0..window.saturating_sub(2) {
        windows.push(&win_white[..window]);
    }
    for w in win_white.windows(window) {
        windows.push(w);
    }
    let weights: Vec<f64> = windows.iter().map(|w| std_dev(w).clamp(0.5, 12.0)).collect();
    let mut per_color: [(Vec<f64>, Vec<f64>); 2] = [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
    for i in 0..n_moves {
        let (prev, next) = (win_white[i], win_white[i + 1]);
        let (b, a) = match movers[i] {
            Color::White => (prev, next),
            Color::Black => (100.0 - prev, 100.0 - next),
        };
        let acc = move_accuracy(b, a);
        let idx = if movers[i] == Color::White { 0 } else { 1 };
        per_color[idx].0.push(acc);
        per_color[idx].1.push(*weights.get(i).unwrap_or(&1.0));
    }
    let calc = |(accs, ws): &(Vec<f64>, Vec<f64>)| -> Option<f64> {
        if accs.is_empty() {
            return None;
        }
        let wsum: f64 = ws.iter().sum();
        let weighted = accs.iter().zip(ws).map(|(a, w)| a * w).sum::<f64>() / wsum.max(1e-9);
        let harmonic = accs.len() as f64 / accs.iter().map(|a| 1.0 / a.max(0.001)).sum::<f64>();
        Some((weighted + harmonic) / 2.0)
    };
    (calc(&per_color[0]), calc(&per_color[1]))
}

/// Classification by centipawn loss (mover POV, capped evaluations).
pub fn classify(cp_loss: i32, is_best: bool, is_book: bool) -> &'static str {
    if is_book {
        "book"
    } else if is_best {
        "best"
    } else if cp_loss < 10 {
        "excellent"
    } else if cp_loss < 50 {
        "good"
    } else if cp_loss < 100 {
        "inaccuracy"
    } else if cp_loss < 250 {
        "mistake"
    } else {
        "blunder"
    }
}

fn sf_to_model(a: &Analysis) -> SfAnalysis {
    SfAnalysis {
        depth: a.depth,
        best_move: a.best_move.clone().unwrap_or_default(),
        best_move_san: a.best_move_san.clone().unwrap_or_default(),
        lines: a
            .lines
            .iter()
            .map(|l| SfLine {
                multipv: l.multipv,
                cp: l.cp,
                mate: l.mate,
                pv_uci: l.pv_uci.clone(),
                pv_san: l.pv_san.clone(),
            })
            .collect(),
    }
}

/// Per-colour accumulator: (cp losses, blunders, mistakes, inaccuracies, human probabilities).
type ColorAcc = (Vec<i32>, u32, u32, u32, Vec<f64>);

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

impl App {
    /// The move a skill tier's neural move selector would play here (same tier policy, personality
    /// conditioning and blunder check as an AI opponent). Used as a move hint in two-player games.
    pub async fn suggest_move(&self, req: MoveSuggestionRequest) -> ApiResult<MoveSuggestion> {
        let fen = chess_core::normalize_fen(&req.fen)?;
        let profile_id = req.profile_id.clone().filter(|p| !p.is_empty()).unwrap_or_else(|| "intermediate".to_string());
        let r = SelectMoveRequest {
            fen: fen.clone(),
            start_fen: req.start_fen.clone().unwrap_or_default(),
            uci_history: req.uci_history.clone(),
            model_id: req.model_id.clone().unwrap_or_default(),
            profile_id: profile_id.clone(),
            conditioning: Some(PlayerConditioning {
                target_elo: req.elo.unwrap_or(0),
                personality: req.personality.clone().unwrap_or_default(),
                ..Default::default()
            }),
            seed: 0,
            coach: true,
        };
        let resp = self.ml.select_move(r).await.map_err(ApiError::from)?;
        Ok(MoveSuggestion { fen, uci: resp.uci.clone(), san: resp.san.clone(), profile_id, insight: AiInsight::from(&resp) })
    }

    pub async fn analyse_position(&self, req: PositionAnalysisRequest) -> ApiResult<PositionAnalysis> {
        let fen = chess_core::normalize_fen(&req.fen)?;
        let depth = req.depth.unwrap_or(14).clamp(1, 30);
        let multipv = req.multipv.unwrap_or(3).clamp(1, 10);
        let sf_fut = async {
            if !self.stockfish.is_available() {
                return None;
            }
            match self
                .stockfish
                .analyse(&fen, AnalyseOptions { depth, multipv, timeout: Duration::from_secs(30) })
                .await
            {
                Ok(a) => Some(sf_to_model(&a)),
                Err(e) => {
                    tracing::warn!(error = %e, "stockfish analysis failed");
                    None
                }
            }
        };
        let nn_fut = async {
            let r = EvaluateRequest {
                fen: fen.clone(),
                start_fen: String::new(),
                uci_history: Vec::new(),
                model_id: req.model_id.clone().unwrap_or_default(),
                conditioning: Some(PlayerConditioning {
                    target_elo: req.elo.unwrap_or(0),
                    personality: req.personality.clone().unwrap_or_default(),
                    ..Default::default()
                }),
                top_k: 5,
                score_moves: Vec::new(),
            };
            match self.ml.evaluate(r).await {
                Ok(resp) => Some(NeuralAnalysis {
                    top_moves: resp
                        .top_moves
                        .iter()
                        .map(|m| NeuralMove {
                            uci: m.uci.clone(),
                            san: m.san.clone(),
                            probability: m.probability as f64,
                        })
                        .collect(),
                    eval: resp.eval.as_ref().map(Wdl::from).unwrap_or_default(),
                    predicted_elo: resp.predicted_elo as f64,
                    model_id: resp.model_id,
                }),
                Err(e) => {
                    tracing::debug!(error = %e, "neural evaluation unavailable");
                    None
                }
            }
        };
        let (stockfish, neural) = tokio::join!(sf_fut, nn_fut);
        Ok(PositionAnalysis { fen, stockfish, neural })
    }

    pub async fn get_game_analysis(&self, game_id: &str) -> ApiResult<GameAnalysis> {
        let row = sqlx::query("SELECT doc FROM game_analyses WHERE game_id = $1")
            .bind(game_id)
            .fetch_optional(&self.db.pool)
            .await?;
        match row {
            Some(r) => Ok(serde_json::from_str(&r.try_get::<String, _>("doc")?)?),
            None => {
                if !self.game_exists(game_id).await? {
                    return Err(ApiError::not_found(format!("game {game_id} not found")));
                }
                Err(ApiError::not_found(format!("game {game_id} has not been analysed")))
            }
        }
    }

    /// Full game analysis (synchronous) — persisted in `game_analyses`.
    pub async fn analyse_game(self: &Arc<Self>, game_id: &str, depth: Option<u32>) -> ApiResult<GameAnalysis> {
        let session = self.game_session(game_id).await?;
        if !self.stockfish.is_available() {
            return Err(ApiError::stockfish_unavailable("Stockfish is not available on this server"));
        }
        let depth = depth.unwrap_or(12).clamp(4, 24);
        let start_fen = session.game.start_fen().to_string();
        let mut fens = vec![start_fen.clone()];
        fens.extend(session.moves.iter().map(|m| m.fen_after.clone()));

        // Stockfish on every position, in parallel (the pool bounds concurrency)
        let opts = AnalyseOptions { depth, multipv: 1, timeout: Duration::from_secs(60) };
        let results = join_all(fens.iter().map(|f| self.stockfish.analyse(f, opts))).await;
        let mut evals: Vec<Analysis> = Vec::with_capacity(results.len());
        for r in results {
            match r {
                Ok(a) => evals.push(a),
                Err(UciError::Unavailable) => {
                    return Err(ApiError::stockfish_unavailable("Stockfish is not available"));
                }
                Err(e) => return Err(ApiError::stockfish_unavailable(format!("Stockfish failed: {e}"))),
            }
        }

        // Neural human-likeness (optional)
        let mut history: Vec<String> = Vec::new();
        let mut requests = Vec::with_capacity(session.moves.len());
        for (i, m) in session.moves.iter().enumerate() {
            let mover = if m.color == "white" { &session.white } else { &session.black };
            let opp = if m.color == "white" { &session.black } else { &session.white };
            requests.push(EvaluateRequest {
                fen: fens[i].clone(),
                start_fen: if start_fen == START_FEN { String::new() } else { start_fen.clone() },
                uci_history: history.clone(),
                model_id: String::new(),
                conditioning: Some(PlayerConditioning {
                    target_elo: mover.elo,
                    personality: String::new(),
                    opponent_elo: opp.elo,
                    ..Default::default()
                }),
                top_k: 1,
                score_moves: vec![m.uci.clone()],
            });
            history.push(m.uci.clone());
        }
        let neural = if requests.is_empty() {
            None
        } else {
            match self.ml.evaluate_batch(EvaluateBatchRequest { requests }).await {
                Ok(r) if r.responses.len() == session.moves.len() => Some(r.responses),
                Ok(_) => {
                    tracing::warn!("EvaluateBatch returned a mismatched number of responses");
                    None
                }
                Err(e) => {
                    tracing::info!(error = %e, "human-likeness unavailable for this analysis");
                    None
                }
            }
        };

        let white_cp: Vec<Option<i32>> = evals.iter().map(|a| a.white_cp()).collect();
        let mut moves_out = Vec::with_capacity(session.moves.len());
        let mut movers = Vec::with_capacity(session.moves.len());
        let mut sums: [ColorAcc; 2] = Default::default();
        for (i, m) in session.moves.iter().enumerate() {
            let color = if m.color == "white" { Color::White } else { Color::Black };
            movers.push(color);
            let before = white_cp[i];
            let after = white_cp[i + 1];
            let sign = if color == Color::White { 1 } else { -1 };
            let cp_loss = match (before, after) {
                (Some(b), Some(a)) => {
                    let (b, a) = (b.clamp(-CP_CAP, CP_CAP), a.clamp(-CP_CAP, CP_CAP));
                    ((b - a) * sign).clamp(0, CP_CAP)
                }
                _ => 0,
            };
            let best_uci = evals[i].best_move.clone().unwrap_or_default();
            let best_san = evals[i].best_move_san.clone().unwrap_or_default();
            let is_best = !best_uci.is_empty() && best_uci == m.uci;
            let is_book = m.ply <= 30 && self.openings.is_book_move(&fens[i], &m.uci, 2);
            let class = classify(cp_loss, is_best, is_book);
            let (hp, hr) = match &neural {
                Some(resp) => {
                    let scored = resp[i].scored_moves.iter().find(|s| s.uci == m.uci);
                    (scored.map(|s| s.probability as f64), scored.map(|s| s.rank))
                }
                None => (None, None),
            };
            let idx = if color == Color::White { 0 } else { 1 };
            let entry = &mut sums[idx];
            entry.0.push(cp_loss);
            match class {
                "blunder" => entry.1 += 1,
                "mistake" => entry.2 += 1,
                "inaccuracy" => entry.3 += 1,
                _ => {}
            }
            if let Some(p) = hp {
                entry.4.push(p);
            }
            moves_out.push(AnalysedMove {
                ply: m.ply,
                color: m.color.clone(),
                san: m.san.clone(),
                uci: m.uci.clone(),
                cp_before: before,
                cp_after: after,
                cp_loss,
                classification: class.to_string(),
                best_move_uci: best_uci,
                best_move_san: best_san,
                human_probability: hp.map(|p| (p * 10_000.0).round() / 10_000.0),
                human_rank: hr,
            });
        }
        let win_white: Vec<f64> = white_cp.iter().map(|c| win_percent(c.unwrap_or(0))).collect();
        let (acc_w, acc_b) = game_accuracy(&win_white, &movers);
        let summarise = |idx: usize, acc: Option<f64>| {
            let (losses, bl, mi, ina, probs) = &sums[idx];
            ColorSummary {
                acpl: if losses.is_empty() {
                    0.0
                } else {
                    round2(losses.iter().map(|x| *x as f64).sum::<f64>() / losses.len() as f64)
                },
                accuracy: round2(acc.unwrap_or(if losses.is_empty() { 0.0 } else { 100.0 })),
                blunders: *bl,
                mistakes: *mi,
                inaccuracies: *ina,
                human_likeness: (!probs.is_empty())
                    .then(|| (probs.iter().sum::<f64>() / probs.len() as f64 * 10_000.0).round() / 10_000.0),
            }
        };
        let analysis = GameAnalysis {
            game_id: session.id.clone(),
            depth,
            created_at: now_ms(),
            moves: moves_out,
            summary: AnalysisSummary {
                white: summarise(0, acc_w),
                black: summarise(1, acc_b),
            },
        };
        sqlx::query(
            "INSERT INTO game_analyses (game_id, depth, doc, created_at) VALUES ($1, $2, $3, $4)
             ON CONFLICT (game_id) DO UPDATE SET depth = excluded.depth, doc = excluded.doc,
                created_at = excluded.created_at",
        )
        .bind(&analysis.game_id)
        .bind(depth as i64)
        .bind(serde_json::to_string(&analysis)?)
        .bind(analysis.created_at)
        .execute(&self.db.pool)
        .await?;
        self.set_has_analysis(&analysis.game_id).await?;
        tracing::info!(game_id = %analysis.game_id, depth, plies = analysis.moves.len(), "game analysed");
        Ok(analysis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn win_percent_symmetry() {
        assert!((win_percent(0) - 50.0).abs() < 1e-9);
        assert!((win_percent(300) + win_percent(-300) - 100.0).abs() < 1e-9);
        assert!(win_percent(10_000) < 100.0 && win_percent(10_000) > 95.0);
    }

    #[test]
    fn accuracy_bounds() {
        assert_eq!(move_accuracy(50.0, 60.0), 100.0);
        assert!(move_accuracy(80.0, 20.0) < 10.0);
        let w = vec![50.0, 52.0, 51.0, 49.0, 50.0, 10.0, 12.0];
        let movers = [Color::White, Color::Black, Color::White, Color::Black, Color::White, Color::Black];
        let (aw, ab) = game_accuracy(&w, &movers);
        let (aw, ab) = (aw.unwrap(), ab.unwrap());
        assert!(aw < ab, "white blundered: {aw} vs {ab}");
        assert!((0.0..=100.0).contains(&aw));
    }

    #[test]
    fn classification_thresholds() {
        assert_eq!(classify(0, true, false), "best");
        assert_eq!(classify(5, false, false), "excellent");
        assert_eq!(classify(49, false, false), "good");
        assert_eq!(classify(99, false, false), "inaccuracy");
        assert_eq!(classify(249, false, false), "mistake");
        assert_eq!(classify(250, false, false), "blunder");
        assert_eq!(classify(300, false, true), "book");
    }
}
