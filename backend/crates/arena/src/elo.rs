//! Relative Elo ratings with 95% confidence intervals.
//!
//! **Method.** Bradley–Terry / logistic maximum-likelihood. With `γ_i = 10^(r_i/400)` the
//! expected score of `i` against `j` is `γ_i / (γ_i + γ_j)`; draws count as half a win. The MLE
//! is found with Hunter's MM iteration `γ_i ← W_i / Σ_j n_ij / (γ_i + γ_j)`. To keep ratings
//! finite for perfect or zero scores, every participant also gets one virtual draw against a
//! fixed anchor of rating 0 (a weak prior). Ratings are re-centred so the participants' mean
//! is 0 ("relative Elo").
//!
//! **Confidence interval.** From the observed Fisher information in natural log-strength units,
//! `I_i = Σ_j n_ij p_ij (1 − p_ij)` (including the virtual game), the standard error is
//! `1/√I_i`, converted to Elo by `400 / ln 10`. The reported `elo_ci` is the 95% half-width,
//! `1.96 · SE`. (Diagonal approximation: covariance between ratings is ignored.)

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EloEstimate {
    pub elo: f64,
    /// 95% confidence half-width.
    pub ci: f64,
}

const ELO_PER_NAT: f64 = 400.0 / std::f64::consts::LN_10;

/// `games[i][j]` = number of games between i and j; `points[i][j]` = points i scored vs j.
pub fn estimate_elo(games: &[Vec<f64>], points: &[Vec<f64>]) -> Vec<EloEstimate> {
    let n = games.len();
    if n == 0 {
        return Vec::new();
    }
    // strengths gamma_i; index n is the virtual anchor (gamma = 1)
    let mut gamma = vec![1.0f64; n];
    let wins: Vec<f64> = (0..n)
        .map(|i| points[i].iter().sum::<f64>() + 0.5)
        .collect();
    for _ in 0..10_000 {
        let mut max_change = 0.0f64;
        let mut next = gamma.clone();
        for i in 0..n {
            let mut denom = 1.0 / (gamma[i] + 1.0); // virtual game vs anchor
            for j in 0..n {
                if i != j && games[i][j] > 0.0 {
                    denom += games[i][j] / (gamma[i] + gamma[j]);
                }
            }
            next[i] = (wins[i] / denom).clamp(1e-12, 1e12);
            max_change = max_change.max((next[i].ln() - gamma[i].ln()).abs());
        }
        gamma = next;
        if max_change < 1e-10 {
            break;
        }
    }
    let ratings: Vec<f64> = gamma.iter().map(|g| g.log10() * 400.0).collect();
    let mean = ratings.iter().sum::<f64>() / n as f64;
    (0..n)
        .map(|i| {
            let p_anchor = gamma[i] / (gamma[i] + 1.0);
            let mut info = p_anchor * (1.0 - p_anchor);
            for j in 0..n {
                if i != j && games[i][j] > 0.0 {
                    let p = gamma[i] / (gamma[i] + gamma[j]);
                    info += games[i][j] * p * (1.0 - p);
                }
            }
            let se = ELO_PER_NAT / info.max(1e-9).sqrt();
            EloEstimate {
                elo: ratings[i] - mean,
                ci: 1.96 * se,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(n: usize) -> Vec<Vec<f64>> {
        vec![vec![0.0; n]; n]
    }

    #[test]
    fn equal_players_are_equal() {
        let mut g = matrix(2);
        let mut p = matrix(2);
        g[0][1] = 10.0;
        g[1][0] = 10.0;
        p[0][1] = 5.0;
        p[1][0] = 5.0;
        let e = estimate_elo(&g, &p);
        assert!(e[0].elo.abs() < 1e-6);
        assert!(e[1].elo.abs() < 1e-6);
        assert!(e[0].ci > 0.0);
    }

    #[test]
    fn stronger_player_rated_higher_and_ci_shrinks() {
        let mut g = matrix(3);
        let mut p = matrix(3);
        for (i, j, n, s) in [(0, 1, 20.0, 15.0), (0, 2, 20.0, 18.0), (1, 2, 20.0, 12.0)] {
            g[i][j] = n;
            g[j][i] = n;
            p[i][j] = s;
            p[j][i] = n - s;
        }
        let e = estimate_elo(&g, &p);
        assert!(e[0].elo > e[1].elo && e[1].elo > e[2].elo);
        let sum: f64 = e.iter().map(|x| x.elo).sum();
        assert!(sum.abs() < 1e-6);
        // 75% score ~ +190 Elo
        assert!((e[0].elo - e[1].elo) > 100.0);
        let mut g2 = g.clone();
        let mut p2 = p.clone();
        for row in g2.iter_mut().chain(p2.iter_mut()) {
            for v in row.iter_mut() {
                *v *= 4.0;
            }
        }
        let e2 = estimate_elo(&g2, &p2);
        assert!(e2[0].ci < e[0].ci);
    }

    #[test]
    fn perfect_score_stays_finite() {
        let mut g = matrix(2);
        let mut p = matrix(2);
        g[0][1] = 4.0;
        g[1][0] = 4.0;
        p[0][1] = 4.0;
        let e = estimate_elo(&g, &p);
        assert!(e[0].elo.is_finite() && e[0].elo > 0.0);
        assert!(e[1].elo < 0.0);
    }
}
