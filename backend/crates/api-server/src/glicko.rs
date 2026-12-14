//! Glicko-2 rating system (Glickman, 2013), one rating period per game / puzzle.

const SCALE: f64 = 173.7178;
pub const DEFAULT_RATING: f64 = 1500.0;
pub const DEFAULT_RD: f64 = 350.0;
pub const DEFAULT_VOLATILITY: f64 = 0.06;
const TAU: f64 = 0.5;
const MIN_RD: f64 = 30.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rating {
    pub rating: f64,
    pub rd: f64,
    pub volatility: f64,
}

impl Default for Rating {
    fn default() -> Self {
        Rating {
            rating: DEFAULT_RATING,
            rd: DEFAULT_RD,
            volatility: DEFAULT_VOLATILITY,
        }
    }
}

/// One result against an opponent: (opponent rating, opponent RD, score 0/0.5/1).
#[derive(Debug, Clone, Copy)]
pub struct Outcome {
    pub opponent_rating: f64,
    pub opponent_rd: f64,
    pub score: f64,
}

fn g(phi: f64) -> f64 {
    1.0 / (1.0 + 3.0 * phi * phi / (std::f64::consts::PI * std::f64::consts::PI)).sqrt()
}

/// Updates `r` with the results of one rating period.
pub fn update(r: Rating, outcomes: &[Outcome]) -> Rating {
    let mu = (r.rating - DEFAULT_RATING) / SCALE;
    let phi = r.rd / SCALE;
    let sigma = r.volatility;
    if outcomes.is_empty() {
        let phi_star = (phi * phi + sigma * sigma).sqrt();
        return Rating {
            rating: r.rating,
            rd: (phi_star * SCALE).min(DEFAULT_RD),
            volatility: sigma,
        };
    }
    let mut v_inv = 0.0;
    let mut delta_sum = 0.0;
    for o in outcomes {
        let mu_j = (o.opponent_rating - DEFAULT_RATING) / SCALE;
        let phi_j = o.opponent_rd / SCALE;
        let gj = g(phi_j);
        let e = 1.0 / (1.0 + (-gj * (mu - mu_j)).exp());
        v_inv += gj * gj * e * (1.0 - e);
        delta_sum += gj * (o.score - e);
    }
    let v = 1.0 / v_inv;
    let delta = v * delta_sum;

    // volatility: Illinois algorithm
    let a = (sigma * sigma).ln();
    let f = |x: f64| {
        let ex = x.exp();
        let d2 = delta * delta;
        let p2 = phi * phi;
        ex * (d2 - p2 - v - ex) / (2.0 * (p2 + v + ex).powi(2)) - (x - a) / (TAU * TAU)
    };
    let eps = 1e-6;
    let mut big_a = a;
    let mut big_b = if delta * delta > phi * phi + v {
        (delta * delta - phi * phi - v).ln()
    } else {
        let mut k = 1.0;
        while f(a - k * TAU) < 0.0 {
            k += 1.0;
        }
        a - k * TAU
    };
    let mut fa = f(big_a);
    let mut fb = f(big_b);
    let mut iterations = 0;
    while (big_b - big_a).abs() > eps && iterations < 100 {
        let c = big_a + (big_a - big_b) * fa / (fb - fa);
        let fc = f(c);
        if fc * fb <= 0.0 {
            big_a = big_b;
            fa = fb;
        } else {
            fa /= 2.0;
        }
        big_b = c;
        fb = fc;
        iterations += 1;
    }
    let sigma_new = (big_a / 2.0).exp();
    let phi_star = (phi * phi + sigma_new * sigma_new).sqrt();
    let phi_new = 1.0 / (1.0 / (phi_star * phi_star) + 1.0 / v).sqrt();
    let mu_new = mu + phi_new * phi_new * delta_sum;
    Rating {
        rating: SCALE * mu_new + DEFAULT_RATING,
        rd: (SCALE * phi_new).clamp(MIN_RD, DEFAULT_RD),
        volatility: sigma_new,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glickman_example() {
        let r = Rating {
            rating: 1500.0,
            rd: 200.0,
            volatility: 0.06,
        };
        let out = update(
            r,
            &[
                Outcome { opponent_rating: 1400.0, opponent_rd: 30.0, score: 1.0 },
                Outcome { opponent_rating: 1550.0, opponent_rd: 100.0, score: 0.0 },
                Outcome { opponent_rating: 1700.0, opponent_rd: 300.0, score: 0.0 },
            ],
        );
        assert!((out.rating - 1464.06).abs() < 0.05, "{}", out.rating);
        assert!((out.rd - 151.52).abs() < 0.05, "{}", out.rd);
        assert!((out.volatility - 0.05999).abs() < 1e-4, "{}", out.volatility);
    }

    #[test]
    fn win_raises_loss_lowers() {
        let r = Rating::default();
        let w = update(r, &[Outcome { opponent_rating: 1500.0, opponent_rd: 50.0, score: 1.0 }]);
        let l = update(r, &[Outcome { opponent_rating: 1500.0, opponent_rd: 50.0, score: 0.0 }]);
        assert!(w.rating > 1500.0 && l.rating < 1500.0);
        assert!(w.rd < 350.0);
    }
}
