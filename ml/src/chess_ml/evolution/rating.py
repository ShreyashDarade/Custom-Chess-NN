"""Ratings and confidence intervals.

* `fit_elo`  - Bradley-Terry / Elo maximum likelihood from pairwise W/D/L counts. Draws count as
  half a win for each side (the standard Elo-MLE treatment; equivalent to a Davidson model with a
  fixed draw parameter for the purpose of ranking). A weak Gaussian prior (a few virtual draws
  against the anchor) keeps perfect scores finite. Solved by Newton's method on the logistic
  log-likelihood. 95% CIs come from the inverse observed Fisher information (with the anchor
  fixed), or from a parametric bootstrap if requested.
* `wilson_interval` - Wilson score interval for a score fraction (draws = half points).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

LOG10 = math.log(10.0)
ELO_SCALE = 400.0 / LOG10  # logistic scale: P(win) = 1 / (1 + exp(-(Ra - Rb) / ELO_SCALE))
Z95 = 1.959963984540054


@dataclass
class PairRecord:
    a: str
    b: str
    a_wins: int = 0
    draws: int = 0
    b_wins: int = 0

    @property
    def games(self) -> int:
        return self.a_wins + self.draws + self.b_wins


@dataclass
class EloResult:
    ratings: dict[str, float]
    ci_low: dict[str, float]
    ci_high: dict[str, float]
    stderr: dict[str, float]
    games: dict[str, int]

    def interval(self, name: str) -> tuple[float, float]:
        return self.ci_low[name], self.ci_high[name]


def expected_score(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-(ra - rb) / 400.0))


def wilson_interval(score: float, n: float, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion `score` (0..1) observed over `n` trials."""
    if n <= 0:
        return 0.0, 1.0
    p = min(1.0, max(0.0, score))
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def score_of(wins: int, draws: int, losses: int) -> tuple[float, int]:
    n = wins + draws + losses
    return ((wins + 0.5 * draws) / n if n else 0.5), n


def merge_records(records: Iterable[PairRecord]) -> list[PairRecord]:
    merged: dict[tuple[str, str], PairRecord] = {}
    for r in records:
        if r.a == r.b or r.games == 0:
            continue
        if (r.a, r.b) in merged:
            m = merged[(r.a, r.b)]
            m.a_wins += r.a_wins; m.draws += r.draws; m.b_wins += r.b_wins  # noqa: E702
        elif (r.b, r.a) in merged:
            m = merged[(r.b, r.a)]
            m.a_wins += r.b_wins; m.draws += r.draws; m.b_wins += r.a_wins  # noqa: E702
        else:
            merged[(r.a, r.b)] = PairRecord(r.a, r.b, r.a_wins, r.draws, r.b_wins)
    return list(merged.values())


def fit_elo(records: Sequence[PairRecord], anchor: str | None = None, anchor_rating: float = 1500.0,
            prior_games: float = 2.0, players: Sequence[str] | None = None, iters: int = 100,
            bootstrap: int = 0, rng: np.random.Generator | None = None) -> EloResult:
    """MLE Elo ratings. `anchor` is held at `anchor_rating` (default: the mean is anchor_rating).

    `prior_games` virtual draws against the anchor level regularise every player (essential for
    perfect scores, negligible once a player has dozens of games)."""
    recs = merge_records(records)
    names = list(dict.fromkeys(list(players or []) + [n for r in recs for n in (r.a, r.b)]))
    if anchor is not None and anchor not in names:
        names.append(anchor)
    k = len(names)
    if k == 0:
        return EloResult({}, {}, {}, {}, {})
    idx = {n: i for i, n in enumerate(names)}
    ia = np.array([idx[r.a] for r in recs], dtype=np.int64)
    ib = np.array([idx[r.b] for r in recs], dtype=np.int64)
    n_ab = np.array([r.games for r in recs], dtype=np.float64)
    s_ab = np.array([r.a_wins + 0.5 * r.draws for r in recs], dtype=np.float64)
    games = {n: 0 for n in names}
    for r in recs:
        games[r.a] += r.games
        games[r.b] += r.games

    def solve(s_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        theta = np.zeros(k)  # natural (logistic) units
        free = np.ones(k, dtype=bool)
        if anchor is not None:
            free[idx[anchor]] = False
        h = np.zeros((k, k))
        for _ in range(iters):
            d = theta[ia] - theta[ib]
            p = 1.0 / (1.0 + np.exp(-d))
            grad = np.zeros(k)
            np.add.at(grad, ia, s_obs - n_ab * p)
            np.add.at(grad, ib, -(s_obs - n_ab * p))
            w = n_ab * p * (1 - p)
            h = np.zeros((k, k))
            np.add.at(h, (ia, ia), w)
            np.add.at(h, (ib, ib), w)
            np.add.at(h, (ia, ib), -w)
            np.add.at(h, (ib, ia), -w)
            # prior: `prior_games` virtual draws vs a reference at the anchor level (theta_ref)
            ref = theta[idx[anchor]] if anchor is not None else 0.0
            pr = 1.0 / (1.0 + np.exp(-(theta - ref)))
            grad += prior_games * (0.5 - pr)
            h[np.diag_indices(k)] += prior_games * pr * (1 - pr)
            if anchor is None:
                # sum-to-zero gauge via a stiff penalty on the mean
                grad -= 1e-3 * theta.mean()
                h += 1e-3 / k
            hf = h[np.ix_(free, free)]
            step = np.linalg.solve(hf + 1e-9 * np.eye(hf.shape[0]), grad[free])
            step = np.clip(step, -3.0, 3.0)
            theta[free] += step
            if np.max(np.abs(step)) < 1e-9:
                break
        if anchor is None:
            theta -= theta.mean()
        cov = np.zeros((k, k))
        hf = h[np.ix_(free, free)]
        try:
            cov_f = np.linalg.inv(hf + 1e-9 * np.eye(hf.shape[0]))
        except np.linalg.LinAlgError:
            cov_f = np.linalg.pinv(hf)
        cov[np.ix_(free, free)] = cov_f
        return theta, cov

    theta, cov = solve(s_ab)
    base = anchor_rating
    ratings = {n: float(base + theta[idx[n]] * ELO_SCALE) for n in names}
    se = {n: float(math.sqrt(max(cov[idx[n], idx[n]], 0.0)) * ELO_SCALE) for n in names}
    if bootstrap > 0 and len(recs):
        rng = rng or np.random.default_rng(0)
        samples = np.zeros((bootstrap, k))
        p_hat = 1.0 / (1.0 + np.exp(-(theta[ia] - theta[ib])))
        for bi in range(bootstrap):
            s_boot = np.array([rng.binomial(int(n2 * 2), p) / 2.0 for n2, p in zip(n_ab, p_hat)])
            th, _ = solve(s_boot)
            samples[bi] = base + th * ELO_SCALE
        lo = np.percentile(samples, 2.5, axis=0)
        hi = np.percentile(samples, 97.5, axis=0)
        ci_low = {n: float(lo[idx[n]]) for n in names}
        ci_high = {n: float(hi[idx[n]]) for n in names}
        se = {n: float(samples[:, idx[n]].std()) for n in names}
    else:
        ci_low = {n: ratings[n] - Z95 * se[n] for n in names}
        ci_high = {n: ratings[n] + Z95 * se[n] for n in names}
    return EloResult(ratings, ci_low, ci_high, se, games)
