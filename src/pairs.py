"""Pair selection: correlation prefilter + Engle-Granger cointegration scan.

Important: pair selection must only ever see the TRAINING window. Selecting
pairs on the full sample and then backtesting on the same data is lookahead
bias. run_research.py enforces this split.

Multiple comparisons: scanning N(N-1)/2 pairs at p < 0.05 will produce false
positives by chance (~5% of independent tests). We therefore (a) report the
number of tests run, (b) optionally apply a Bonferroni-style adjusted
threshold, and (c) rely on out-of-sample validation as the real arbiter.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint


@dataclass
class PairResult:
    leg_y: str
    leg_x: str
    pvalue: float
    hedge_ratio: float
    half_life: float  # days for spread to mean-revert halfway
    tstat: float = float("nan")  # Engle-Granger ADF t-statistic


def estimate_hedge_ratio(y: pd.Series, x: pd.Series) -> float:
    """OLS hedge ratio: y = alpha + beta * x."""
    X = sm.add_constant(x.values)
    model = sm.OLS(y.values, X).fit()
    return float(model.params[1])


def spread_half_life(spread: pd.Series) -> float:
    """Half-life of mean reversion via AR(1) fit on the spread.

    delta_s[t] = a + b * s[t-1] + eps  =>  half_life = -ln(2) / b
    Returns inf if the spread is not mean-reverting (b >= 0).
    """
    lagged = spread.shift(1).dropna()
    delta = spread.diff().dropna()
    X = sm.add_constant(lagged.values)
    b = sm.OLS(delta.values, X).fit().params[1]
    if b >= 0:
        return float("inf")
    return float(-np.log(2) / b)


def scan_pairs(
    prices: pd.DataFrame,
    corr_threshold: float = 0.8,
    pvalue_threshold: float = 0.05,
    bonferroni: bool = False,
    max_half_life: float = 60.0,
    min_half_life: float = 1.0,
) -> tuple[list[PairResult], int]:
    """Scan all pairs in the price universe for cointegration.

    Pipeline: correlation prefilter (cheap) -> Engle-Granger test (expensive)
    -> half-life sanity filter. Returns (selected pairs, number of coint
    tests run) so the caller can reason about multiple comparisons.
    """
    log_prices = np.log(prices)
    returns = log_prices.diff().dropna()
    corr = returns.corr()

    candidates = [
        (a, b)
        for a, b in combinations(prices.columns, 2)
        if corr.loc[a, b] >= corr_threshold
    ]

    n_tests = len(candidates)
    threshold = pvalue_threshold / max(n_tests, 1) if bonferroni else pvalue_threshold

    results = []
    for a, b in candidates:
        # Engle-Granger is asymmetric; test both orderings, keep the better.
        t_ab, p_ab, _ = coint(log_prices[a], log_prices[b])
        t_ba, p_ba, _ = coint(log_prices[b], log_prices[a])
        y, x, p, t = (a, b, p_ab, t_ab) if p_ab <= p_ba else (b, a, p_ba, t_ba)

        if p >= threshold:
            continue

        beta = estimate_hedge_ratio(log_prices[y], log_prices[x])
        spread = log_prices[y] - beta * log_prices[x]
        hl = spread_half_life(spread)
        if not (min_half_life <= hl <= max_half_life):
            continue

        results.append(PairResult(y, x, p, beta, hl, t))

    results.sort(key=lambda r: r.pvalue)
    return results, n_tests
