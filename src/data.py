"""Data loading: yfinance download with local caching, plus synthetic data for tests."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data_cache")


def load_prices(
    tickers: list[str],
    start: str,
    end: str,
    cache: bool = True,
) -> pd.DataFrame:
    """Download adjusted close prices for tickers, with CSV caching.

    Returns a DataFrame indexed by date with one column per ticker.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_key = f"{'_'.join(sorted(tickers))}_{start}_{end}.csv"
    cache_path = os.path.join(CACHE_DIR, cache_key)

    if cache and os.path.exists(cache_path):
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    import yfinance as yf  # imported lazily so tests don't need it

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"]
    if isinstance(prices, pd.Series):  # single ticker case
        prices = prices.to_frame(tickers[0])

    # Drop tickers with >5% missing data, then forward-fill small gaps.
    keep = prices.columns[prices.isna().mean() < 0.05]
    prices = prices[keep].ffill().dropna()

    if cache:
        prices.to_csv(cache_path)
    return prices


def make_synthetic_pair(
    n: int = 1500,
    beta: float = 1.5,
    spread_vol: float = 0.01,
    mean_reversion: float = 0.1,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic cointegrated price pair for pipeline testing.

    Cointegration is constructed in LOG-price space (matching the signal
    model): log_x is a random walk, log_y = beta * log_x + OU spread.
    spread_vol is in daily log-spread units (e.g. 0.01 = ~1%).
    """
    rng = np.random.default_rng(seed)
    log_x = np.log(100) + np.cumsum(rng.normal(0, 0.01, n))

    # Ornstein-Uhlenbeck spread: mean-reverting around zero.
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = (
            spread[t - 1]
            - mean_reversion * spread[t - 1]
            + rng.normal(0, spread_vol)
        )

    log_y = beta * log_x + spread - np.log(100) * (beta - 1)
    dates = pd.bdate_range("2018-01-01", periods=n)
    return pd.DataFrame(
        {"SYN_X": np.exp(log_x), "SYN_Y": np.exp(log_y)}, index=dates
    )


def make_synthetic_universe(n_assets: int = 10, n: int = 1500, seed: int = 7) -> pd.DataFrame:
    """A universe of mostly-independent random walks plus one cointegrated pair."""
    rng = np.random.default_rng(seed)
    data = {}
    for i in range(n_assets - 2):
        data[f"RW_{i}"] = np.exp(np.log(100) + np.cumsum(rng.normal(0, 0.01, n)))
    pair = make_synthetic_pair(n=n, seed=seed + 1000)
    dates = pd.bdate_range("2018-01-01", periods=n)
    df = pd.DataFrame(data, index=dates)
    return pd.concat([df, pair], axis=1)
