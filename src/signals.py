"""Signal generation for a single pair.

Uses a ROLLING hedge ratio and z-score so the strategy adapts over time and,
critically, only uses information available at each point in time. Signals
are shifted by one day before use in the backtest (trade at next close).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_hedge_ratio(y: pd.Series, x: pd.Series, window: int = 60) -> pd.Series:
    """Rolling OLS beta of y on x (with intercept), computed causally."""
    x_mean = x.rolling(window).mean()
    y_mean = y.rolling(window).mean()
    cov = (x * y).rolling(window).mean() - x_mean * y_mean
    var = (x * x).rolling(window).mean() - x_mean**2
    return cov / var


def zscore_signal(
    prices: pd.DataFrame,
    leg_y: str,
    leg_x: str,
    hedge_ratio: float | None = None,
    beta_window: int = 60,
    z_window: int = 30,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_z: float = 4.0,
) -> pd.DataFrame:
    """Build spread, z-score, and target positions for a pair.

    hedge_ratio: if provided (e.g. estimated on the training window), a fixed
    beta is used — preferred, since rolling OLS betas are noisy and a fixed
    train-estimated beta guarantees no parameter is fit on test data. If
    None, falls back to a causal rolling estimate.

    Position convention: +1 means long spread (long y, short beta*x),
    -1 means short spread, 0 means flat. Entry when |z| > entry_z, exit
    when |z| < exit_z (mean reversion played out) or |z| > stop_z (the
    relationship may have broken down).
    """
    log_y = np.log(prices[leg_y])
    log_x = np.log(prices[leg_x])

    if hedge_ratio is not None:
        beta = pd.Series(hedge_ratio, index=prices.index)
    else:
        beta = rolling_hedge_ratio(log_y, log_x, beta_window)
    spread = log_y - beta * log_x
    z = (spread - spread.rolling(z_window).mean()) / spread.rolling(z_window).std()

    position = pd.Series(0.0, index=prices.index)
    current = 0.0
    for t in range(len(z)):
        zt = z.iloc[t]
        if np.isnan(zt):
            position.iloc[t] = current
            continue
        if current == 0.0:
            if zt > entry_z:
                current = -1.0  # spread rich: short y, long x
            elif zt < -entry_z:
                current = 1.0   # spread cheap: long y, short x
        else:
            if abs(zt) < exit_z or abs(zt) > stop_z:
                current = 0.0
        position.iloc[t] = current

    return pd.DataFrame(
        {"spread": spread, "zscore": z, "beta": beta, "position": position}
    )
