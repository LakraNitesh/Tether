"""Performance metrics for daily return series."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sharpe(returns: pd.Series, rf_annual: float = 0.0) -> float:
    excess = returns - rf_annual / TRADING_DAYS
    if excess.std() == 0:
        return 0.0
    return float(np.sqrt(TRADING_DAYS) * excess.mean() / excess.std())


def sortino(returns: pd.Series, rf_annual: float = 0.0) -> float:
    excess = returns - rf_annual / TRADING_DAYS
    downside = excess[excess < 0].std()
    if downside == 0 or np.isnan(downside):
        return 0.0
    return float(np.sqrt(TRADING_DAYS) * excess.mean() / downside)


def max_drawdown(returns: pd.Series) -> float:
    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    return float((equity / peak - 1).min())


def annual_return(returns: pd.Series) -> float:
    total = (1 + returns).prod()
    years = len(returns) / TRADING_DAYS
    if years <= 0 or total <= 0:
        return 0.0
    return float(total ** (1 / years) - 1)


def annual_vol(returns: pd.Series) -> float:
    return float(returns.std() * np.sqrt(TRADING_DAYS))


def summary(returns: pd.Series, name: str = "strategy") -> pd.Series:
    active = returns[returns != 0]
    return pd.Series(
        {
            "annual_return": annual_return(returns),
            "annual_vol": annual_vol(returns),
            "sharpe": sharpe(returns),
            "sortino": sortino(returns),
            "max_drawdown": max_drawdown(returns),
            "pct_days_active": len(active) / max(len(returns), 1),
            "win_rate_active_days": (active > 0).mean() if len(active) else 0.0,
        },
        name=name,
    )
