"""Backtest engine for a pairs strategy.

Key honesty features:
- Signals are lagged one day: a signal computed on day t's close is executed
  at day t+1's close. No same-bar execution.
- Transaction costs charged on every unit of turnover, on both legs.
- Returns are computed on a dollar-neutral spread position.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    returns: pd.Series        # daily strategy returns (net of costs)
    gross_returns: pd.Series  # before costs
    positions: pd.Series      # executed position (+1 / 0 / -1 spread units)
    turnover: pd.Series       # daily absolute change in position
    n_trades: int


def backtest_pair(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    leg_y: str,
    leg_x: str,
    cost_bps: float = 5.0,
) -> BacktestResult:
    """Backtest a single pair given target positions from the signal module.

    cost_bps: one-way transaction cost in basis points per leg (5 bps covers
    commissions + spread for liquid US large caps; raise it for stress tests).
    """
    ret_y = prices[leg_y].pct_change()
    ret_x = prices[leg_x].pct_change()

    # Execute yesterday's target position today.
    pos = signals["position"].shift(1).fillna(0.0)
    beta = signals["beta"].shift(1)

    # Dollar-neutral spread return: long 1 unit y, short beta units x,
    # normalized by gross exposure (1 + |beta|) so leverage is constant.
    gross_exposure = 1.0 + beta.abs()
    spread_ret = (ret_y - beta * ret_x) / gross_exposure
    gross = pos * spread_ret

    turnover = pos.diff().abs().fillna(0.0)
    # Cost applies to both legs, scaled by their weights.
    costs = turnover * (cost_bps / 1e4) * ((1.0 + beta.abs()) / gross_exposure).fillna(1.0) * 2

    net = (gross - costs).fillna(0.0)
    n_trades = int((turnover > 0).sum())

    return BacktestResult(
        returns=net,
        gross_returns=gross.fillna(0.0),
        positions=pos,
        turnover=turnover,
        n_trades=n_trades,
    )


def combine_portfolio(results: dict[str, BacktestResult]) -> pd.Series:
    """Equal-weight portfolio across pairs (capital split evenly)."""
    if not results:
        return pd.Series(dtype=float)
    df = pd.DataFrame({name: r.returns for name, r in results.items()})
    return df.mean(axis=1).fillna(0.0)
