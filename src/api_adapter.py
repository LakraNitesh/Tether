"""Adapter between the research engine and the web frontend.

Runs the full pipeline and returns JSON matching the frontend's expected
shape: pairs table, portfolio equity + drawdown series, headline metrics,
and per-pair z-score series with trade markers.

Methodology note: pairs and hedge ratios are selected on the training
window only. The strategy is then simulated over the FULL period so the
equity chart can show in-sample vs out-of-sample either side of the split
line — but all reported headline metrics are computed on the test window
only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import backtest_pair, combine_portfolio
from .data import load_prices, make_synthetic_universe
from .metrics import summary
from .pairs import scan_pairs
from .signals import zscore_signal

MAX_SERIES_POINTS = 500


def _downsample(values: np.ndarray, max_points: int = MAX_SERIES_POINTS):
    """Downsample a series for the chart; returns (values, index_map)."""
    n = len(values)
    if n <= max_points:
        return values, np.arange(n)
    idx = np.linspace(0, n - 1, max_points).astype(int)
    return values[idx], idx


def _extract_trades(positions: pd.Series, returns: pd.Series) -> list[dict]:
    """Entry/exit markers with win flags, from executed positions."""
    trades = []
    pos = positions.values
    entry_i = None
    for i in range(1, len(pos)):
        if pos[i - 1] == 0 and pos[i] != 0:
            entry_i = i
            trades.append({"i": i, "type": "entry"})
        elif pos[i - 1] != 0 and pos[i] == 0 and entry_i is not None:
            pnl = returns.iloc[entry_i : i + 1].sum()
            trades.append({"i": i, "type": "exit", "win": bool(pnl > 0)})
            entry_i = None
    return trades


def run_research_api(
    universe: dict[str, list[str]],
    date_start: str,
    date_end: str,
    cost_bps: float = 5.0,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    train_frac: float = 0.6,
    max_pairs: int = 10,
    synthetic: bool = False,
) -> dict:
    tickers = [t for group in universe.values() for t in group]
    sector_of = {t: sec for sec, group in universe.items() for t in group}

    data_source = "yfinance"
    if synthetic:
        prices = make_synthetic_universe(n_assets=max(len(tickers), 10))
        sector_of = {c: "SYNTHETIC" for c in prices.columns}
        data_source = "synthetic"
    else:
        try:
            prices = load_prices(tickers, date_start, date_end)
            if prices.shape[1] < 2 or prices.shape[0] < 300:
                raise ValueError("insufficient data returned")
        except Exception:
            prices = make_synthetic_universe(n_assets=max(len(tickers), 10))
            sector_of = {c: "SYNTHETIC" for c in prices.columns}
            data_source = "synthetic_fallback"

    split = int(len(prices) * train_frac)
    train = prices.iloc[:split]

    found, n_tests = scan_pairs(train, corr_threshold=0.7)
    found = found[:max_pairs]

    log_train = np.log(train)
    train_rets = log_train.diff().dropna()

    pair_rows, results, zscores = [], {}, {}
    for p in found:
        name = f"{p.leg_y} / {p.leg_x}"
        sig = zscore_signal(
            prices, p.leg_y, p.leg_x,
            hedge_ratio=p.hedge_ratio, entry_z=entry_z, exit_z=exit_z,
        )
        res = backtest_pair(prices, sig, p.leg_y, p.leg_x, cost_bps=cost_bps)
        results[name] = res

        # Z-score diagnostic: test window only, downsampled.
        z_test = sig["zscore"].iloc[split:].fillna(0).values
        pos_test = res.positions.iloc[split:]
        ret_test = res.returns.iloc[split:]
        trades = _extract_trades(pos_test, ret_test)
        z_ds, idx_map = _downsample(z_test)
        remap = {orig: new for new, orig in enumerate(idx_map)}
        trades_ds = []
        for tr in trades:
            # snap each trade to the nearest kept index
            nearest = int(np.argmin(np.abs(idx_map - tr["i"])))
            trades_ds.append({**tr, "i": nearest})
        zscores[name] = {"series": [round(float(v), 3) for v in z_ds],
                         "trades": trades_ds}

        spread = log_train[p.leg_y] - p.hedge_ratio * log_train[p.leg_x]
        svol = float(spread.diff().std() * np.sqrt(252) * 100)
        sec_y, sec_x = sector_of.get(p.leg_y, "?"), sector_of.get(p.leg_x, "?")
        pair_rows.append({
            "name": name,
            "sector": sec_y if sec_y == sec_x else "CROSS-SECTOR",
            "pval": round(float(p.pvalue), 4),
            "hedge": round(float(p.hedge_ratio), 2),
            "hl": round(float(p.half_life), 1),
            "adf": f"{p.tstat:.2f}",
            "corr": f"{train_rets[p.leg_y].corr(train_rets[p.leg_x]):.2f}",
            "svol": f"{svol:.1f}%",
            "trades": int(sum(1 for t in trades if t["type"] == "entry")),
        })

    # Portfolio over the FULL period (chart shows the split); metrics on TEST.
    portfolio = combine_portfolio(results)
    if len(portfolio) == 0:
        portfolio = pd.Series(0.0, index=prices.index)

    equity_full = (1 + portfolio).cumprod()
    dd_full = (1 - equity_full / equity_full.cummax()).values
    eq_ds, idx_map = _downsample(equity_full.values)
    dd_ds = dd_full[idx_map]

    test_ret = portfolio.iloc[split:]
    m = summary(test_ret)
    eq_test = (1 + test_ret).cumprod()

    years = [str(prices.index[0].year),
             str(prices.index[min(split, len(prices) - 1)].year) + " \u00b7 SPLIT",
             str(prices.index[-1].year)]

    return {
        "dataSource": data_source,
        "pairs": pair_rows,
        "equity": [round(float(v), 5) for v in eq_ds],
        "dd": [round(float(v), 5) for v in dd_ds],
        "splitFrac": train_frac,
        "labels": years,
        "metrics": {
            "annual": float(m["annual_return"]),
            "sharpe": float(m["sharpe"]),
            "sortino": float(m["sortino"]),
            "maxDD": float(-m["max_drawdown"]),
            "win": float(m["win_rate_active_days"]),
            "total": float(eq_test.iloc[-1] - 1) if len(eq_test) else 0.0,
        },
        "tested": n_tests,
        "expFP": f"{0.05 * n_tests:.1f}",
        "zscores": zscores,
    }
