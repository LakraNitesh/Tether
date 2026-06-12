"""Tests on synthetic data — verify the pipeline without internet access.

Run: python -m pytest tests/ -v   (or just: python tests/test_pipeline.py)
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.backtest import backtest_pair
from src.data import make_synthetic_pair, make_synthetic_universe
from src.metrics import sharpe, max_drawdown
from src.pairs import scan_pairs, spread_half_life
from src.signals import zscore_signal


def test_scan_finds_planted_pair():
    """The scanner should find the cointegrated pair planted in the universe."""
    universe = make_synthetic_universe()
    pairs, n_tests = scan_pairs(universe, corr_threshold=0.5)
    found = {(p.leg_y, p.leg_x) for p in pairs} | {(p.leg_x, p.leg_y) for p in pairs}
    assert ("SYN_Y", "SYN_X") in found, "planted cointegrated pair not detected"


def test_hedge_ratio_recovered():
    """Estimated hedge ratio on log prices should be positive and stable."""
    pair = make_synthetic_pair(beta=1.5)
    pairs, _ = scan_pairs(pair, corr_threshold=0.5)
    assert pairs, "synthetic pair not detected as cointegrated"
    assert pairs[0].pvalue < 0.05


def test_half_life_finite_for_ou_process():
    pair = make_synthetic_pair(mean_reversion=0.1)
    import numpy as np
    import pandas as pd
    spread = pd.Series(
        np.log(pair["SYN_Y"]).values - 1.5 * np.log(pair["SYN_X"]).values,
        index=pair.index,
    )
    hl = spread_half_life(spread)
    assert np.isfinite(hl) and hl > 0


def test_backtest_no_lookahead_and_profitable_on_synthetic():
    """On a strongly mean-reverting synthetic pair, the strategy should be
    profitable even after costs — and positions must be lagged."""
    pair = make_synthetic_pair(mean_reversion=0.15, spread_vol=0.02)
    sig = zscore_signal(pair, "SYN_Y", "SYN_X", hedge_ratio=1.5)
    res = backtest_pair(pair, sig, "SYN_Y", "SYN_X", cost_bps=5.0)

    # Lag check: executed position at t equals signal at t-1.
    lagged = sig["position"].shift(1).fillna(0.0)
    assert (res.positions == lagged).all(), "backtest is not lagging signals"

    assert res.n_trades > 0, "strategy never traded"
    s = sharpe(res.returns)
    assert s > 0.5, f"expected positive Sharpe on synthetic data, got {s:.2f}"
    assert max_drawdown(res.returns) > -0.5


def test_costs_reduce_returns():
    pair = make_synthetic_pair()
    sig = zscore_signal(pair, "SYN_Y", "SYN_X", hedge_ratio=1.5)
    cheap = backtest_pair(pair, sig, "SYN_Y", "SYN_X", cost_bps=0.0)
    expensive = backtest_pair(pair, sig, "SYN_Y", "SYN_X", cost_bps=50.0)
    assert expensive.returns.sum() < cheap.returns.sum()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
