"""End-to-end research run.

Usage:
    python run_research.py                    # real data via yfinance
    python run_research.py --synthetic       # synthetic data (no internet)

Methodology (the part interviewers care about):
1. Split data into TRAIN and TEST by date.
2. Select cointegrated pairs using ONLY the training window.
3. Trade those pairs on the test window with parameters fixed in advance.
4. Report net-of-cost performance on the test window only.
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from src.backtest import backtest_pair, combine_portfolio
from src.data import load_prices, make_synthetic_universe
from src.metrics import summary
from src.pairs import scan_pairs
from src.signals import zscore_signal

# A sector-clustered universe: cointegration is more plausible within sectors.
DEFAULT_UNIVERSE = [
    # banks
    "JPM", "BAC", "WFC", "C", "GS", "MS",
    # energy
    "XOM", "CVX", "COP", "SLB",
    # consumer staples
    "KO", "PEP", "PG", "CL", "KMB",
    # semis
    "NVDA", "AMD", "INTC", "TXN", "ADI",
]

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="use synthetic data")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--train-frac", type=float, default=0.6)
    parser.add_argument("--cost-bps", type=float, default=5.0)
    parser.add_argument("--max-pairs", type=int, default=5)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    if args.synthetic:
        prices = make_synthetic_universe()
        print("Using synthetic universe (one planted cointegrated pair).")
    else:
        prices = load_prices(DEFAULT_UNIVERSE, args.start, args.end)
        print(f"Loaded {prices.shape[1]} tickers, {prices.shape[0]} days.")

    split = int(len(prices) * args.train_frac)
    train, test = prices.iloc[:split], prices.iloc[split:]
    print(f"Train: {train.index[0].date()} -> {train.index[-1].date()}")
    print(f"Test:  {test.index[0].date()} -> {test.index[-1].date()}")

    # --- Pair selection on TRAIN only ---
    pairs, n_tests = scan_pairs(train, corr_threshold=0.7)
    print(f"\nRan {n_tests} cointegration tests "
          f"(expect ~{0.05 * n_tests:.1f} false positives at p<0.05).")
    if not pairs:
        print("No pairs passed selection. Try lowering corr_threshold.")
        return

    pairs = pairs[: args.max_pairs]
    for p in pairs:
        print(f"  {p.leg_y}/{p.leg_x}: p={p.pvalue:.4f}, "
              f"beta={p.hedge_ratio:.2f}, half-life={p.half_life:.1f}d")

    # --- Backtest each pair on TEST ---
    results = {}
    for p in pairs:
        sig = zscore_signal(test, p.leg_y, p.leg_x, hedge_ratio=p.hedge_ratio)
        res = backtest_pair(test, sig, p.leg_y, p.leg_x, cost_bps=args.cost_bps)
        results[f"{p.leg_y}/{p.leg_x}"] = res

    portfolio = combine_portfolio(results)

    # --- Report ---
    rows = [summary(r.returns, name) for name, r in results.items()]
    rows.append(summary(portfolio, "PORTFOLIO"))
    report = pd.DataFrame(rows)
    print("\n=== Out-of-sample performance (net of costs) ===")
    print(report.round(3).to_string())
    report.to_csv(os.path.join(OUT_DIR, "performance.csv"))

    # --- Plots ---
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for name, r in results.items():
        axes[0].plot((1 + r.returns).cumprod(), alpha=0.6, label=name)
    axes[0].plot((1 + portfolio).cumprod(), color="black", lw=2, label="Portfolio")
    axes[0].set_title("Out-of-sample equity curves (net of costs)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    equity = (1 + portfolio).cumprod()
    drawdown = equity / equity.cummax() - 1
    axes[1].fill_between(drawdown.index, drawdown, 0, color="crimson", alpha=0.5)
    axes[1].set_title("Portfolio drawdown")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "equity_curves.png"), dpi=150)

    # Spread/z-score diagnostic for the top pair.
    top = pairs[0]
    sig = zscore_signal(test, top.leg_y, top.leg_x, hedge_ratio=top.hedge_ratio)
    fig2, ax = plt.subplots(figsize=(11, 4))
    ax.plot(sig["zscore"], lw=0.8)
    for level, style in [(2, "--"), (-2, "--"), (0.5, ":"), (-0.5, ":")]:
        ax.axhline(level, color="gray", ls=style, lw=0.8)
    ax.set_title(f"Z-score: {top.leg_y}/{top.leg_x} (test window)")
    ax.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(os.path.join(OUT_DIR, "top_pair_zscore.png"), dpi=150)

    print(f"\nSaved results to {OUT_DIR}/")


if __name__ == "__main__":
    main()
