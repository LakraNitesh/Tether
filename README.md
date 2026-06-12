# Pairs Trading Research Framework

A statistical arbitrage research pipeline: scan an equity universe for cointegrated pairs, trade the spread with a z-score mean-reversion strategy, and evaluate out-of-sample performance net of transaction costs.

## Methodology

The pipeline is built to avoid the classic backtesting sins:

1. **Train/test split by date.** Pair selection (cointegration scanning) sees only the training window. The test window is touched exactly once, with all parameters fixed in advance.
2. **Multiple comparisons awareness.** Scanning many pairs at p < 0.05 produces false positives by chance. The scanner reports how many tests were run and the expected false-positive count, and supports a Bonferroni-adjusted threshold (`bonferroni=True`). Out-of-sample validation is the real arbiter.
3. **No same-bar execution.** Signals computed on day *t*'s close are executed at day *t+1*'s close.
4. **No test-set parameter estimation.** The hedge ratio is estimated on the training window and held fixed out-of-sample.
5. **Transaction costs on every trade**, both legs (default 5 bps one-way; stress-testable via `--cost-bps`).

### Strategy

- **Universe:** 20 US large caps clustered by sector (cointegration is economically more plausible within sectors).
- **Pair selection:** return-correlation prefilter → Engle-Granger cointegration test (both orderings) → half-life filter (1–60 days) via AR(1) fit on the spread.
- **Signal:** spread = log(Y) − β·log(X); z-score over a 30-day rolling window. Enter at |z| > 2, exit at |z| < 0.5, stop out at |z| > 4 (relationship breakdown).
- **Portfolio:** equal-weight across selected pairs, dollar-neutral within each pair.

## Structure

```
src/data.py        # yfinance loader with caching + synthetic data generators
src/pairs.py       # cointegration scan, hedge ratio, half-life estimation
src/signals.py     # z-score signal with entry/exit/stop logic
src/backtest.py    # vectorized backtest with costs and execution lag
src/metrics.py     # Sharpe, Sortino, drawdown, win rate
run_research.py    # end-to-end research run
tests/             # synthetic-data tests (verify no lookahead, costs, detection)
```

## Usage

```bash
pip install -r requirements.txt

# Verify the pipeline on synthetic data (no internet needed)
python tests/test_pipeline.py
python run_research.py --synthetic

# Run on real data
python run_research.py
python run_research.py --cost-bps 15        # cost stress test
python run_research.py --start 2015-01-01   # longer history
```

Outputs land in `results/`: a performance table (CSV), out-of-sample equity curves with drawdown, and a z-score diagnostic plot for the top pair.

## Testing

The synthetic test suite plants a cointegrated pair (Ornstein-Uhlenbeck spread in log-price space) inside a universe of independent random walks and verifies that:

- the scanner detects the planted pair and recovers its hedge ratio;
- the backtest executes with a one-day lag (no lookahead);
- the strategy is profitable net of costs when mean reversion is real;
- raising costs strictly reduces returns.

## Known limitations / future work

- Engle-Granger is a pairwise test; Johansen would handle multi-asset baskets.
- Static train/test split; a walk-forward (rolling re-selection) harness would be more realistic.
- Cost model is flat bps; no market impact or borrow costs on the short leg.
- Survivorship bias: the universe is today's large caps, which biases results upward.

## Disclaimer

Research/educational project. Not investment advice; past (backtested) performance does not indicate future results.
