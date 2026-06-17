# XAUUSD Quant Engine — Phase 1: Data + SMC Detection + Backtesting

This is the analytical core for a larger XAUUSD trading system. It
contains **no order execution code** — no MT5 connection, no live
trading, no Telegram bot. Its only job is to answer honestly: *does
this Smart Money Concepts logic show any edge on historical data, net
of realistic trading costs?*

Everything else from the original spec (ML scoring, broker execution,
risk halts in live trading, Telegram control, performance dashboards,
Docker/VPS deployment) should be built **on top of** this once that
question has a real, tested answer — not before.

## What's actually in here

```
xauusd_engine/
  data/loader.py            # OHLC schema, yfinance fetch, synthetic data generator, resampling
  smc/structure.py          # swing points, BOS, CHoCH, internal/external structure
  smc/patterns.py           # Fair Value Gaps, Order Blocks, Liquidity Sweeps, Premium/Discount
  backtest/engine.py        # bar-by-bar backtester with realistic spread/slippage/commission
  backtest/example_strategy.py  # reference strategy wiring SMC signals into the backtester
  tests/test_smc_and_backtest.py  # pytest suite, including a look-ahead regression test
  run_tests_standalone.py   # runs the test suite without pytest (for sandboxes with no internet)
```

## A real bug this process found — read this before trusting any numbers

While building this, an early version of `detect_order_blocks()`
computed a static `is_breaker` flag for each order block by scanning
**the entire dataset's future**. A strategy checking "is this order
block still valid" was therefore able to "know" that a block was
doomed to fail thousands of bars before that failure actually
happened — a textbook look-ahead leak.

The symptom: an early backtest of the reference strategy showed a
**100% win rate across every one of 30 independent random seeds**,
including on pure, zero-drift random-walk noise with no real trend at
all. That result should never have been believed, and wasn't — it was
investigated and traced to the bug above.

The fix: `OrderBlock` no longer exposes a single whole-series
`is_breaker` boolean. It now records `breaker_at` (the bar index where
the breaker condition first became true) and exposes
`is_breaker_as_of(bar_index)` / `is_mitigated_as_of(bar_index)`, which
only consider information up to that bar. After the fix, the same
strategy on pure noise produces a realistic ~47% profitable rate
across random seeds (a coin flip net of costs, as it should), and on
data with genuine injected trend regimes it performs well but not
suspiciously perfectly.

This is documented so directly because **the single most common way
backtests lie to people in this space is exactly this kind of bug**,
and the test suite (`test_strategy_has_no_systematic_edge_on_pure_noise`)
exists specifically to catch it if it ever creeps back in.

## Honest limitations, stated plainly

- **No real market data was used.** This sandbox has no internet
  access, so all testing here used a synthetic OHLC generator
  (`generate_synthetic_ohlc`), not real XAUUSD or gold futures
  history. The synthetic generator is useful for proving code
  correctness (does BOS detection fire where it obviously should,
  does the backtester avoid look-ahead) — it is **not** evidence of
  real-world edge.
- **`load_from_yfinance()` is untested in this environment** because
  it requires outbound network access this sandbox doesn't have. Run
  it on your own machine. It defaults to `GC=F` (COMEX gold futures)
  since true free spot XAUUSD data doesn't really exist — futures and
  spot are correlated but not identical (contract rolls, basis,
  different hours), so treat any backtest on `GC=F` as a proxy study.
- **15-trade backtests mean almost nothing statistically.** The
  reference strategy in `example_strategy.py` is intentionally
  simple and not tuned — it exists to prove the pipeline works, not
  as a strategy recommendation. Don't read anything into its specific
  win rate or profit factor on any single run; the seed-sweep results
  in this README are the only numbers worth paying attention to, and
  even those are about a synthetic generator, not real markets.
- **Point values, spreads, and commissions in `CostModel` are
  illustrative placeholders.** Check your actual broker's contract
  specification (lot size, point value, typical spread by session,
  commission schedule) and update `CostModel` accordingly before
  drawing any conclusions from backtest output.

## How to run it

```bash
# From the directory containing xauusd_engine/
python3 xauusd_engine/run_tests_standalone.py      # no internet/pytest required

# Once you have pytest (pip install pytest):
cd xauusd_engine && python3 -m pytest tests/ -v
```

Quick end-to-end example:

```python
from xauusd_engine.data.loader import generate_synthetic_ohlc
from xauusd_engine.backtest.example_strategy import build_smc_signal_strategy
from xauusd_engine.backtest.engine import run_backtest, CostModel, RiskConfig

df = generate_synthetic_ohlc(n_bars=5000, timeframe="H1", seed=42)
strategy = build_smc_signal_strategy(df, rr_target=2.0)
result = run_backtest(df, strategy, CostModel(), RiskConfig(), initial_capital=10_000)
print(result.summary())
```

To use real data on your own machine (with internet):

```python
from xauusd_engine.data.loader import load_from_yfinance

result = load_from_yfinance(symbol="GC=F", period="2y", interval="1h")
df = result.df
print(result.warnings)  # data quality issues, if any
```

## What to do next (in order)

1. **Get real data.** Run `load_from_yfinance` on your own machine, or
   better, export real XAUUSD tick/OHLC history from your MT5
   terminal (Tools -> History Center) for ground-truth spot data.
2. **Re-run the seed-sweep methodology on real data.** Don't trust a
   single backtest run. Split history into multiple non-overlapping
   windows (or walk-forward folds) and check whether performance is
   consistent across them, not just good in aggregate.
3. **Tune `CostModel` to your actual broker.** Pull real spread data
   (average and during news events) and commission schedule.
4. **Only after that:** consider adding ML scoring on top of the SMC
   features (the spec's Phase 4), then execution (Phase 6), then
   live risk controls and Telegram control (Phases 5/8). Each of
   those is a separate, substantial piece of work — happy to build
   them one at a time once this analytical core is validated on real
   data.

## A note on what this isn't

This is software for researching a trading strategy, not financial
advice, and not a guarantee of any kind of return. Past performance
on historical data — synthetic or real — does not predict future
results. Nothing here should be connected to live capital until it
has been validated on real, out-of-sample data with realistic costs
and you understand exactly what risk you're taking on.
