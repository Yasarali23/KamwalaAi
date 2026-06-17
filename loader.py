"""
data/loader.py

Responsibilities:
  1. Define the canonical OHLC schema used by every downstream module.
  2. Fetch real historical XAUUSD-proxy data via yfinance (requires internet
     — will NOT work in network-isolated sandboxes, only on your own machine).
  3. Generate synthetic OHLC data with the exact same schema, so the rest
     of the pipeline (SMC detection, backtester) can be built and tested
     deterministically without network access.
  4. Resample to any of the standard timeframes (M1/M5/M15/M30/H1/H4/D1/W1).

IMPORTANT CAVEAT ON DATA SOURCE:
True spot XAUUSD tick/OHLC data is not freely available. yfinance's
closest free proxies are:
  - "GC=F"   COMEX Gold Futures (continuous front-month) — recommended
  - "XAUUSD=X" sometimes available as an FX-style quote, but coverage
    and reliability from Yahoo for this symbol is inconsistent.
Futures and spot XAUUSD are correlated but NOT identical — there is
basis risk (contango/backwardation, contract roll gaps, different
trading hours). For real strategy validation you eventually want
broker-sourced spot tick data (e.g. exported from MT5). Treat any
backtest run on GC=F as a *proxy study*, not ground truth.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Canonical schema every module in this codebase assumes.
OHLC_COLUMNS = ["open", "high", "low", "close", "volume"]

VALID_TIMEFRAMES = {
    "M1": "1min",
    "M5": "5min",
    "M15": "15min",
    "M30": "30min",
    "H1": "1h",
    "H4": "4h",
    "D1": "1D",
    "W1": "1W",
}


@dataclass
class DataLoadResult:
    df: pd.DataFrame
    source: str
    symbol: str
    timeframe: str
    warnings: list[str]


def _validate_ohlc(df: pd.DataFrame) -> list[str]:
    """Sanity-check OHLC integrity. Returns a list of warning strings
    (empty list = clean). Never silently fixes data — surfaces problems."""
    warnings: list[str] = []

    missing_cols = [c for c in OHLC_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if df.index.duplicated().any():
        n = int(df.index.duplicated().sum())
        warnings.append(f"{n} duplicate timestamps found in index")

    if not df.index.is_monotonic_increasing:
        warnings.append("Index is not sorted ascending — will be sorted")

    bad_high = df["high"] < df[["open", "close", "low"]].max(axis=1)
    if bad_high.any():
        warnings.append(f"{int(bad_high.sum())} bars where high < max(open,close,low)")

    bad_low = df["low"] > df[["open", "close", "high"]].min(axis=1)
    if bad_low.any():
        warnings.append(f"{int(bad_low.sum())} bars where low > min(open,close,high)")

    n_nan = int(df[OHLC_COLUMNS].isna().any(axis=1).sum())
    if n_nan:
        warnings.append(f"{n_nan} bars contain NaN values")

    n_zero_range = int((df["high"] == df["low"]).sum())
    if n_zero_range:
        warnings.append(f"{n_zero_range} bars have zero range (high == low)")

    return warnings


def load_from_yfinance(
    symbol: str = "GC=F",
    period: str = "2y",
    interval: str = "1h",
) -> DataLoadResult:
    """
    Fetch historical OHLC data via yfinance.

    REQUIRES INTERNET ACCESS — will raise ImportError/ConnectionError in
    network-isolated environments. Run this on your own machine.

    Args:
        symbol: yfinance ticker. "GC=F" (COMEX gold futures) is the
            recommended free proxy for XAUUSD. "XAUUSD=X" can be tried
            but is less reliably available.
        period: yfinance period string, e.g. "60d", "2y", "max".
            Note: intraday intervals (1m/5m/15m) are limited by Yahoo
            to short lookback windows (1m: ~7 days, others: ~60 days).
        interval: yfinance interval string, e.g. "1h", "1d".

    Returns:
        DataLoadResult with a clean OHLCV DataFrame indexed by UTC timestamp.
    """
    try:
        import yfinance as yf
    except ImportError as e:
        raise ImportError(
            "yfinance is not installed or not reachable in this environment. "
            "Run `pip install yfinance` on a machine with internet access. "
            "This sandbox has no network egress, so this function cannot "
            "be executed here — use generate_synthetic_ohlc() instead for "
            "local development and testing."
        ) from e

    raw = yf.download(
        symbol, period=period, interval=interval,
        auto_adjust=False, progress=False, multi_level_index=False,
    )
    if raw.empty:
        raise ValueError(
            f"yfinance returned no data for symbol={symbol!r}, "
            f"period={period!r}, interval={interval!r}. Check the symbol "
            f"and that period/interval are compatible with Yahoo's limits."
        )

    raw = raw.rename(columns=str.lower)
    df = raw[OHLC_COLUMNS].copy()
    df.index.name = "timestamp"

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    df = df.sort_index()
    warnings = _validate_ohlc(df)
    for w in warnings:
        logger.warning(w)

    return DataLoadResult(df=df, source="yfinance", symbol=symbol,
                           timeframe=interval, warnings=warnings)


def generate_synthetic_ohlc(
    n_bars: int = 5000,
    start: str = "2024-01-01",
    timeframe: str = "H1",
    start_price: float = 2000.0,
    annual_vol: float = 0.14,
    seed: Optional[int] = 42,
    inject_trend_regimes: bool = True,
) -> pd.DataFrame:
    """
    Generate a synthetic OHLCV series matching the schema of real XAUUSD
    data closely enough to develop and unit-test SMC detection and the
    backtester without network access.

    This is NOT a substitute for real data when judging actual strategy
    edge — it is a geometric-Brownian-motion-based series with injected
    trend/range regimes, useful only for verifying that code runs
    correctly and behaves sensibly (e.g. "does BOS detection fire on an
    obvious engineered breakout").

    Args:
        n_bars: number of bars to generate.
        start: ISO date string for the first bar.
        timeframe: one of VALID_TIMEFRAMES keys, controls bar spacing.
        start_price: initial price level.
        annual_vol: annualized volatility used to scale per-bar noise.
        seed: RNG seed for reproducibility (None = nondeterministic).
        inject_trend_regimes: if True, alternates trend/range/trend
            blocks so structure-shift logic has real shifts to find.
    """
    rng = np.random.default_rng(seed)
    freq = VALID_TIMEFRAMES[timeframe]

    bars_per_year = {
        "M1": 365 * 24 * 60, "M5": 365 * 24 * 12, "M15": 365 * 24 * 4,
        "M30": 365 * 24 * 2, "H1": 365 * 24, "H4": 365 * 6,
        "D1": 365, "W1": 52,
    }[timeframe]
    per_bar_vol = annual_vol / np.sqrt(bars_per_year)

    index = pd.date_range(start=start, periods=n_bars, freq=freq, tz="UTC")

    if inject_trend_regimes:
        # Build a regime schedule: alternating drift blocks so the
        # series has genuine swing highs/lows and structure breaks,
        # not just pure noise.
        #
        # IMPORTANT: with only a handful of independently-drawn blocks,
        # a 50/50 up/down choice can land mostly on one side by chance
        # (same as 15 coin flips landing 11-heads) and produce a series
        # with strong net directional drift purely by luck. A strategy
        # backtested on such a series will look like it has an edge
        # when it has merely ridden one random walk in one direction.
        # To prevent this test-harness artifact from being mistaken for
        # a real finding, block directions are drawn in MATCHED PAIRS
        # (one up block, one down block of the same length, in random
        # order) so net drift across the full series is ~0 by
        # construction, while still containing genuine trend legs,
        # pullbacks, and range chop within it.
        drift = np.zeros(n_bars)
        i = 0
        rng_blocks = []
        while sum(b[1] for b in rng_blocks) < n_bars:
            block_len = max(20, int(rng.normal(loc=n_bars * 0.06, scale=n_bars * 0.02)))
            mu = abs(rng.normal(loc=0.00025, scale=0.00005))
            is_range = rng.random() < 0.25
            if is_range:
                rng_blocks.append((0.0, block_len))
            else:
                pair_order = [mu, -mu] if rng.random() < 0.5 else [-mu, mu]
                rng_blocks.append((pair_order[0], block_len))
                rng_blocks.append((pair_order[1], block_len))
        rng.shuffle(rng_blocks)
        for mu, block_len in rng_blocks:
            block_len = min(block_len, n_bars - i)
            if block_len <= 0:
                break
            drift[i:i + block_len] = mu
            i += block_len
    else:
        drift = np.zeros(n_bars)

    noise = rng.normal(loc=0.0, scale=per_bar_vol, size=n_bars)
    log_returns = drift + noise
    close = start_price * np.exp(np.cumsum(log_returns))

    # Build open/high/low around the close path with a small intrabar
    # range so wicks exist (needed for realistic FVG / sweep detection).
    open_ = np.empty(n_bars)
    open_[0] = start_price
    open_[1:] = close[:-1]

    intrabar_range = np.abs(rng.normal(loc=per_bar_vol * 1.8, scale=per_bar_vol * 0.6,
                                        size=n_bars)) * close
    high = np.maximum(open_, close) + intrabar_range * rng.uniform(0.1, 0.6, n_bars)
    low = np.minimum(open_, close) - intrabar_range * rng.uniform(0.1, 0.6, n_bars)

    volume = rng.lognormal(mean=8.0, sigma=0.5, size=n_bars)

    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )
    df.index.name = "timestamp"

    warnings = _validate_ohlc(df)
    if warnings:
        logger.warning("Synthetic data generator produced warnings: %s", warnings)

    return df


def resample_ohlc(df: pd.DataFrame, target_timeframe: str) -> pd.DataFrame:
    """Resample an OHLCV DataFrame to a higher timeframe.
    Source data must be at a finer granularity than the target."""
    if target_timeframe not in VALID_TIMEFRAMES:
        raise ValueError(f"Unknown timeframe {target_timeframe!r}. "
                          f"Valid: {list(VALID_TIMEFRAMES)}")
    rule = VALID_TIMEFRAMES[target_timeframe]
    out = df.resample(rule, label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna(subset=["open", "high", "low", "close"])
    return out
