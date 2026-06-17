"""
smc/structure.py

Market structure detection: swing highs/lows, Break of Structure (BOS),
Change of Character (CHoCH), and the internal/external structure split.

Definitions used (these vary across SMC educators — pinning down exact
definitions matters more than which convention you pick):

  Swing high: a bar whose high is greater than the high of `left` bars
    before it and `right` bars after it (a local max with confirmation
    on both sides).
  Swing low: symmetric, local min.

  External structure: swing points formed using a larger lookback
    (the "major" trend skeleton).
  Internal structure: swing points formed using a smaller lookback
    (intermediate swings inside the external trend legs).

  BOS (Break of Structure): price closes beyond the most recent swing
    point IN THE DIRECTION of the prevailing trend — confirms trend
    continuation.
  CHoCH (Change of Character): price closes beyond the most recent
    swing point AGAINST the prevailing trend — first signal of a
    possible trend change. The trend direction is then flipped.
  MSS (Market Structure Shift): used here as a synonym for CHoCH on
    the internal structure timeframe — i.e. a CHoCH detected using the
    finer-grained internal swings rather than external ones. Some
    traders separate these further; this is a simplification stated
    explicitly so it's auditable rather than hidden.

All functions take/return pandas Series or DataFrames aligned to the
same index as the input OHLC, so they compose cleanly with the rest of
the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd


class Trend(Enum):
    UP = 1
    DOWN = -1
    UNDEFINED = 0


@dataclass
class SwingPoints:
    swing_high: pd.Series   # price at confirmed swing highs, NaN elsewhere
    swing_low: pd.Series    # price at confirmed swing lows, NaN elsewhere
    is_swing_high: pd.Series  # bool
    is_swing_low: pd.Series   # bool


def find_swing_points(df: pd.DataFrame, left: int = 3, right: int = 3) -> SwingPoints:
    """
    Detect fractal swing highs/lows with symmetric confirmation window.

    A bar at position i is a swing high if df.high[i] is the strict max
    over [i-left, i+right]. Note this means a swing point at bar i is
    only KNOWN/confirmed `right` bars later — this lag is real and the
    backtester must respect it (no look-ahead).

    Args:
        df: OHLC DataFrame.
        left: bars required to the left with lower high/higher low.
        right: bars required to the right (this is the confirmation lag).

    Returns:
        SwingPoints with values aligned to df.index. The swing price is
        stamped at the swing bar's own timestamp, but is only knowable
        as of `right` bars later — see `confirmed_at` logic in usage.
    """
    n = len(df)
    high = df["high"].values
    low = df["low"].values

    is_sh = np.zeros(n, dtype=bool)
    is_sl = np.zeros(n, dtype=bool)

    for i in range(left, n - right):
        window_high = high[i - left:i + right + 1]
        if high[i] == window_high.max() and np.argmax(window_high) == left:
            is_sh[i] = True
        window_low = low[i - left:i + right + 1]
        if low[i] == window_low.min() and np.argmin(window_low) == left:
            is_sl[i] = True

    swing_high = pd.Series(np.where(is_sh, high, np.nan), index=df.index, name="swing_high")
    swing_low = pd.Series(np.where(is_sl, low, np.nan), index=df.index, name="swing_low")

    return SwingPoints(
        swing_high=swing_high,
        swing_low=swing_low,
        is_swing_high=pd.Series(is_sh, index=df.index, name="is_swing_high"),
        is_swing_low=pd.Series(is_sl, index=df.index, name="is_swing_low"),
    )


def confirmation_lag_index(df: pd.DataFrame, right: int) -> pd.Series:
    """
    For each bar, the index position at which a swing point AT that bar
    would actually become confirmed/knowable (i.e. `right` bars later).
    Used by the backtester to enforce no-look-ahead when consuming
    swing/structure signals.
    """
    pos = np.arange(len(df))
    confirmed_pos = np.minimum(pos + right, len(df) - 1)
    return pd.Series(df.index[confirmed_pos], index=df.index, name="confirmed_at")


@dataclass
class StructureEvent:
    index: int
    timestamp: pd.Timestamp
    kind: str           # "BOS" or "CHoCH"
    direction: Trend     # resulting trend direction after this event
    level: float         # the swing level that was broken
    price: float         # close price that broke it


def detect_structure_events(
    df: pd.DataFrame,
    swings: SwingPoints,
    confirmation_right: int,
) -> tuple[pd.DataFrame, list[StructureEvent]]:
    """
    Walk forward through bars, tracking the most recent confirmed swing
    high/low and the prevailing trend, emitting BOS/CHoCH events whenever
    a bar's CLOSE breaks the most recent confirmed opposite-side swing.

    No-look-ahead guarantee: a swing point formed at bar i is only used
    once `confirmation_right` bars have elapsed (i.e. as of bar
    i + confirmation_right), matching how a real-time system would only
    learn about that swing point after the fact.

    Returns:
        (df with appended columns ['trend', 'last_event'],
         list of StructureEvent for inspection/testing)
    """
    n = len(df)
    close = df["close"].values

    last_swing_high = np.nan
    last_swing_high_idx = -1
    last_swing_low = np.nan
    last_swing_low_idx = -1

    trend = Trend.UNDEFINED
    trend_arr = np.zeros(n, dtype=object)
    event_arr: list[str | None] = [None] * n
    events: list[StructureEvent] = []

    sh_vals = swings.is_swing_high.values
    sl_vals = swings.is_swing_low.values

    for i in range(n):
        # A swing point formed at j becomes usable once
        # j + confirmation_right <= i
        usable_j = i - confirmation_right
        if usable_j >= 0:
            if sh_vals[usable_j] and usable_j > last_swing_high_idx:
                last_swing_high = df["high"].values[usable_j]
                last_swing_high_idx = usable_j
            if sl_vals[usable_j] and usable_j > last_swing_low_idx:
                last_swing_low = df["low"].values[usable_j]
                last_swing_low_idx = usable_j

        # Check breaks using ONLY already-usable swing levels
        if not np.isnan(last_swing_high) and close[i] > last_swing_high:
            new_dir = Trend.UP
            kind = "BOS" if trend == Trend.UP else ("CHoCH" if trend == Trend.DOWN else "BOS")
            events.append(StructureEvent(i, df.index[i], kind, new_dir,
                                          last_swing_high, close[i]))
            event_arr[i] = kind
            trend = new_dir
            # consume the level so we don't re-trigger on the same level
            last_swing_high = np.nan

        elif not np.isnan(last_swing_low) and close[i] < last_swing_low:
            new_dir = Trend.DOWN
            kind = "BOS" if trend == Trend.DOWN else ("CHoCH" if trend == Trend.UP else "BOS")
            events.append(StructureEvent(i, df.index[i], kind, new_dir,
                                          last_swing_low, close[i]))
            event_arr[i] = kind
            trend = new_dir
            last_swing_low = np.nan

        trend_arr[i] = trend

    out = df.copy()
    out["trend"] = [t.name for t in trend_arr]
    out["structure_event"] = event_arr
    return out, events


def compute_structure(
    df: pd.DataFrame,
    external_left: int = 8,
    external_right: int = 8,
    internal_left: int = 3,
    internal_right: int = 3,
) -> dict:
    """
    Convenience wrapper computing both external structure (major trend,
    BOS/CHoCH) and internal structure (MSS, finer swings) in one call.

    Returns a dict with keys:
        'external_swings', 'internal_swings',
        'external_df' (has 'trend'/'structure_event' from external view),
        'internal_df' (same, from internal view, used to label MSS),
        'external_events', 'internal_events'
    """
    ext_swings = find_swing_points(df, left=external_left, right=external_right)
    ext_df, ext_events = detect_structure_events(df, ext_swings, external_right)

    int_swings = find_swing_points(df, left=internal_left, right=internal_right)
    int_df, int_events = detect_structure_events(df, int_swings, internal_right)
    # Relabel internal CHoCH as MSS for clarity, since this codebase
    # treats MSS as "CHoCH on the internal structure" (see module docstring).
    int_df["structure_event"] = int_df["structure_event"].replace({"CHoCH": "MSS"})
    for e in int_events:
        if e.kind == "CHoCH":
            e.kind = "MSS"

    return {
        "external_swings": ext_swings,
        "internal_swings": int_swings,
        "external_df": ext_df,
        "internal_df": int_df,
        "external_events": ext_events,
        "internal_events": int_events,
    }
