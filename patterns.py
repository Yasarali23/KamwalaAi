"""
smc/patterns.py

Detects the "Smart Money Concepts" pattern set on top of the structure
module: Fair Value Gaps (and inverse FVGs), Order Blocks (and Breaker
blocks / Mitigation blocks), Liquidity Sweeps / stop hunts, and
Premium/Discount zones.

Every detector here is look-ahead safe: a pattern is only marked
"valid"/"active" using information available as of its own bar or
earlier, and where a pattern requires later confirmation (e.g. an
order block is only meaningful if structure later breaks because of
it), that confirmation is stamped with the bar index at which it
became knowable, not retroactively at the pattern's origin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .structure import StructureEvent, Trend


@dataclass
class FVG:
    index: int
    timestamp: pd.Timestamp
    direction: str       # "bullish" or "bearish"
    top: float
    bottom: float
    filled_at: int | None = None     # bar index where price fully closed the gap
    inverted_at: int | None = None   # bar index where price closed back through it (IFVG)


def detect_fvgs(df: pd.DataFrame) -> list[FVG]:
    """
    A bullish FVG exists at bar i (using the classic 3-candle definition)
    when low[i] > high[i-2] — i.e. a gap between candle i-2's high and
    candle i's low that candle i-1 didn't fill. Bearish is symmetric:
    high[i] < low[i-2].

    Each FVG is then tracked forward to find:
      - filled_at: first later bar whose range fully closes the gap
        (price trades back through the entire top-bottom zone)
      - inverted_at: first later bar whose CLOSE moves through the
        opposite side of the gap from where it formed — this is what
        turns an FVG into an "inverse FVG" (IFVG), i.e. a failed FVG
        that now acts as resistance/support in the opposite direction.
    """
    n = len(df)
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    fvgs: list[FVG] = []

    for i in range(2, n):
        if low[i] > high[i - 2]:
            fvgs.append(FVG(index=i - 1, timestamp=df.index[i - 1],
                             direction="bullish", top=low[i], bottom=high[i - 2]))
        elif high[i] < low[i - 2]:
            fvgs.append(FVG(index=i - 1, timestamp=df.index[i - 1],
                             direction="bearish", top=low[i - 2], bottom=high[i]))

    # Track fill / inversion forward, bar by bar, no look-ahead.
    for gap in fvgs:
        start_scan = gap.index + 2  # the gap is only fully known once bar i exists
        for j in range(start_scan, n):
            if gap.filled_at is None:
                if low[j] <= gap.bottom and high[j] >= gap.top:
                    gap.filled_at = j
            if gap.direction == "bullish" and gap.inverted_at is None:
                if close[j] < gap.bottom:
                    gap.inverted_at = j
            elif gap.direction == "bearish" and gap.inverted_at is None:
                if close[j] > gap.top:
                    gap.inverted_at = j
            if gap.filled_at is not None and gap.inverted_at is not None:
                break

    return fvgs


@dataclass
class OrderBlock:
    index: int
    timestamp: pd.Timestamp
    direction: str        # "bullish" (demand) or "bearish" (supply)
    top: float
    bottom: float
    caused_event_index: int | None = None  # which StructureEvent.index it preceded
    mitigation_events: list[int] = None    # bar indices where price re-entered the zone, in order
    breaker_at: int | None = None          # bar index where price FIRST closed through it (None if never, as of full dataset)

    def __post_init__(self):
        if self.mitigation_events is None:
            self.mitigation_events = []

    def is_mitigated_as_of(self, bar_index: int) -> bool:
        """Point-in-time query: was this OB mitigated using only
        information available up to and including bar_index? This is
        the ONLY safe way for a strategy to check mitigation status —
        never read mitigation_events/breaker_at length/truthiness
        directly without bounding by the current bar, or you will leak
        future information into the signal (this was a real bug found
        and fixed during development of this codebase)."""
        return any(m <= bar_index for m in self.mitigation_events)

    def is_breaker_as_of(self, bar_index: int) -> bool:
        """Point-in-time query: has this OB become a breaker using
        only information available up to and including bar_index?"""
        return self.breaker_at is not None and self.breaker_at <= bar_index


def detect_order_blocks(
    df: pd.DataFrame,
    structure_events: list[StructureEvent],
    lookback: int = 10,
) -> list[OrderBlock]:
    """
    Order block definition used here: the last opposite-direction candle
    before a BOS/CHoCH event. For a bullish break (event.direction == UP),
    scan backward up to `lookback` bars from the event for the most recent
    down-close candle (close < open) — that candle's high/low define the
    bullish order block (demand zone). Symmetric for bearish breaks.

    This is the standard "OB precedes the break that confirms it" logic.

    LOOK-AHEAD SAFETY: each OrderBlock records mitigation_events and
    breaker_at as flat facts about the FULL dataset (for offline
    analysis/plotting), but strategies MUST query mitigation/breaker
    status via is_mitigated_as_of(bar_index) / is_breaker_as_of(bar_index)
    rather than reading mitigation_events or breaker_at directly. An
    earlier version of this function exposed a single boolean
    `is_breaker` computed over the entire future of the dataset, which
    let strategies "know" an order block was doomed to fail before that
    failure had actually happened yet — a genuine look-ahead bug that
    fabricated a fake backtested edge. That field has been removed
    entirely (not just deprecated) to make the bug impossible to
    reintroduce by accident.
    """
    n = len(df)
    open_ = df["open"].values
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    blocks: list[OrderBlock] = []

    for ev in structure_events:
        i = ev.index
        found_idx = None
        if ev.direction == Trend.UP:
            for j in range(i - 1, max(i - 1 - lookback, -1), -1):
                if close[j] < open_[j]:
                    found_idx = j
                    break
            if found_idx is not None:
                blocks.append(OrderBlock(
                    index=found_idx, timestamp=df.index[found_idx], direction="bullish",
                    top=high[found_idx], bottom=low[found_idx], caused_event_index=i,
                ))
        else:
            for j in range(i - 1, max(i - 1 - lookback, -1), -1):
                if close[j] > open_[j]:
                    found_idx = j
                    break
            if found_idx is not None:
                blocks.append(OrderBlock(
                    index=found_idx, timestamp=df.index[found_idx], direction="bearish",
                    top=high[found_idx], bottom=low[found_idx], caused_event_index=i,
                ))

    # Forward-track mitigation (every touch, not just the first) and the
    # FIRST breaker bar. These are recorded as facts about the dataset for
    # later inspection, but — critically — recorded with the bar index
    # at which they occurred, so any consumer can bound its query to
    # "as of bar X" and stay look-ahead safe. See class docstring.
    for ob in blocks:
        for j in range(ob.caused_event_index, n):
            if low[j] <= ob.top and high[j] >= ob.bottom:
                ob.mitigation_events.append(j)
            if ob.breaker_at is None:
                if ob.direction == "bullish" and close[j] < ob.bottom:
                    ob.breaker_at = j
                elif ob.direction == "bearish" and close[j] > ob.top:
                    ob.breaker_at = j

    return blocks


@dataclass
class LiquiditySweep:
    index: int
    timestamp: pd.Timestamp
    direction: str          # "buy_side" (swept a high) or "sell_side" (swept a low)
    swept_level: float
    wick_extreme: float
    reversal_confirmed_at: int | None = None


def detect_liquidity_sweeps(
    df: pd.DataFrame,
    swing_high: pd.Series,
    swing_low: pd.Series,
    confirmation_bars: int = 3,
    reversal_threshold_pct: float = 0.0015,
) -> list[LiquiditySweep]:
    """
    A liquidity sweep / stop hunt: price wicks beyond a prior swing
    high (or low) intrabar — taking out resting stop orders — but
    CLOSES back on the other side of that level within the same bar
    or shortly after, signaling the breakout was a trap rather than
    genuine continuation.

    Detection logic per bar i, for each prior confirmed swing high level L:
      - high[i] > L  (wicked through)
      - close[i] < L  (closed back below — rejection within the bar)
    Symmetric for swing lows with close[i] > L.

    `reversal_confirmed_at` additionally checks that within
    `confirmation_bars` after the sweep, price has actually moved
    `reversal_threshold_pct` away from the swept level in the reversal
    direction — distinguishing a "real" sweep+reversal from a sweep
    that just chops sideways.
    """
    n = len(df)
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    sh_levels = swing_high.dropna()
    sl_levels = swing_low.dropna()

    sweeps: list[LiquiditySweep] = []

    # For each bar, check against the most recent PRIOR confirmed swing
    # levels only (strictly before this bar's index) to avoid look-ahead.
    sh_idx_pos = {df.index.get_loc(t): v for t, v in sh_levels.items()}
    sl_idx_pos = {df.index.get_loc(t): v for t, v in sl_levels.items()}
    sh_positions = sorted(sh_idx_pos.keys())
    sl_positions = sorted(sl_idx_pos.keys())

    for i in range(n):
        prior_sh = [p for p in sh_positions if p < i]
        if prior_sh:
            level = sh_idx_pos[prior_sh[-1]]
            if high[i] > level and close[i] < level:
                sweeps.append(LiquiditySweep(
                    index=i, timestamp=df.index[i], direction="buy_side",
                    swept_level=level, wick_extreme=high[i],
                ))

        prior_sl = [p for p in sl_positions if p < i]
        if prior_sl:
            level = sl_idx_pos[prior_sl[-1]]
            if low[i] < level and close[i] > level:
                sweeps.append(LiquiditySweep(
                    index=i, timestamp=df.index[i], direction="sell_side",
                    swept_level=level, wick_extreme=low[i],
                ))

    # Confirm reversal follow-through.
    for sweep in sweeps:
        end = min(sweep.index + 1 + confirmation_bars, n)
        for j in range(sweep.index + 1, end):
            if sweep.direction == "buy_side":
                if (sweep.swept_level - close[j]) / sweep.swept_level >= reversal_threshold_pct:
                    sweep.reversal_confirmed_at = j
                    break
            else:
                if (close[j] - sweep.swept_level) / sweep.swept_level >= reversal_threshold_pct:
                    sweep.reversal_confirmed_at = j
                    break

    return sweeps


def compute_premium_discount(
    df: pd.DataFrame,
    range_high: pd.Series,
    range_low: pd.Series,
) -> pd.DataFrame:
    """
    Given a rolling/swing-defined range (e.g. most recent confirmed
    external swing high/low, forward-filled), classify each bar's close
    into a zone of the range:
      - premium: top 30% of range (sell zone)
      - equilibrium: middle 40%
      - discount: bottom 30% of range (buy zone)

    range_high/range_low should already be no-look-ahead safe (e.g.
    forward-filled confirmed swing levels) before being passed in here.
    """
    rng = range_high - range_low
    pct = (df["close"] - range_low) / rng.replace(0, np.nan)

    zone = pd.Series("equilibrium", index=df.index)
    zone[pct >= 0.7] = "premium"
    zone[pct <= 0.3] = "discount"
    zone[rng.isna() | (rng <= 0)] = "undefined"

    return pd.DataFrame({
        "range_high": range_high, "range_low": range_low,
        "pct_of_range": pct, "zone": zone,
    })
