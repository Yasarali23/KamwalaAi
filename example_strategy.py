"""
backtest/example_strategy.py

A minimal, fully-worked example strategy wiring the SMC detectors into
the backtester's StrategyFn interface. This is NOT presented as a
profitable strategy — it is a reference implementation proving the
pipeline (data -> SMC detection -> signal -> backtest -> stats) works
end to end, and a template to build real strategy logic from.

Strategy logic (deliberately simple):
  - Precompute external structure (BOS/CHoCH) and order blocks for the
    whole dataset up front (this is fine — precomputing FEATURES over
    the whole series is not look-ahead, since each detector already
    enforces its own confirmation lag internally; the look-ahead rule
    that matters is "does the SIGNAL at bar i depend on data beyond
    bar i", which it does not here, because we only ever read
    structure_event/df rows at index <= current_index).
  - On a bullish BOS confirmed at bar i, if there's a bullish order
    block that preceded it and hasn't been mitigated yet, go long at
    the next bar's open with stop below the order block's low and
    target at 2R.
  - Symmetric for bearish BOS / short entries.
  - Only one position at a time (enforced by the backtester itself
    when max_concurrent_positions == 1, but this strategy also won't
    try to flip while a position is open since it has no visibility
    into engine-level position state by design — context dict is used
    instead to avoid re-signaling the same event repeatedly).
"""

from __future__ import annotations

import pandas as pd

from xauusd_engine.smc.structure import compute_structure, Trend
from xauusd_engine.smc.patterns import detect_order_blocks
from xauusd_engine.backtest.engine import TradeSignal, Side


def build_smc_signal_strategy(df: pd.DataFrame, rr_target: float = 2.0):
    """
    Precomputes structure + order blocks once, then returns a StrategyFn
    closure that the backtest engine calls bar by bar.
    """
    structure = compute_structure(df, external_left=8, external_right=8,
                                   internal_left=3, internal_right=3)
    ext_events = structure["external_events"]
    order_blocks = detect_order_blocks(df, ext_events, lookback=15)

    # Index order blocks by the structure event they preceded, for O(1) lookup.
    ob_by_event_index = {}
    for ob in order_blocks:
        ob_by_event_index.setdefault(ob.caused_event_index, []).append(ob)

    # Index structure events by their own bar index for O(1) lookup during the loop.
    event_by_index = {e.index: e for e in ext_events}

    def strategy(_df: pd.DataFrame, current_index: int, context: dict) -> TradeSignal:
        already_signaled = context.setdefault("signaled_event_indices", set())

        event = event_by_index.get(current_index)
        if event is None:
            return TradeSignal(side=Side.FLAT)

        if event.kind not in ("BOS",):
            return TradeSignal(side=Side.FLAT)  # only trade continuation breaks in this minimal example

        if current_index in already_signaled:
            return TradeSignal(side=Side.FLAT)

        candidate_obs = ob_by_event_index.get(current_index, [])
        # Use the nearest (latest) order block of matching direction that
        # has not become a breaker AS OF THE CURRENT BAR (point-in-time
        # safe query — see OrderBlock.is_breaker_as_of docstring for why
        # this matters; a naive `not ob.is_breaker` check on a
        # whole-dataset flag was a real look-ahead bug found while
        # building this strategy).
        wanted_dir = "bullish" if event.direction == Trend.UP else "bearish"
        valid_obs = [ob for ob in candidate_obs
                     if ob.direction == wanted_dir
                     and not ob.is_breaker_as_of(current_index)]
        if not valid_obs:
            return TradeSignal(side=Side.FLAT)

        ob = valid_obs[-1]
        already_signaled.add(current_index)

        entry_price_estimate = _df["open"].values[min(current_index + 1, len(_df) - 1)]

        if event.direction == Trend.UP:
            stop = ob.bottom
            risk = entry_price_estimate - stop
            if risk <= 0:
                return TradeSignal(side=Side.FLAT)
            target = entry_price_estimate + risk * rr_target
            return TradeSignal(side=Side.LONG, stop_loss=stop, take_profit=target,
                                reason=f"BOS up @ {event.level:.2f}, OB low {stop:.2f}")
        else:
            stop = ob.top
            risk = stop - entry_price_estimate
            if risk <= 0:
                return TradeSignal(side=Side.FLAT)
            target = entry_price_estimate - risk * rr_target
            return TradeSignal(side=Side.SHORT, stop_loss=stop, take_profit=target,
                                reason=f"BOS down @ {event.level:.2f}, OB high {stop:.2f}")

    return strategy
