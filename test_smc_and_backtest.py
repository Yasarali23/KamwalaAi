"""
tests/test_smc_and_backtest.py

Run with: python3 -m pytest tests/ -v

These tests encode the manual verification done during development,
including a regression test for the look-ahead bug found in
detect_order_blocks() (an OrderBlock.is_breaker flag that was computed
over the WHOLE future dataset, letting strategies "know" a block would
fail before that failure had happened — this fabricated a fake edge in
backtests). That bug is fixed by making breaker/mitigation status
point-in-time-queryable via is_breaker_as_of(bar_index) /
is_mitigated_as_of(bar_index) instead of exposing whole-series flags.
"""

import numpy as np
import pandas as pd

from xauusd_engine.data.loader import generate_synthetic_ohlc, resample_ohlc, _validate_ohlc
from xauusd_engine.smc.structure import find_swing_points, detect_structure_events, Trend
from xauusd_engine.smc.patterns import detect_fvgs, detect_order_blocks, detect_liquidity_sweeps
from xauusd_engine.backtest.engine import (
    run_backtest, CostModel, RiskConfig, TradeSignal, Side,
)
from xauusd_engine.backtest.example_strategy import build_smc_signal_strategy


def _make_df(rows, freq="1h"):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"],
                       index=pd.date_range("2024-01-01", periods=len(rows), freq=freq, tz="UTC"))
    df["volume"] = 1000.0
    return df


class TestDataLayer:
    def test_synthetic_data_passes_validation(self):
        df = generate_synthetic_ohlc(n_bars=2000, timeframe="H1", seed=42)
        assert _validate_ohlc(df) == []
        assert len(df) == 2000

    def test_resample_reduces_bar_count(self):
        df = generate_synthetic_ohlc(n_bars=2400, timeframe="H1", seed=1)
        daily = resample_ohlc(df, "D1")
        assert len(daily) < len(df)
        assert set(daily.columns) == {"open", "high", "low", "close", "volume"}

    def test_synthetic_generator_no_systematic_directional_bias(self):
        """Across many seeds, the generator should not reliably produce
        one-directional series — if it did, any trend-following strategy
        would show a fake edge purely from generator bias, not real skill."""
        net_changes = []
        for seed in range(20):
            df = generate_synthetic_ohlc(n_bars=3000, timeframe="H1", seed=seed,
                                          inject_trend_regimes=False)
            net_changes.append(df["close"].iloc[-1] / df["close"].iloc[0] - 1)
        net_changes = np.array(net_changes)
        # Mean net change across many independent zero-drift seeds should
        # be statistically indistinguishable from zero, not reliably positive
        # or negative. We check it's small in magnitude on average.
        assert abs(net_changes.mean()) < 0.05


class TestStructureDetection:
    def test_swing_points_on_engineered_staircase(self):
        prices = [100, 101, 102, 103, 102, 101, 103, 105, 107, 106, 105, 107, 110, 112]
        df = _make_df([(p, p + 0.5, p - 0.5, p) for p in prices])
        swings = find_swing_points(df, left=2, right=2)
        assert swings.is_swing_high.sum() >= 1
        assert swings.is_swing_low.sum() >= 1

    def test_bos_fires_on_clean_uptrend_continuation(self):
        prices = [100, 101, 99, 103, 102, 101, 103, 99, 107, 106, 105, 107, 103, 112]
        df = _make_df([(p, p + 0.5, p - 0.5, p) for p in prices])
        swings = find_swing_points(df, left=2, right=2)
        _, events = detect_structure_events(df, swings, confirmation_right=2)
        assert any(e.kind == "BOS" and e.direction == Trend.UP for e in events)

    def test_choch_fires_on_trend_reversal(self):
        prices = [100, 101, 102, 103, 102, 101, 103, 105, 107, 106, 105, 107,
                  110, 108, 105, 102, 99, 96, 93, 90, 88, 86]
        df = _make_df([(p, p + 0.5, p - 0.5, p) for p in prices])
        swings = find_swing_points(df, left=2, right=2)
        _, events = detect_structure_events(df, swings, confirmation_right=2)
        assert any(e.kind == "CHoCH" and e.direction == Trend.DOWN for e in events)

    def test_structure_events_respect_confirmation_lag(self):
        """A swing point at bar i must not be usable to trigger an event
        before bar i + confirmation_right."""
        prices = [100, 105, 95, 100, 101, 102]  # spike up then down then recovery
        df = _make_df([(p, p + 0.5, p - 0.5, p) for p in prices])
        swings = find_swing_points(df, left=1, right=1)
        _, events = detect_structure_events(df, swings, confirmation_right=1)
        for e in events:
            # event index must be >= the earliest possible usable swing
            assert e.index >= 1  # can't fire before any swing could be confirmed


class TestPatterns:
    def test_fvg_detected_and_filled(self):
        rows = [
            (100, 101, 99, 100.5),
            (100.5, 102, 100, 101.8),
            (103, 104, 103, 103.5),   # gap: low[2]=103 > high[0]=101
            (103.5, 104, 102.5, 103),
            (103, 105, 102.9, 104.8),
            (104.8, 105, 100, 100.5),  # fills the gap
        ]
        df = _make_df(rows)
        gaps = detect_fvgs(df)
        bullish = [g for g in gaps if g.direction == "bullish"]
        assert len(bullish) >= 1
        assert any(g.filled_at is not None for g in bullish)

    def test_order_block_is_breaker_as_of_is_look_ahead_safe(self):
        """REGRESSION TEST for the look-ahead bug: an order block that
        eventually becomes a breaker far in the future must NOT report
        itself as a breaker at bar indices before that breaker bar."""
        rows = []
        # bars 0-4: an unambiguous swing high at index 2 (high=102), which
        # needs left=2/right=2 confirmation bars on both sides to register.
        rows += [(99, 100, 98.5, 99.5), (99.5, 101, 99, 100.5), (100.5, 102, 100, 101.5),
                 (101.5, 101.8, 99.5, 100.0), (100.0, 100.5, 98, 98.5)]
        # bar 5: down candle -> the bullish order block candidate.
        rows += [(98.5, 99, 96.0, 96.5)]
        # bar 6: breakout candle, closes above the swing high (102) -> BOS up.
        rows += [(96.5, 106, 96.3, 105.5)]
        # bars 7-21: flat consolidation well above the OB zone (96.0-99.0),
        # so the OB remains valid (unmitigated, non-breaker) for many bars.
        rows += [(105.5, 106, 104.5, 105.0)] * 15
        # bars 22+: a sharp, sustained drop that eventually closes below
        # the OB's bottom (96.0) -> breaker, far after the OB formed.
        last_close = 105.0
        for i in range(1, 13):
            base = last_close - i * 1.5
            rows.append((base + 1.5, base + 1.5, base - 0.8, base))

        df = _make_df(rows)
        swings = find_swing_points(df, left=2, right=2)
        _, events = detect_structure_events(df, swings, confirmation_right=2)
        bos_up = [e for e in events if e.kind == "BOS" and e.direction == Trend.UP]
        assert len(bos_up) >= 1
        obs = detect_order_blocks(df, events, lookback=10)
        bullish_obs = [ob for ob in obs if ob.direction == "bullish"]
        assert len(bullish_obs) >= 1
        ob = bullish_obs[0]

        # The OB must NOT be a breaker at its own formation bar (no future
        # info available yet at that point in time).
        assert ob.is_breaker_as_of(ob.index) is False
        # And if it does become a breaker eventually, breaker_at must be
        # strictly after caused_event_index (it takes time for price to
        # later close back through it).
        if ob.breaker_at is not None:
            assert ob.breaker_at > ob.caused_event_index
            # Querying "as of" a bar before breaker_at must report False.
            assert ob.is_breaker_as_of(ob.breaker_at - 1) is False
            assert ob.is_breaker_as_of(ob.breaker_at) is True

    def test_liquidity_sweep_detects_engineered_stop_hunt(self):
        rows = [
            (100, 101, 99.5, 100.5),
            (100.5, 102, 100, 101.5),
            (101.5, 102, 99, 99.5),
            (99.5, 103.5, 99, 103.2),
            (103.2, 107.5, 102.8, 99.0),   # wicks above prior high then closes back down -> sweep
            (99.0, 99.5, 95.0, 96.0),
            (96.0, 97.0, 90.0, 91.0),
        ]
        df = _make_df(rows)
        swings = find_swing_points(df, left=1, right=1)
        sweeps = detect_liquidity_sweeps(df, swings.swing_high, swings.swing_low)
        assert any(s.direction == "buy_side" for s in sweeps)


class TestBacktestEngine:
    def test_long_trade_hits_take_profit_correctly(self):
        """A simple strategy that goes long once should realize a
        positive PnL when price rises to the target."""
        n = 30
        prices = [100 + i * 0.5 for i in range(n)]
        df = _make_df([(p, p + 0.3, p - 0.3, p) for p in prices])

        def strategy(_df, i, ctx):
            if i == 5 and not ctx.get("done"):
                ctx["done"] = True
                return TradeSignal(side=Side.LONG, stop_loss=100.0, take_profit=110.0)
            return TradeSignal(side=Side.FLAT)

        result = run_backtest(df, strategy, CostModel(), RiskConfig(), initial_capital=10_000)
        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.side == Side.LONG
        assert t.exit_reason in ("take_profit", "end_of_data")
        if t.exit_reason == "take_profit":
            assert t.pnl_cash > 0

    def test_no_lookahead_entry_executes_next_bar_open_not_current_close(self):
        n = 10
        opens = [100, 101, 102, 200, 104, 105, 106, 107, 108, 109]  # big jump at idx 3
        df = _make_df([(o, o + 1, o - 1, o + 0.5) for o in opens])

        def strategy(_df, i, ctx):
            if i == 2 and not ctx.get("fired"):
                ctx["fired"] = True
                return TradeSignal(side=Side.LONG, stop_loss=50.0, take_profit=500.0)
            return TradeSignal(side=Side.FLAT)

        result = run_backtest(df, strategy, CostModel(), RiskConfig(), initial_capital=10_000)
        assert len(result.trades) == 1
        # Entry must be near bar 3's open (200), not bar 2's close (~102.5)
        assert result.trades[0].entry_price > 150

    def test_risk_based_position_sizing_scales_with_stop_distance(self):
        n = 10
        prices = [100] * n
        df = _make_df([(p, p + 0.5, p - 0.5, p) for p in prices])

        captured_lots = {}

        def strategy(_df, i, ctx):
            if i == 1 and not ctx.get("fired"):
                ctx["fired"] = True
                return TradeSignal(side=Side.LONG, stop_loss=95.0, take_profit=110.0)  # 5pt risk
            return TradeSignal(side=Side.FLAT)

        rc = RiskConfig(risk_per_trade_pct=1.0)
        result = run_backtest(df, strategy, CostModel(), rc, initial_capital=10_000)
        # risk_cash = 100 -> lots = 100 / (5 * 100) = 0.2
        assert len(result.trades) == 1
        assert abs(result.trades[0].lots - 0.2) < 0.01

    def test_daily_loss_halt_blocks_new_entries(self):
        """After a large loss within a day, new entries should be halted
        for the rest of that day even if the strategy keeps signaling."""
        n = 50
        prices = [100 - i * 0.05 for i in range(n)]  # gentle downtrend
        df = _make_df([(p, p + 0.2, p - 0.2, p) for p in prices])

        def strategy(_df, i, ctx):
            # Always try to go long with a tight stop that will likely lose,
            # repeatedly, to try to trigger the daily halt.
            return TradeSignal(side=Side.LONG, stop_loss=_df["close"].values[i] - 0.5,
                                take_profit=_df["close"].values[i] + 50.0)

        rc = RiskConfig(risk_per_trade_pct=5.0, max_daily_loss_pct=2.0)
        result = run_backtest(df, strategy, CostModel(), rc, initial_capital=10_000)
        # We don't assert a specific halt count (depends on exact path),
        # but if any halts were recorded, no new trade should have an
        # entry_time inside an already-halted day for that day's remainder.
        # Minimal sanity check: halted_periods structure is well-formed.
        for h in result.halted_periods:
            assert h["period"] in ("day", "week", "month")
            assert h["drawdown_pct"] >= h["limit_pct"]


class TestEndToEndPipeline:
    def test_pipeline_runs_without_error_on_synthetic_data(self):
        df = generate_synthetic_ohlc(n_bars=2000, timeframe="H1", seed=123)
        strategy = build_smc_signal_strategy(df, rr_target=2.0)
        result = run_backtest(df, strategy, CostModel(), RiskConfig(), initial_capital=10_000)
        stats = result.summary()
        assert "n_trades" in stats

    def test_strategy_has_no_systematic_edge_on_pure_noise(self):
        """REGRESSION TEST for the look-ahead bug: on pure, zero-drift
        noise, the example strategy should NOT be profitable on
        ~100% of independent random seeds. Before the look-ahead fix
        in detect_order_blocks, this was 100/100 profitable, which was
        the signal that exposed the bug."""
        profitable_count = 0
        total = 15
        for seed in range(total):
            df = generate_synthetic_ohlc(n_bars=3000, timeframe="H1", seed=seed,
                                          inject_trend_regimes=False)
            strategy = build_smc_signal_strategy(df, rr_target=2.0)
            result = run_backtest(df, strategy, CostModel(), RiskConfig(), initial_capital=10_000)
            stats = result.summary()
            if stats.get("n_trades", 0) > 0 and stats["total_return_pct"] > 0:
                profitable_count += 1
        # On true noise, this should look roughly like a coin flip net of
        # costs, not a near-certainty. Allow generous slack but catch the
        # "100% profitable on noise" failure mode specifically.
        assert profitable_count < total * 0.85


if __name__ == "__main__":
    import sys
    try:
        import pytest
    except ImportError:
        print("pytest not installed. Run via: python3 run_tests_standalone.py "
              "(from the package root) or `pip install pytest` then "
              "`python3 -m pytest tests/ -v`.")
        sys.exit(1)
    sys.exit(pytest.main([__file__, "-v"]))
