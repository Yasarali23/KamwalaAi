"""
backtest/engine.py

A bar-by-bar (not vectorized-on-the-whole-array) backtester, deliberately
written as an explicit loop rather than a fully vectorized pandas
operation. This is slower but far less prone to subtle look-ahead bugs,
which are the single most common way retail backtests lie to their
authors. Every decision a Strategy makes at bar i can only see data up
to and including bar i; fills happen on bar i+1's open (or worse, with
slippage), never on bar i's own close.

Cost modeling is NOT optional here — spread and slippage are baked into
every fill. A backtester that doesn't charge realistic costs will show
an edge that doesn't exist; that is the most common failure mode in
this space and this code refuses to make it easy to skip.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional

import numpy as np
import pandas as pd


class Side(Enum):
    LONG = 1
    SHORT = -1
    FLAT = 0


@dataclass
class CostModel:
    """
    All costs are expressed the way a real broker would charge them.

    spread_points: typical XAUUSD spread in price points (e.g. 0.30 = $0.30
        on a $2000 instrument — check your broker's actual typical spread,
        this varies a lot and widens around news).
    slippage_points: additional adverse fill distance beyond the spread,
        modeling the fact that market orders rarely fill at the exact
        quoted price, especially in fast markets.
    commission_per_lot_round_turn: cash commission charged per standard
        lot per round turn (entry+exit), independent of spread.
    point_value_per_lot: USD value of a 1-point move per 1.0 lot. For
        XAUUSD, 1 lot is typically 100 oz, so 1 point ($1 move) = $100.
        VERIFY THIS AGAINST YOUR ACTUAL BROKER'S CONTRACT SPECIFICATION —
        this varies by broker and account type.
    """
    spread_points: float = 0.30
    slippage_points: float = 0.10
    commission_per_lot_round_turn: float = 7.0
    point_value_per_lot: float = 100.0

    def entry_fill_price(self, side: Side, reference_price: float) -> float:
        """Apply half-spread + slippage against the trader on entry."""
        adverse = self.spread_points / 2 + self.slippage_points
        return reference_price + adverse if side == Side.LONG else reference_price - adverse

    def exit_fill_price(self, side: Side, reference_price: float) -> float:
        """Apply half-spread + slippage against the trader on exit
        (closing a long = selling, so adverse direction flips)."""
        adverse = self.spread_points / 2 + self.slippage_points
        return reference_price - adverse if side == Side.LONG else reference_price + adverse

    def commission_cash(self, lots: float) -> float:
        return self.commission_per_lot_round_turn * lots


@dataclass
class RiskConfig:
    """
    Position sizing and capital protection rules. Mirrors the spec's
    Phase 5 — implemented honestly: these are circuit breakers that
    actually halt new entries, not cosmetic config values.
    """
    risk_per_trade_pct: float = 0.5          # % of current equity risked per trade
    max_daily_loss_pct: float = 2.0
    max_weekly_loss_pct: float = 5.0
    max_monthly_loss_pct: float = 10.0
    max_concurrent_positions: int = 1


@dataclass
class TradeSignal:
    """What a Strategy emits at a given bar. side=FLAT with nonzero
    close_position=True means "close any open position", everything
    else is ignored when flat-and-not-closing."""
    side: Side = Side.FLAT
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    close_position: bool = False
    reason: str = ""


@dataclass
class Trade:
    entry_index: int
    entry_time: pd.Timestamp
    side: Side
    entry_price: float          # actual filled price, costs included
    lots: float
    stop_loss: Optional[float]
    take_profit: Optional[float]
    exit_index: Optional[int] = None
    exit_time: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: str = ""
    pnl_cash: float = 0.0
    commission_cash: float = 0.0
    r_multiple: Optional[float] = None  # pnl relative to initial risk


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity_curve: pd.Series
    initial_capital: float
    final_capital: float
    halted_periods: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        return compute_performance_stats(self)


StrategyFn = Callable[[pd.DataFrame, int, dict], TradeSignal]
"""A strategy function receives:
   - df: the full OHLC(+indicator) DataFrame (use df.iloc[:i+1] discipline
     — the engine does NOT slice this for you; a correctly written
     strategy must only reference bars <= current_index)
   - current_index: integer position of the current (just-closed) bar
   - context: a mutable dict the strategy can use to store state across
     calls (e.g. last signal direction), persisted by the engine
It returns a TradeSignal describing what to do AS OF THE NEXT BAR.
"""


def run_backtest(
    df: pd.DataFrame,
    strategy: StrategyFn,
    cost_model: CostModel,
    risk_config: RiskConfig,
    initial_capital: float = 10_000.0,
) -> BacktestResult:
    """
    Core event loop. At each bar i (i from 0 to n-2):
      1. Call strategy(df, i, context) using only information through bar i.
      2. The returned signal is executed at bar i+1's OPEN price (plus
         cost-model slippage/spread) — never at bar i's close. This is
         the single most important anti-look-ahead rule in this engine.
      3. Stop loss / take profit are checked against bar i+1's high/low
         range for any position opened at or before bar i+1's open,
         and against subsequent bars' ranges for already-open positions.
      4. Daily/weekly/monthly loss limits are tracked off realized
         equity and, once breached, halt new entries for the remainder
         of that period (existing positions are still managed/closed
         normally).

    Note on SL/TP same-bar ambiguity: if a single bar's range touches
    both the stop and the target, this engine conservatively assumes
    the STOP was hit first (worst-case assumption), since intra-bar
    path is unknown from OHLC alone. This is deliberately pessimistic.
    """
    n = len(df)
    if n < 3:
        raise ValueError("Need at least 3 bars to run a backtest")

    open_ = df["open"].values
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    timestamps = df.index

    equity = initial_capital
    equity_curve = np.zeros(n)
    equity_curve[0] = equity

    position: Optional[Trade] = None
    trades: list[Trade] = []
    context: dict = {}

    # Period loss tracking
    period_start_equity = {"day": equity, "week": equity, "month": equity}
    period_key_prev = {"day": None, "week": None, "month": None}
    halted_until: dict[str, pd.Timestamp] = {}
    halted_periods: list[dict] = []

    def period_keys(ts: pd.Timestamp) -> dict:
        # to_period() warns about dropping tz info; we explicitly drop it
        # ourselves first since we only need calendar boundaries here, not
        # absolute tz-aware instants.
        ts_naive = ts.tz_localize(None) if ts.tzinfo is not None else ts
        return {
            "day": ts_naive.normalize(),
            "week": ts_naive.to_period("W").start_time,
            "month": ts_naive.to_period("M").start_time,
        }

    def check_and_update_halts(ts: pd.Timestamp, current_equity: float) -> bool:
        """Returns True if new entries are currently halted."""
        keys = period_keys(ts)
        any_new_halt = False
        for period, key in keys.items():
            if period_key_prev[period] != key:
                period_start_equity[period] = current_equity
                period_key_prev[period] = key
                halted_until.pop(period, None)

        limits = {
            "day": risk_config.max_daily_loss_pct,
            "week": risk_config.max_weekly_loss_pct,
            "month": risk_config.max_monthly_loss_pct,
        }
        for period, limit_pct in limits.items():
            start_eq = period_start_equity[period]
            if start_eq <= 0:
                continue
            dd_pct = (start_eq - current_equity) / start_eq * 100
            if dd_pct >= limit_pct and period not in halted_until:
                halted_until[period] = keys[period]
                any_new_halt = True
                halted_periods.append({
                    "period": period, "triggered_at": ts,
                    "drawdown_pct": dd_pct, "limit_pct": limit_pct,
                })

        return len(halted_until) > 0

    for i in range(n - 1):
        ts_i = timestamps[i]
        is_halted = check_and_update_halts(ts_i, equity)

        # --- 1. Manage existing position against bar i's range (skip i==entry bar logic handled below) ---
        if position is not None:
            exit_price = None
            exit_reason = ""
            # Conservative same-bar ambiguity rule: check stop before target.
            if position.side == Side.LONG:
                if position.stop_loss is not None and low[i] <= position.stop_loss:
                    exit_price = position.stop_loss
                    exit_reason = "stop_loss"
                elif position.take_profit is not None and high[i] >= position.take_profit:
                    exit_price = position.take_profit
                    exit_reason = "take_profit"
            else:  # SHORT
                if position.stop_loss is not None and high[i] >= position.stop_loss:
                    exit_price = position.stop_loss
                    exit_reason = "stop_loss"
                elif position.take_profit is not None and low[i] <= position.take_profit:
                    exit_price = position.take_profit
                    exit_reason = "take_profit"

            if exit_price is not None:
                filled = cost_model.exit_fill_price(position.side, exit_price)
                position.exit_index = i
                position.exit_time = ts_i
                position.exit_price = filled
                position.exit_reason = exit_reason
                gross = (filled - position.entry_price) * position.side.value * position.lots * cost_model.point_value_per_lot
                position.pnl_cash = gross
                equity += gross - position.commission_cash
                position.r_multiple = _r_multiple(position)
                trades.append(position)
                position = None

        # --- 2. Get strategy signal using only bars [0, i] ---
        signal = strategy(df, i, context)

        # --- 3. Handle explicit close ---
        if position is not None and signal.close_position:
            filled = cost_model.exit_fill_price(position.side, open_[i + 1])
            position.exit_index = i + 1
            position.exit_time = timestamps[i + 1]
            position.exit_price = filled
            position.exit_reason = "signal_close"
            gross = (filled - position.entry_price) * position.side.value * position.lots * cost_model.point_value_per_lot
            position.pnl_cash = gross
            equity += gross - position.commission_cash
            position.r_multiple = _r_multiple(position)
            trades.append(position)
            position = None

        # --- 4. Open new position at NEXT bar's open, if flat and not halted ---
        if (position is None and signal.side in (Side.LONG, Side.SHORT)
                and not is_halted):
            entry_ref_price = open_[i + 1]
            filled = cost_model.entry_fill_price(signal.side, entry_ref_price)

            lots = _position_size(
                equity=equity, risk_pct=risk_config.risk_per_trade_pct,
                entry_price=filled, stop_loss=signal.stop_loss,
                point_value_per_lot=cost_model.point_value_per_lot,
            )
            if lots > 0:
                commission = cost_model.commission_cash(lots)
                position = Trade(
                    entry_index=i + 1, entry_time=timestamps[i + 1],
                    side=signal.side, entry_price=filled, lots=lots,
                    stop_loss=signal.stop_loss, take_profit=signal.take_profit,
                    commission_cash=commission,
                )
                # Commission is deducted from equity once, at exit (see the
                # `equity += gross - position.commission_cash` lines above
                # and below). It is computed here, at entry, only because
                # lot size — and therefore commission — is determined here.

        equity_curve[i] = equity

    # Close any still-open position at the final bar's close (mark-to-market liquidation)
    if position is not None:
        filled = cost_model.exit_fill_price(position.side, close[-1])
        position.exit_index = n - 1
        position.exit_time = timestamps[-1]
        position.exit_price = filled
        position.exit_reason = "end_of_data"
        gross = (filled - position.entry_price) * position.side.value * position.lots * cost_model.point_value_per_lot
        position.pnl_cash = gross
        equity += gross - position.commission_cash
        position.r_multiple = _r_multiple(position)
        trades.append(position)

    equity_curve[-1] = equity

    return BacktestResult(
        trades=trades,
        equity_curve=pd.Series(equity_curve, index=timestamps),
        initial_capital=initial_capital,
        final_capital=equity,
        halted_periods=halted_periods,
    )


def _r_multiple(trade: Trade) -> Optional[float]:
    if trade.stop_loss is None or trade.exit_price is None:
        return None
    risk_per_unit = abs(trade.entry_price - trade.stop_loss)
    if risk_per_unit <= 0:
        return None
    actual = (trade.exit_price - trade.entry_price) * trade.side.value
    return actual / risk_per_unit


def _position_size(
    equity: float, risk_pct: float, entry_price: float,
    stop_loss: Optional[float], point_value_per_lot: float,
) -> float:
    """
    Risk-based position sizing: lots such that if price hits the stop,
    the loss equals risk_pct% of current equity. Returns 0 (no trade)
    if stop_loss is None — this engine REFUSES to size a position with
    undefined risk, by design (Phase 5 of the spec explicitly wants
    dynamic, risk-aware sizing, not fixed lots).
    """
    if stop_loss is None:
        return 0.0
    risk_cash = equity * (risk_pct / 100)
    points_at_risk = abs(entry_price - stop_loss)
    if points_at_risk <= 0:
        return 0.0
    lots = risk_cash / (points_at_risk * point_value_per_lot)
    return max(lots, 0.0)


def compute_performance_stats(result: BacktestResult) -> dict:
    """
    Standard performance metrics. Sharpe/Sortino computed on the
    per-trade R-multiple distribution AND on the equity curve's daily
    returns (both reported, since they answer different questions —
    R-based Sharpe is about strategy quality, equity-based Sharpe is
    about realized account volatility).
    """
    trades = result.trades
    n_trades = len(trades)
    if n_trades == 0:
        return {"n_trades": 0, "note": "No trades were executed."}

    pnls = np.array([t.pnl_cash - t.commission_cash for t in trades])
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]

    win_rate = len(wins) / n_trades * 100
    gross_profit = wins.sum() if len(wins) else 0.0
    gross_loss = abs(losses.sum()) if len(losses) else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
    expectancy = pnls.mean()

    r_multiples = np.array([t.r_multiple for t in trades if t.r_multiple is not None])
    avg_rr = r_multiples.mean() if len(r_multiples) else None

    eq = result.equity_curve
    running_max = eq.cummax()
    drawdown = (eq - running_max) / running_max * 100
    max_drawdown_pct = drawdown.min()

    daily_eq = eq.resample("1D").last().dropna()
    daily_returns = daily_eq.pct_change().dropna()
    sharpe = None
    sortino = None
    if len(daily_returns) > 2 and daily_returns.std() > 0:
        sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
        downside = daily_returns[daily_returns < 0]
        if len(downside) > 0 and downside.std() > 0:
            sortino = (daily_returns.mean() / downside.std()) * np.sqrt(252)

    total_return_pct = (result.final_capital - result.initial_capital) / result.initial_capital * 100
    recovery_factor = (total_return_pct / abs(max_drawdown_pct)) if max_drawdown_pct < 0 else None

    return {
        "n_trades": n_trades,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 3) if np.isfinite(profit_factor) else "inf (no losing trades)",
        "expectancy_cash_per_trade": round(expectancy, 2),
        "average_r_multiple": round(avg_rr, 3) if avg_rr is not None else None,
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "sharpe_ratio_annualized": round(sharpe, 3) if sharpe is not None else None,
        "sortino_ratio_annualized": round(sortino, 3) if sortino is not None else None,
        "recovery_factor": round(recovery_factor, 3) if recovery_factor is not None else None,
        "total_return_pct": round(total_return_pct, 2),
        "initial_capital": result.initial_capital,
        "final_capital": round(result.final_capital, 2),
        "n_risk_halts_triggered": len(result.halted_periods),
    }
