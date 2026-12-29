#!/usr/bin/env python3
"""QuantForge - a zero-dependency, deterministic backtesting toolkit.

Clean-room reimplementation using only the Python standard library.
Mechanisms studied (concepts only, NO code copied) from popular
open-source quant projects, then re-derived here in original code:
  - backtesting.py (AGPL-3.0): strategy-as-signal, next-open fills,
    parameter optimizer / grid sweep.
  - vectorbt (Apache-2.0 + Commons Clause): vectorised parameter
    sweeps, portfolio-of-weights thinking, walk-forward honesty.
  - bt (MIT): target-weight rebalancing, inverse-volatility
    (risk-parity style) allocation across assets.
  - vn.py (MIT): event-driven fill discipline (signal -> next bar).
  - Microsoft Qlib (MIT): train/test separation, benchmark-relative
    excess return, model/strategy selection-bias awareness.
Our own additions on top: buy&hold benchmark in every report,
cost-sensitivity break-evens, parameter-neighbourhood stability
scoring, volatility-targeted and ensemble fractional weights.
See README.md for licences and differences.

Scope: backtesting ONLY. No live trading, no broker API, no real money.
Synthetic data produced here is NOT real market data and any return
computed on it is meaningless as an investment claim. Real-data
backtests are historical simulations, not investment advice, and past
performance does not predict future results.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from itertools import product
from pathlib import Path

TRADING_DAYS = 252
DISCLAIMER = (
    "SYNTHETIC DATA - not real market data. Returns on synthetic data are "
    "meaningless. This is a backtesting tool only: no live trading, no "
    "broker connection, not investment advice."
)
REAL_DATA_DISCLAIMER = (
    "REAL historical data (source and date range stated in the report). "
    "Backtest only: no live trading, no broker connection, no real money, "
    "not investment advice. Past performance does not predict future "
    "results; fills ignore taxes, halts, partial fills and market impact."
)
DEFAULT_PARAMS = {
    "sma_crossover": {"fast": 10, "slow": 50},
    "rsi_mean_reversion": {"period": 14, "oversold": 30.0, "overbought": 55.0},
    "momentum": {"lookback": 60},
}
DEFAULT_GRIDS = {
    "sma_crossover": {"fast": [5, 10, 20, 30], "slow": [30, 50, 100, 200]},
    "rsi_mean_reversion": {"period": [7, 14, 21],
                           "oversold": [20.0, 30.0, 40.0],
                           "overbought": [55.0, 65.0, 75.0]},
    "momentum": {"lookback": [20, 60, 120, 252]},
}


# ---------------------------------------------------------------- data
@dataclass(frozen=True)
class Bar:
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


def load_csv(path: str | Path) -> list[Bar]:
    """Load OHLC(V) CSV. Header must contain date,open,high,low,close
    (case-insensitive); volume is optional. Rows must be chronological."""
    bars: list[Bar] = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header row")
        cols = {name.strip().lower(): name for name in reader.fieldnames}
        for required in ("date", "open", "high", "low", "close"):
            if required not in cols:
                raise ValueError(f"CSV missing required column: {required}")
        for row in reader:
            bars.append(Bar(
                date=str(row[cols["date"]]).strip(),
                open=float(row[cols["open"]]),
                high=float(row[cols["high"]]),
                low=float(row[cols["low"]]),
                close=float(row[cols["close"]]),
                volume=float(row[cols["volume"]]) if "volume" in cols and row[cols["volume"]] else 0.0,
            ))
    if not bars:
        raise ValueError("CSV contains no data rows")
    for b in bars:
        if b.high < max(b.open, b.close) or b.low > min(b.open, b.close) or b.low <= 0:
            raise ValueError(f"Invalid OHLC bar on {b.date}: {b}")
    for prev, cur in zip(bars, bars[1:]):
        if cur.date <= prev.date:
            raise ValueError(f"Bars not strictly chronological: {prev.date} -> {cur.date}")
    return bars


def filter_bars(bars: list[Bar], start: str | None = None,
                end: str | None = None) -> list[Bar]:
    """Inclusive ISO-date slice, e.g. filter_bars(bars, '2015-01-01')."""
    out = [b for b in bars
           if (start is None or b.date >= start) and (end is None or b.date <= end)]
    if len(out) < 2:
        raise ValueError("date filter leaves fewer than 2 bars")
    return out


def synthetic_bars(n: int = 750, seed: int = 42, start_price: float = 100.0) -> list[Bar]:
    """Deterministic synthetic OHLC series (seeded regime-switching walk).

    WARNING: fabricated data for software testing only - NOT real行情,
    NOT a model of any real asset. Same seed always gives same bars.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    rng = random.Random(seed)
    bars: list[Bar] = []
    price = start_price
    day = date(2021, 1, 4)  # a Monday; synthetic calendar, weekends skipped
    drift, vol = 0.0004, 0.012
    for i in range(n):
        if i and i % 125 == 0:  # regime shift every ~half year
            drift = rng.choice([-0.0006, 0.0, 0.0004, 0.0009])
            vol = rng.choice([0.008, 0.012, 0.02])
        open_ = price
        ret = rng.gauss(drift, vol)
        close = max(0.01, open_ * (1.0 + ret))
        high = max(open_, close) * (1.0 + abs(rng.gauss(0, vol / 3)))
        low = min(open_, close) * (1.0 - abs(rng.gauss(0, vol / 3)))
        bars.append(Bar(day.isoformat(), round(open_, 4), round(high, 4),
                        round(low, 4), round(close, 4),
                        float(rng.randint(100_000, 5_000_000))))
        price = close
        day += timedelta(days=1)
        while day.weekday() >= 5:
            day += timedelta(days=1)
    return bars


# ------------------------------------------------------------ indicators
def sma(values: list[float], period: int) -> list[float | None]:
    if period < 1:
        raise ValueError("period must be >= 1")
    out: list[float | None] = [None] * len(values)
    window = 0.0
    for i, v in enumerate(values):
        window += v
        if i >= period:
            window -= values[i - period]
        if i >= period - 1:
            out[i] = window / period
    return out


def rsi(closes: list[float], period: int = 14) -> list[float | None]:
    """Wilder-smoothed RSI in [0, 100]; None during warm-up."""
    if period < 2:
        raise ValueError("period must be >= 2")
    out: list[float | None] = [None] * len(closes)
    if len(closes) <= period:
        return out
    gains = losses = 0.0
    for i in range(1, period + 1):
        diff = closes[i] - closes[i - 1]
        gains += max(diff, 0.0)
        losses += max(-diff, 0.0)
    avg_gain, avg_loss = gains / period, losses / period
    out[period] = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    for i in range(period + 1, len(closes)):
        diff = closes[i] - closes[i - 1]
        avg_gain = (avg_gain * (period - 1) + max(diff, 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-diff, 0.0)) / period
        out[i] = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return out


# ------------------------------------------------------------ strategies
# A strategy returns one target position per bar: 1 = long, 0 = flat.
# Signal i is computed from data up to and including bar i's close and is
# executed at bar i+1's open (next-open fill), so no future data is used.
def sma_crossover(bars: list[Bar], fast: int = 10, slow: int = 50) -> list[int]:
    if fast >= slow:
        raise ValueError("fast period must be < slow period")
    closes = [b.close for b in bars]
    f, s = sma(closes, fast), sma(closes, slow)
    return [1 if (f[i] is not None and s[i] is not None and f[i] > s[i]) else 0
            for i in range(len(bars))]


def rsi_mean_reversion(bars: list[Bar], period: int = 14,
                       oversold: float = 30.0, overbought: float = 55.0) -> list[int]:
    """Buy when RSI < oversold, hold until RSI > overbought, then flat."""
    if not (0 < oversold < overbought < 100):
        raise ValueError("need 0 < oversold < overbought < 100")
    values = rsi([b.close for b in bars], period)
    signals, holding = [], 0
    for v in values:
        if v is not None:
            if holding == 0 and v < oversold:
                holding = 1
            elif holding == 1 and v > overbought:
                holding = 0
        signals.append(holding)
    return signals


def momentum(bars: list[Bar], lookback: int = 60) -> list[int]:
    """Long while close is above its close `lookback` bars ago."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    closes = [b.close for b in bars]
    return [1 if i >= lookback and closes[i] > closes[i - lookback] else 0
            for i in range(len(bars))]


STRATEGIES = {
    "sma_crossover": sma_crossover,
    "rsi_mean_reversion": rsi_mean_reversion,
    "momentum": momentum,
}


# --------------------------------------------------------------- engine
@dataclass
class Trade:
    entry_date: str
    entry_price: float
    exit_date: str | None = None
    exit_price: float | None = None
    pnl: float | None = None


@dataclass
class BacktestResult:
    strategy: str
    params: dict
    metrics: dict
    equity_curve: list[float] = field(repr=False)
    trades: list[Trade] = field(repr=False)

    def summary(self) -> dict:
        return {"strategy": self.strategy, "params": self.params,
                "metrics": self.metrics,
                "trades": [asdict(t) for t in self.trades]}


def run_backtest(bars: list[Bar], signals: list[int], strategy: str = "custom",
                 params: dict | None = None, initial_cash: float = 100_000.0,
                 commission_bps: float = 5.0, slippage_bps: float = 5.0) -> BacktestResult:
    """All-in/all-out long-or-flat backtest.

    Anti-lookahead rule: the signal formed at bar i-1's close is filled at
    bar i's OPEN. Buys pay open*(1+slippage), sells receive
    open*(1-slippage); commission (bps of notional) is charged both ways.
    Equity is marked to each bar's close. A position still open at the end
    is marked, not force-closed, and does not count in the win rate.
    """
    if len(bars) != len(signals):
        raise ValueError("bars and signals must have equal length")
    if initial_cash <= 0 or commission_bps < 0 or slippage_bps < 0:
        raise ValueError("initial_cash > 0 and costs >= 0 required")
    comm, slip = commission_bps / 10_000.0, slippage_bps / 10_000.0
    cash, shares = initial_cash, 0.0
    equity: list[float] = []
    trades: list[Trade] = []
    entry_cost = 0.0
    invested_bars = 0
    turnover_notional = 0.0
    for i, bar in enumerate(bars):
        if i > 0:
            target, holding = signals[i - 1], (1 if shares > 0 else 0)
            if target == 1 and holding == 0:
                price = bar.open * (1.0 + slip)
                shares = cash / (price * (1.0 + comm))
                entry_cost = shares * price * (1.0 + comm)
                cash -= entry_cost
                turnover_notional += shares * price
                trades.append(Trade(bar.date, round(price, 6)))
            elif target == 0 and holding == 1:
                price = bar.open * (1.0 - slip)
                proceeds = shares * price * (1.0 - comm)
                turnover_notional += shares * price
                cash += proceeds
                shares = 0.0
                t = trades[-1]
                t.exit_date, t.exit_price = bar.date, round(price, 6)
                t.pnl = round(proceeds - entry_cost, 2)
        equity.append(cash + shares * bar.close)
        if shares > 0:
            invested_bars += 1
    metrics = compute_metrics(equity, initial_cash, trades)
    metrics["exposure"] = round(invested_bars / len(bars), 4)
    metrics["turnover_x_initial"] = round(turnover_notional / initial_cash, 4)
    return BacktestResult(strategy, params or {}, metrics, equity, trades)


def compute_metrics(equity: list[float], initial_cash: float,
                    trades: list[Trade]) -> dict:
    if len(equity) < 2:
        raise ValueError("need at least 2 equity points")
    final = equity[-1]
    total_return = final / initial_cash - 1.0
    years = len(equity) / TRADING_DAYS
    cagr = (final / initial_cash) ** (1.0 / years) - 1.0 if final > 0 else -1.0
    returns = [equity[i] / equity[i - 1] - 1.0 for i in range(1, len(equity))
               if equity[i - 1] > 0]
    mean_r = statistics.fmean(returns) if returns else 0.0
    std_r = statistics.stdev(returns) if len(returns) > 1 else 0.0
    sharpe = mean_r / std_r * math.sqrt(TRADING_DAYS) if std_r > 0 else 0.0
    downside = math.sqrt(statistics.fmean([min(0.0, r) ** 2 for r in returns])) if returns else 0.0
    sortino = mean_r / downside * math.sqrt(TRADING_DAYS) if downside > 0 else 0.0
    peak, max_dd = equity[0], 0.0
    for v in equity:
        peak = max(peak, v)
        if peak > 0:
            max_dd = min(max_dd, v / peak - 1.0)
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0
    closed = [t for t in trades if t.pnl is not None]
    win_rate = (sum(1 for t in closed if t.pnl > 0) / len(closed)) if closed else 0.0
    return {
        "total_return": round(total_return, 6),
        "cagr": round(cagr, 6),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "max_drawdown": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "win_rate": round(win_rate, 4),
        "num_trades": len(trades),
        "closed_trades": len(closed),
        "final_equity": round(final, 2),
    }


def evaluate(bars: list[Bar], strategy: str, params: dict | None = None,
             **costs) -> BacktestResult:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {sorted(STRATEGIES)}")
    params = params or {}
    signals = STRATEGIES[strategy](bars, **params)
    return run_backtest(bars, signals, strategy=strategy, params=params, **costs)


# --------------------------------------- benchmark + weighted engines
def buy_and_hold(bars: list[Bar], initial_cash: float = 100_000.0,
                 commission_bps: float = 5.0,
                 slippage_bps: float = 5.0) -> BacktestResult:
    """Benchmark every strategy must beat to justify existing.

    Buys at the FIRST bar's open (paying slippage+commission once),
    marks to every close, never sells (no exit cost, position marked).
    Qlib-style benchmark-relative reporting starts here: a strategy
    that trails buy&hold on return AND Sharpe added complexity for
    nothing, however pretty its in-sample grid winner looks.
    """
    if len(bars) < 2 or initial_cash <= 0:
        raise ValueError("buy_and_hold needs >= 2 bars and initial_cash > 0")
    comm, slip = commission_bps / 10_000.0, slippage_bps / 10_000.0
    price = bars[0].open * (1.0 + slip)
    shares = initial_cash / (price * (1.0 + comm))
    equity = [shares * b.close for b in bars]
    trades = [Trade(bars[0].date, round(price, 6))]
    metrics = compute_metrics(equity, initial_cash, trades)
    metrics["exposure"] = 1.0
    metrics["turnover_x_initial"] = round(shares * price / initial_cash, 4)
    return BacktestResult("buy_and_hold", {}, metrics, equity, trades)


def compare_to_benchmark(result: BacktestResult,
                         benchmark: BacktestResult) -> dict:
    """Excess return / Sharpe gap / drawdown gap vs buy&hold."""
    m, b = result.metrics, benchmark.metrics
    return {
        "excess_total_return": round(m["total_return"] - b["total_return"], 6),
        "excess_cagr": round(m["cagr"] - b["cagr"], 6),
        "sharpe_diff": round(m["sharpe"] - b["sharpe"], 4),
        "max_drawdown_diff": round(m["max_drawdown"] - b["max_drawdown"], 6),
        "beats_buy_and_hold_return": m["total_return"] > b["total_return"],
        "beats_buy_and_hold_sharpe": m["sharpe"] > b["sharpe"],
    }


def run_weighted_backtest(bars: list[Bar], weights: list[float],
                          strategy: str = "weighted", params: dict | None = None,
                          initial_cash: float = 100_000.0,
                          commission_bps: float = 5.0, slippage_bps: float = 5.0,
                          rebalance_tol: float = 0.01) -> BacktestResult:
    """Fractional target-weight engine (bt/vectorbt mechanism, rewritten).

    weights[i] in [0, 1] (no shorting/leverage) is formed at bar i's
    close and executed at bar i+1's open; rebalances smaller than
    `rebalance_tol` of equity are skipped to avoid cost churn.
    Commission+slippage are charged on the traded notional each way.
    Win rate is meaningless for partial rebalances -> reported as None.
    """
    if len(bars) != len(weights):
        raise ValueError("bars and weights must have equal length")
    if any(w < 0.0 or w > 1.0 for w in weights):
        raise ValueError("weights must lie in [0, 1] (no short/leverage)")
    if initial_cash <= 0 or commission_bps < 0 or slippage_bps < 0:
        raise ValueError("initial_cash > 0 and costs >= 0 required")
    comm, slip = commission_bps / 10_000.0, slippage_bps / 10_000.0
    cash, shares = initial_cash, 0.0
    equity, trades = [], []
    turnover_notional = 0.0
    exposure_sum = 0.0
    for i, bar in enumerate(bars):
        if i > 0:
            equity_open = cash + shares * bar.open
            delta = weights[i - 1] * equity_open - shares * bar.open
            if abs(delta) > rebalance_tol * equity_open and equity_open > 0:
                if delta > 0:  # buy `delta` notional at slipped price
                    price = bar.open * (1.0 + slip)
                    spend = min(delta * (1.0 + comm), cash)
                    bought = spend / (1.0 + comm)
                    shares += bought / price
                    cash -= spend
                    turnover_notional += bought
                else:          # sell `-delta` notional
                    price = bar.open * (1.0 - slip)
                    sold = min(-delta, shares * price)
                    shares -= sold / price
                    cash += sold * (1.0 - comm)
                    turnover_notional += sold
                trades.append(Trade(bar.date, round(price, 6)))
        eq = cash + shares * bar.close
        equity.append(eq)
        exposure_sum += (shares * bar.close / eq) if eq > 0 else 0.0
    metrics = compute_metrics(equity, initial_cash, trades)
    metrics["win_rate"] = None  # partial rebalances have no round trips
    metrics["exposure"] = round(exposure_sum / len(bars), 4)
    metrics["turnover_x_initial"] = round(turnover_notional / initial_cash, 4)
    metrics["num_rebalances"] = len(trades)
    return BacktestResult(strategy, params or {}, metrics, equity, trades)


def realised_vol(closes: list[float], lookback: int = 20) -> list[float | None]:
    """Annualised rolling realised volatility of log returns."""
    if lookback < 2:
        raise ValueError("lookback must be >= 2")
    # O(n) rolling sum / sum-of-squares over log returns
    out: list[float | None] = [None] * len(closes)
    run_sum = run_sq = 0.0
    rets = [0.0] * len(closes)
    for i in range(1, len(closes)):
        rets[i] = math.log(closes[i] / closes[i - 1])
    for i in range(1, len(closes)):
        run_sum += rets[i]
        run_sq += rets[i] * rets[i]
        if i > lookback:
            run_sum -= rets[i - lookback]
            run_sq -= rets[i - lookback] ** 2
        if i >= lookback:
            var = (run_sq - run_sum * run_sum / lookback) / (lookback - 1)
            out[i] = math.sqrt(max(var, 0.0)) * math.sqrt(TRADING_DAYS)
    return out


def vol_target_weights(bars: list[Bar], base_signals: list[int],
                       target_vol: float = 0.15, lookback: int = 20,
                       max_weight: float = 1.0) -> list[float]:
    """Volatility targeting: scale exposure so realised vol tracks a
    target (risk-parity family mechanism). Weight i uses only data up
    to bar i's close; the weighted engine fills it at bar i+1's open.
    In calm markets weight caps at max_weight; in storms it shrinks -
    the classic drawdown-taming overlay, at the cost of lagging
    buy&hold in straight-line bull markets."""
    if target_vol <= 0 or not (0 < max_weight <= 1.0):
        raise ValueError("target_vol > 0 and 0 < max_weight <= 1 required")
    vols = realised_vol([b.close for b in bars], lookback)
    return [0.0 if (s == 0 or v is None or v <= 0)
            else min(max_weight, target_vol / v)
            for s, v in zip(base_signals, vols)]


def ensemble_weights(bars: list[Bar]) -> list[float]:
    """Mean of the three default strategies' signals (0, 1/3, 2/3, 1).

    Ensemble averaging is the cheapest anti-overfit trick there is:
    no single strategy's parameter choice can dominate the result."""
    sigs = [STRATEGIES[name](bars, **DEFAULT_PARAMS[name])
            for name in ("sma_crossover", "rsi_mean_reversion", "momentum")]
    return [sum(s[i] for s in sigs) / len(sigs) for i in range(len(bars))]


def inverse_vol_weights(vols: dict[str, float]) -> dict[str, float]:
    """Risk-parity style weights: each asset contributes ~equal risk
    (weight proportional to 1/vol), normalised to sum to 1."""
    if not vols or any(v <= 0 for v in vols.values()):
        raise ValueError("vols must be non-empty and all > 0")
    inv = {k: 1.0 / v for k, v in vols.items()}
    total = sum(inv.values())
    return {k: v / total for k, v in inv.items()}


def risk_parity_portfolio(bars_by_symbol: dict[str, list[Bar]],
                          lookback: int = 60, rebalance_every: int = 21,
                          initial_cash: float = 100_000.0,
                          commission_bps: float = 5.0,
                          slippage_bps: float = 5.0) -> dict:
    """Multi-asset inverse-volatility portfolio (bt mechanism, rewritten).

    Dates are intersected across symbols. Starts equal-weight at the
    first common open; every `rebalance_every` bars, target weights
    from trailing `lookback`-bar realised vol (data up to that close)
    are executed at the NEXT bar's opens. Costs charged on turnover.
    """
    if len(bars_by_symbol) < 2:
        raise ValueError("risk parity needs at least 2 symbols")
    common = sorted(set.intersection(
        *({b.date for b in bars} for bars in bars_by_symbol.values())))
    if len(common) <= lookback + rebalance_every:
        raise ValueError("not enough common bars for lookback + rebalance")
    aligned = {sym: {b.date: b for b in bars}
               for sym, bars in bars_by_symbol.items()}
    symbols = sorted(bars_by_symbol)
    comm, slip = commission_bps / 10_000.0, slippage_bps / 10_000.0
    cash = initial_cash
    shares = {s: 0.0 for s in symbols}
    pending: dict[str, float] | None = {s: 1.0 / len(symbols) for s in symbols}
    equity, weight_history = [], []
    turnover_notional, rebalances = 0.0, 0

    def rebalance(date: str, target: dict[str, float], first: bool = False):
        nonlocal cash, turnover_notional, rebalances
        opens = {s: aligned[s][date].open for s in symbols}
        eq_open = cash + sum(shares[s] * opens[s] for s in symbols)
        # sells first so buys are funded
        for s in symbols:
            delta = target[s] * eq_open - shares[s] * opens[s]
            if delta < 0:
                price = opens[s] * (1.0 - slip)
                sold = min(-delta, shares[s] * price)
                shares[s] -= sold / price
                cash += sold * (1.0 - comm)
                turnover_notional += sold
        for s in symbols:
            delta = target[s] * eq_open - shares[s] * opens[s]
            if delta > 0:
                price = opens[s] * (1.0 + slip)
                spend = min(delta * (1.0 + comm), cash)
                bought = spend / (1.0 + comm)
                shares[s] += bought / price
                cash -= spend
                turnover_notional += bought
        if not first:
            rebalances += 1
        weight_history.append(dict(target))

    for i, date in enumerate(common):
        if i == 0 and pending is not None:
            rebalance(date, pending, first=True)
            pending = None
        elif pending is not None:
            rebalance(date, pending)
            pending = None
        equity.append(cash + sum(shares[s] * aligned[s][date].close
                                 for s in symbols))
        if i >= lookback and (i - lookback) % rebalance_every == 0:
            vols = {}
            for s in symbols:
                closes = [aligned[s][d].close
                          for d in common[i - lookback:i + 1]]
                vols[s] = realised_vol(closes, lookback)[-1]
            if all(v and v > 0 for v in vols.values()):
                pending = inverse_vol_weights(vols)
    metrics = compute_metrics(equity, initial_cash, [])
    metrics["win_rate"] = None
    metrics["exposure"] = 1.0
    metrics["turnover_x_initial"] = round(turnover_notional / initial_cash, 4)
    metrics["num_rebalances"] = rebalances
    avg_w = {s: round(statistics.fmean(w[s] for w in weight_history), 4)
             for s in symbols}
    return {"strategy": "risk_parity_portfolio", "symbols": symbols,
            "bars": len(common), "start": common[0], "end": common[-1],
            "metrics": metrics, "avg_weights": avg_w,
            "final_weights": {s: round(weight_history[-1][s], 4)
                              for s in symbols},
            "equity_curve": equity}


# ------------------------------------------- anti-overfit diagnostics
def cost_sensitivity(bars: list[Bar], strategy: str,
                     params: dict | None = None,
                     levels_bps: list[float] | None = None) -> dict:
    """Re-run one strategy across total per-side cost levels
    (commission = slippage = level/2) and find break-evens.

    A strategy that only works at 0-2bps is a cost illusion: real
    spreads, impact and taxes are never zero. Break-even vs buy&hold
    is linearly interpolated between adjacent levels (None = still
    ahead at the highest level tested, or never ahead at all)."""
    levels = levels_bps or [0.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    params = params if params is not None else DEFAULT_PARAMS.get(strategy, {})
    rows = []
    for level in levels:
        r = evaluate(bars, strategy, params, commission_bps=level / 2,
                     slippage_bps=level / 2)
        bh = buy_and_hold(bars, commission_bps=level / 2,
                          slippage_bps=level / 2)
        rows.append({"cost_bps_per_side": level,
                     "total_return": r.metrics["total_return"],
                     "sharpe": r.metrics["sharpe"],
                     "num_trades": r.metrics["num_trades"],
                     "buy_and_hold_return": bh.metrics["total_return"],
                     "excess_vs_buy_and_hold":
                         round(r.metrics["total_return"]
                               - bh.metrics["total_return"], 6)})

    def breakeven(key: str) -> float | None:
        for a, b in zip(rows, rows[1:]):
            if a[key] > 0 >= b[key]:
                frac = a[key] / (a[key] - b[key])
                return round(a["cost_bps_per_side"]
                             + frac * (b["cost_bps_per_side"]
                                       - a["cost_bps_per_side"]), 2)
        return None

    return {"strategy": strategy, "params": params, "rows": rows,
            "breakeven_bps_vs_zero": breakeven("total_return"),
            "breakeven_bps_vs_buy_and_hold":
                breakeven("excess_vs_buy_and_hold"),
            "ahead_of_buy_and_hold_at_zero_cost":
                rows[0]["excess_vs_buy_and_hold"] > 0,
            "ahead_of_buy_and_hold_at_max_cost":
                rows[-1]["excess_vs_buy_and_hold"] > 0,
            "note": "Costs split evenly commission/slippage per side. "
                    "Break-even interpolated; None means no crossing "
                    "inside the tested range."}


def parameter_stability(rows: list[dict], grid: dict[str, list]) -> dict:
    """Neighbourhood stability of a grid-sweep winner (anti-overfit).

    A genuine edge sits on a plateau: neighbouring parameters perform
    similarly. A spike - best Sharpe far above its one-step neighbours
    and the grid median - is the fingerprint of fitting noise.
    stability_score in [0,1] = 0.5*plateau_ratio + 0.3*grid positive
    fraction + 0.2*neighbour positive fraction. Also reports a rough
    selection-bias scale: with N correlated trials the expected max
    noise Sharpe grows like std*sqrt(2 ln N) - compare the winner's
    margin over the median against it before believing the winner."""
    if not rows:
        raise ValueError("parameter_stability needs grid rows")
    best = max(rows, key=lambda r: r["sharpe"])
    sharpes = [r["sharpe"] for r in rows]
    median = statistics.median(sharpes)
    std = statistics.stdev(sharpes) if len(sharpes) > 1 else 0.0
    neighbours = []
    for row in rows:
        if row is best:
            continue
        diffs = []
        for key, values in grid.items():
            if key not in row["params"] or key not in best["params"]:
                diffs = None
                break
            try:
                diffs.append(abs(values.index(row["params"][key])
                                 - values.index(best["params"][key])))
            except ValueError:
                diffs = None
                break
        if diffs and sum(diffs) == 1:
            neighbours.append(row)
    neigh_sharpes = [r["sharpe"] for r in neighbours]
    neigh_mean = statistics.fmean(neigh_sharpes) if neigh_sharpes else None
    plateau = 0.0
    if best["sharpe"] > 0 and neigh_mean is not None:
        plateau = max(0.0, min(1.0, neigh_mean / best["sharpe"]))
    pos_frac = sum(1 for s in sharpes if s > 0) / len(sharpes)
    neigh_pos = (sum(1 for s in neigh_sharpes if s > 0) / len(neigh_sharpes)
                 if neigh_sharpes else 0.0)
    score = round(0.5 * plateau + 0.3 * pos_frac + 0.2 * neigh_pos, 4)
    verdict = ("stable plateau" if score >= 0.6 else
               "fragile spike - likely overfit" if score < 0.35
               else "moderate - treat winner with suspicion")
    return {
        "trials": len(rows),
        "best_params": best["params"],
        "best_sharpe": best["sharpe"],
        "best_total_return": best.get("total_return"),
        "median_total_return": round(statistics.median(
            [r["total_return"] for r in rows]), 6),
        "median_sharpe": round(median, 4),
        "mean_sharpe": round(statistics.fmean(sharpes), 4),
        "std_sharpe": round(std, 4),
        "best_minus_median_sharpe": round(best["sharpe"] - median, 4),
        "selection_bias_scale_approx":
            round(std * math.sqrt(2 * math.log(len(rows))), 4)
            if len(rows) > 1 else 0.0,
        "positive_sharpe_fraction": round(pos_frac, 4),
        "neighbours": len(neighbours),
        "neighbour_mean_sharpe":
            round(neigh_mean, 4) if neigh_mean is not None else None,
        "neighbour_min_sharpe":
            round(min(neigh_sharpes), 4) if neigh_sharpes else None,
        "neighbour_positive_fraction": round(neigh_pos, 4),
        "plateau_ratio": round(plateau, 4),
        "stability_score": score,
        "verdict": verdict,
    }


# ------------------------------------------------- grid + walk-forward
def grid_sweep(bars: list[Bar], strategy: str = "sma_crossover",
               grid: dict[str, list] | None = None, **costs) -> list[dict]:
    """Evaluate every parameter combination; sorted by Sharpe descending.
    In-sample ranking only - see walk_forward() for out-of-sample honesty."""
    grid = grid or {"fast": [5, 10, 20], "slow": [30, 50, 100]}
    keys = list(grid)
    rows = []
    for combo in product(*(grid[k] for k in keys)):
        params = dict(zip(keys, combo))
        try:
            result = evaluate(bars, strategy, params, **costs)
        except ValueError:
            continue  # e.g. fast >= slow
        rows.append({"params": params, **result.metrics})
    rows.sort(key=lambda r: r["sharpe"], reverse=True)
    return rows


def walk_forward(bars: list[Bar], strategy: str = "sma_crossover",
                 grid: dict[str, list] | None = None, folds: int = 3,
                 **costs) -> dict:
    """Expanding-window walk-forward: pick best params on the train slice
    (by in-sample Sharpe), then score them untouched on the next slice.
    Signals for a test slice are warmed up on all prior bars, but no test
    bar ever influences parameter choice. Emits an overfitting warning
    when out-of-sample Sharpe decays >50% vs in-sample or flips negative.
    """
    if folds < 1 or len(bars) < 100:
        raise ValueError("walk-forward needs folds >= 1 and >= 100 bars")
    first_train = int(len(bars) * 0.4)
    test_size = (len(bars) - first_train) // folds
    if test_size < 10:
        raise ValueError("not enough bars per fold")
    fold_rows = []
    for f in range(folds):
        train_end = first_train + f * test_size
        test_end = len(bars) if f == folds - 1 else train_end + test_size
        ranked = grid_sweep(bars[:train_end], strategy, grid, **costs)
        if not ranked:
            raise ValueError("empty parameter grid")
        best = ranked[0]
        full_signals = STRATEGIES[strategy](bars[:test_end], **best["params"])
        oos = run_backtest(bars[train_end:test_end],
                           full_signals[train_end:test_end],
                           strategy=strategy, params=best["params"], **costs)
        bh_oos = buy_and_hold(bars[train_end:test_end], **costs)
        fold_rows.append({
            "fold": f + 1,
            "train_bars": train_end,
            "test_bars": test_end - train_end,
            "test_start": bars[train_end].date,
            "test_end": bars[test_end - 1].date,
            "chosen_params": best["params"],
            "in_sample_sharpe": best["sharpe"],
            "in_sample_total_return": best["total_return"],
            "out_of_sample_sharpe": oos.metrics["sharpe"],
            "out_of_sample_total_return": oos.metrics["total_return"],
            "out_of_sample_max_drawdown": oos.metrics["max_drawdown"],
            "out_of_sample_trades": oos.metrics["num_trades"],
            "buy_and_hold_oos_sharpe": bh_oos.metrics["sharpe"],
            "buy_and_hold_oos_total_return": bh_oos.metrics["total_return"],
            "oos_excess_vs_buy_and_hold": round(
                oos.metrics["total_return"]
                - bh_oos.metrics["total_return"], 6),
        })
    is_sharpe = statistics.fmean(r["in_sample_sharpe"] for r in fold_rows)
    oos_sharpe = statistics.fmean(r["out_of_sample_sharpe"] for r in fold_rows)
    decay = round(1.0 - oos_sharpe / is_sharpe, 4) if is_sharpe > 0 else None
    if is_sharpe <= 0:
        warning = True
        message = (
            "NO-EDGE WARNING: even the best in-sample Sharpe is "
            f"{is_sharpe:.2f} (<= 0) and out-of-sample is {oos_sharpe:.2f}. "
            "The grid winner has no demonstrated edge; do not trade it."
        )
    elif oos_sharpe < 0 or (decay is not None and decay > 0.5):
        warning = True
        message = (
            "OVERFITTING WARNING: out-of-sample Sharpe decayed "
            f"{decay:.0%} vs in-sample ({is_sharpe:.2f} -> {oos_sharpe:.2f}). "
            "Grid winners are likely fitted to noise; do not trust the "
            "in-sample ranking."
        )
    else:
        warning = False
        message = (
            f"No severe decay detected (in-sample Sharpe {is_sharpe:.2f}, "
            f"out-of-sample {oos_sharpe:.2f}). This is not proof of a real "
            "edge versus simply holding the asset."
        )
    chosen = [tuple(sorted(r["chosen_params"].items())) for r in fold_rows]
    return {"strategy": strategy, "folds": fold_rows,
            "mean_in_sample_sharpe": round(is_sharpe, 4),
            "mean_out_of_sample_sharpe": round(oos_sharpe, 4),
            "mean_buy_and_hold_oos_sharpe": round(statistics.fmean(
                r["buy_and_hold_oos_sharpe"] for r in fold_rows), 4),
            "folds_beating_buy_and_hold_oos": sum(
                1 for r in fold_rows if r["oos_excess_vs_buy_and_hold"] > 0),
            "distinct_param_sets_chosen": len(set(chosen)),
            "sharpe_decay": decay, "overfitting_warning": warning,
            "message": message}


# ------------------------------------------------------------------ CLI
def build_report(bars: list[Bar], source: str, folds: int = 5, **costs) -> dict:
    """Full honest report: benchmark first, then strategies vs it,
    grid + neighbourhood stability, walk-forward, cost sensitivity,
    and the ensemble / volatility-target overlays."""
    synthetic = "SYNTHETIC" in source.upper()
    bh = buy_and_hold(bars, **costs)
    strategies = {}
    for name, params in DEFAULT_PARAMS.items():
        result = evaluate(bars, name, params, **costs)
        strategies[name] = {**result.summary(),
                            "vs_buy_and_hold": compare_to_benchmark(result, bh)}
    grid = grid_sweep(bars, "sma_crossover", DEFAULT_GRIDS["sma_crossover"],
                      **costs)
    ens = run_weighted_backtest(bars, ensemble_weights(bars),
                                strategy="ensemble_3strategy", **costs)
    vt = run_weighted_backtest(
        bars,
        vol_target_weights(bars, sma_crossover(bars, **DEFAULT_PARAMS["sma_crossover"])),
        strategy="sma_vol_target_15pct",
        params={"target_vol": 0.15, "lookback": 20}, **costs)
    return {
        "tool": "QuantForge",
        "data_source": source,
        "bars": len(bars),
        "data_start": bars[0].date,
        "data_end": bars[-1].date,
        "disclaimer": DISCLAIMER if synthetic else REAL_DATA_DISCLAIMER,
        "costs": {"commission_bps": costs.get("commission_bps", 5.0),
                  "slippage_bps": costs.get("slippage_bps", 5.0)},
        "benchmark_buy_and_hold": bh.summary(),
        "strategies": strategies,
        "overlays": {
            "ensemble_3strategy": {**ens.summary(),
                                   "vs_buy_and_hold": compare_to_benchmark(ens, bh)},
            "sma_vol_target_15pct": {**vt.summary(),
                                     "vs_buy_and_hold": compare_to_benchmark(vt, bh)},
        },
        "grid_sweep_sma_crossover": grid,
        "parameter_stability_sma_crossover": parameter_stability(
            grid, DEFAULT_GRIDS["sma_crossover"]),
        "walk_forward_sma_crossover": walk_forward(
            bars, "sma_crossover", DEFAULT_GRIDS["sma_crossover"],
            folds=folds, **costs),
        "cost_sensitivity": {name: cost_sensitivity(bars, name)
                             for name in DEFAULT_PARAMS},
    }


def _row(name: str, m: dict) -> str:
    win = (f"{m['win_rate']:>7.1%}"
           if m.get("win_rate") is not None and m.get("closed_trades")
           else "    n/a")
    return (f"{name:<24}{m['total_return']:>10.2%}{m['cagr']:>9.2%}"
            f"{m['sharpe']:>8.2f}{m['sortino']:>9.2f}{m['max_drawdown']:>10.2%}"
            f"{m['calmar']:>8.2f}{win}{m['num_trades']:>8}"
            f"{m.get('exposure', 0):>9.1%}")


def print_report(report: dict) -> None:
    print("=" * 98)
    print("QuantForge - deterministic backtest, zero dependencies")
    print(f"Data: {report['data_source']}")
    print(f"Bars={report['bars']}  {report['data_start']} -> {report['data_end']}  "
          f"commission={report['costs']['commission_bps']}bps  "
          f"slippage={report['costs']['slippage_bps']}bps  fill=next-open")
    print(f"DISCLAIMER: {report['disclaimer']}")
    print("-" * 98)
    print(f"{'strategy':<24}{'return':>10}{'CAGR':>9}{'Sharpe':>8}{'Sortino':>9}"
          f"{'maxDD':>10}{'Calmar':>8}{'win%':>7}{'trades':>8}{'exposure':>9}")
    print(_row("buy_and_hold (bench)", report["benchmark_buy_and_hold"]["metrics"]))
    for name, s in report["strategies"].items():
        print(_row(name, s["metrics"]))
        v = s["vs_buy_and_hold"]
        print(f"    vs B&H: excess={v['excess_total_return']:+.2%} "
              f"Sharpe diff={v['sharpe_diff']:+.2f} "
              f"maxDD diff={v['max_drawdown_diff']:+.2%}")
    for name, s in report["overlays"].items():
        print(_row(name, s["metrics"]))
    print("-" * 98)
    print("Grid sweep (sma_crossover, in-sample, top 5 of "
          f"{len(report['grid_sweep_sma_crossover'])}):")
    for row in report["grid_sweep_sma_crossover"][:5]:
        print(f"  fast={row['params']['fast']:<3} slow={row['params']['slow']:<4} "
              f"Sharpe={row['sharpe']:.2f} return={row['total_return']:.2%} "
              f"maxDD={row['max_drawdown']:.2%} trades={row['num_trades']}")
    st = report["parameter_stability_sma_crossover"]
    print(f"  stability: score={st['stability_score']:.2f} ({st['verdict']}) "
          f"best Sharpe={st['best_sharpe']:.2f} median={st['median_sharpe']:.2f} "
          f"neighbour mean={st['neighbour_mean_sharpe']} "
          f"positive grid={st['positive_sharpe_fraction']:.0%} "
          f"selection-bias scale~{st['selection_bias_scale_approx']:.2f}")
    wf = report["walk_forward_sma_crossover"]
    print("-" * 98)
    print("Walk-forward (expanding train, untouched test slices):")
    for r in wf["folds"]:
        print(f"  fold {r['fold']}: {r['test_start']}->{r['test_end']} "
              f"params={r['chosen_params']} IS Sharpe={r['in_sample_sharpe']:.2f} "
              f"OOS Sharpe={r['out_of_sample_sharpe']:.2f} "
              f"OOS return={r['out_of_sample_total_return']:.2%} "
              f"B&H OOS={r['buy_and_hold_oos_total_return']:.2%}")
    print(f"  mean IS Sharpe={wf['mean_in_sample_sharpe']:.2f}  "
          f"mean OOS Sharpe={wf['mean_out_of_sample_sharpe']:.2f}  "
          f"B&H OOS Sharpe={wf['mean_buy_and_hold_oos_sharpe']:.2f}  "
          f"decay={wf['sharpe_decay']}  "
          f"folds beating B&H={wf['folds_beating_buy_and_hold_oos']}/{len(wf['folds'])}")
    print(f"  {wf['message']}")
    print("-" * 98)
    print("Cost sensitivity (total bps/side -> total return):")
    for name, cs in report["cost_sensitivity"].items():
        cells = "  ".join(f"{r['cost_bps_per_side']:.0f}bp:{r['total_return']:+.1%}"
                           for r in cs["rows"])
        print(f"  {name:<20} {cells}")
        bh_be = cs['breakeven_bps_vs_buy_and_hold']
        bh_txt = (f"{bh_be}bp/side" if bh_be is not None else
                  "never ahead of B&H even at 0bp"
                  if not cs['ahead_of_buy_and_hold_at_zero_cost']
                  else "still ahead at max tested cost")
        print(f"    break-even vs zero={cs['breakeven_bps_vs_zero']}bp/side  "
              f"vs buy&hold: {bh_txt}")
    print("=" * 98)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quantforge",
        description="Backtest only. No live trading, no broker API, not investment advice.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("demo", help="run all strategies + grid + walk-forward")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--bars", type=int, default=750)
    demo.add_argument("--csv", help="OHLC CSV path (default: synthetic seeded data)")
    demo.add_argument("--start", help="inclusive start date YYYY-MM-DD (CSV mode)")
    demo.add_argument("--end", help="inclusive end date YYYY-MM-DD (CSV mode)")
    demo.add_argument("--source-label",
                      help="provenance label for CSV data (source + retrieval date)")
    demo.add_argument("--folds", type=int, default=5)
    demo.add_argument("--commission-bps", type=float, default=5.0)
    demo.add_argument("--slippage-bps", type=float, default=5.0)
    demo.add_argument("--out", default="report.json", help="JSON report path")
    args = parser.parse_args(argv)

    if args.csv:
        bars = filter_bars(load_csv(args.csv), args.start, args.end)
        source = args.source_label or f"CSV file {args.csv}"
    else:
        bars = synthetic_bars(args.bars, seed=args.seed)
        source = f"SYNTHETIC seeded data (seed={args.seed}, not real market data)"
    report = build_report(bars, source, folds=args.folds,
                          commission_bps=args.commission_bps,
                          slippage_bps=args.slippage_bps)
    print_report(report)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"JSON report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
