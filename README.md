# QuantForge

**The ruthless single-file backtesting engine built to expose overfitted hype.**

Cut through algorithmic noise: QuantForge is a zero-dependency, deterministic backtesting powerhouse in one Python file. Anti-lookahead fills execute strictly at the next bar's open, commissions and slippage are charged in basis points on every fill, and professional metrics — Sharpe, Sortino, maximum drawdown, Calmar — are judged against an honest buy-and-hold benchmark in every single report.

Walk-forward anti-overfit validation and parameter-stability analysis guard the gates, and 17 years of real SPY/QQQ history deliver the verdict most tools hide: classical textbook strategies trail buy-and-hold, and QuantForge shows you exactly by how much. 28 tests. Backtest only — it never trades real money, connects to no broker, and is not investment advice.

## Quick start

```bash
python3 quantforge.py demo --seed 42 --bars 750 --out report.json
python3 quantforge.py demo --csv your_ohlc.csv --out report.json   # date,open,high,low,close[,volume]
python3 fetch_real_data.py    # SPY/QQQ adjusted daily from Yahoo (Stooq timed out here)
python3 real_backtest.py      # writes REAL_BACKTEST.md + real_report.json
python3 -m unittest -v                                            # 28 tests
```

The demo prints a metrics table, a parameter grid sweep and a walk-forward
report, and writes the full result (including every trade) as JSON.
See `DEMO.txt` for a captured run and `report.json` for its JSON twin.

## What it does

- **Data**: OHLC(V) CSV loader with validation, plus a seeded synthetic
  regime-switching series for testing (explicitly labelled synthetic).
- **Strategies** (long-or-flat target positions): dual moving-average
  crossover, RSI mean reversion (buy oversold, exit above a recovery
  threshold), and price momentum.
- **Anti-lookahead fills**: a signal formed at bar *i*'s close is filled at
  bar *i+1*'s **open** — never at the same bar's close. A signal on the
  last bar never fills.
- **Costs**: commission and slippage, both in basis points, charged on
  every fill (buys pay up, sells receive less).
- **Metrics**: total return, CAGR (252-day year), Sharpe, Sortino, maximum
  drawdown, Calmar, win rate (closed trades only), trade count, final equity.
- **Buy&hold benchmark in every report**, with excess return / Sharpe gap /
  drawdown gap per strategy (Qlib-style benchmark-relative reporting).
- **Fractional-weight engine** (bt/vectorbt mechanism, rewritten):
  target weights in [0,1], next-open fills, cost on turnover,
  rebalance tolerance. Powers two overlays: a 3-strategy **ensemble**
  (mean signal) and **volatility targeting** (exposure scaled to a
  15% realised-vol target).
- **Risk-parity portfolio**: multi-asset inverse-volatility weights,
  monthly rebalancing, date intersection, next-open execution.
- **Grid sweep**: every parameter combination, ranked by Sharpe — labelled
  in-sample, because that is all it is.
- **Parameter-stability scoring**: one-step neighbourhood of the grid
  winner (plateau vs spike), positive-grid fraction, best-vs-median
  margin against a rough selection-bias scale `std*sqrt(2 ln trials)`.
- **Cost sensitivity**: return/Sharpe across 0–100bp per side with
  interpolated break-evens vs zero and vs buy&hold ("never ahead even
  at 0bp" is reported as such, not hidden).
- **Walk-forward gate**: expanding-window folds pick parameters on the train
  slice only, then score them untouched on the next slice. It emits an
  explicit **overfitting / no-edge warning** when out-of-sample Sharpe
  decays >50%, flips negative, or when even the best in-sample Sharpe is
  ≤ 0. Passing the gate is not proof of an edge.

## Inspiration, licences, and what is different

QuantForge is a clean-room reimplementation. **No code was copied** from
any project below — only well-known concepts (strategy-as-signal,
next-open fills, parameter sweeps, walk-forward validation) were
re-derived in original, standard-library-only code. That matters because
some of the inspirations cannot be copied into a permissively usable
product:

| Project | Licence | Concept borrowed | Why not copied |
|---|---|---|---|
| kernc/backtesting.py (~9.4k★) | AGPL-3.0 | Strategy API shape, optimizer, next-open fill discipline | AGPL copyleft would infect the whole product |
| polakowo/vectorbt (~10k★) | Apache-2.0 + Commons Clause | Vectorised parameter sweeps, walk-forward thinking | Commons Clause forbids selling the software |
| pmorissette/bt | MIT | Portfolio/rebalance framing | Kept zero-dependency instead of importing it |
| vnpy/vnpy | MIT | Event-driven engine discipline | Live-trading framework; QuantForge is backtest-only by design |
| microsoft/qlib | MIT | Train/test separation, benchmark-relative excess return, selection-bias awareness | Full ML platform; only the evaluation discipline was re-derived |

Mechanism map (learned, clean-room rewritten, no code copied):
backtesting.py → strategy-as-signal + optimizer; vectorbt → sweep /
weights thinking; bt → target-weight rebalancing + inverse-vol
allocation; vn.py → signal→next-bar fill discipline; Qlib →
benchmark-relative, train/test honesty. Our own: stability score,
cost break-evens, ensemble/vol-target overlays, benchmark-first reports.

Differentiation: (1) **zero dependencies** — runs anywhere Python 3.10+
runs, nothing to install or break; (2) **deterministic** — seeded synthetic
data and no hidden randomness, so results are reproducible byte-for-byte;
(3) an **anti-overfitting gate by default** — grid results are never shown
without an out-of-sample walk-forward verdict next to them; (4) **honest
labelling** — synthetic data and its meaningless returns are flagged in
every output, not buried in fine print.

## Real-data validation (2026-12-29)

`REAL_BACKTEST.md` has the full run: SPY + QQQ, Yahoo Finance
dividend+split-adjusted daily, 2010-01-04 → 2026-12-28 (4,272 bars;
Stooq's free CSV timed out from this network, noted in the report),
5+5bp costs, next-open fills. Headline: **no default strategy beats
buy&hold** — SPY buy&hold +784.89% (Sharpe 0.83) vs SMA +185.48%
(0.62), RSI +51.77% (0.29), momentum +210.93% (0.66); QQQ buy&hold
+1,592.58% (0.90) vs +206.28% / +160.65% / +270.13%. Timing bought
smaller drawdowns, not return. Grid winners sit on smooth plateaus
(stability 0.85–0.98) yet every winner's margin over its grid median
is below the selection-bias scale, and walk-forward folds beat
buy&hold only in a minority of folds (SPY RSI decayed 50% and fired
the overfitting warning). Ensemble/vol-target/risk-parity overlays
improved Sharpe/drawdown vs single rules, still trailing buy&hold
return. SPY/QQQ are ex-post survivor winners in a long bull market —
that bias flatters buy&hold most. Not investment advice.

## Honest limitations

- **Synthetic data proves nothing about markets.** The demo's numbers
  (all three strategies lose money on seed 42, and the walk-forward gate
  fires its no-edge warning) say something about the software's honesty,
  nothing about any real asset. Real-data runs prove only what would
  have happened on those symbols/regime, with survivor bias included.
- **Not live, never live.** No broker API, no order placement, no real
  money — by design, not by omission. Backtest fills ignore order-book
  depth, partial fills, halts, corporate actions, taxes and borrow costs.
- Long-or-flat, single instrument, all-in/all-out sizing. No shorting,
  leverage, multi-asset portfolios, or intraday bars.
- Sharpe/Sortino assume a 0% risk-free rate and 252 trading days; CAGR
  annualises over the bar count, so short samples annualise noise.
- A position still open at the end is marked to market, not force-closed,
  and is excluded from the win rate.
- Past backtest performance — even on real data, which this demo does not
  use — does not predict future results. **Not investment advice.**

## Files

- `quantforge.py` — engine, strategies, benchmark, weighted/ensemble/
  vol-target/risk-parity, metrics, grid, stability, cost sensitivity,
  walk-forward, CLI
- `test_quantforge.py` — 28 stdlib `unittest` tests (determinism, CSV,
  indicators, next-open no-lookahead fill, costs, metrics, sweep, WF,
  benchmark, weighted engine, vol-target, risk parity, stability)
- `fetch_real_data.py` / `data/` — Yahoo SPY/QQQ download + adjusted CSV
- `real_backtest.py` / `REAL_BACKTEST.md` / `real_report.json` — real run
- `DEMO.txt` / `report.json` — captured synthetic demo (seed 42, 750 bars)

## Data source

`data/SPY_adj_daily.csv` and `data/QQQ_adj_daily.csv` (2010-01-04 →
2026-12-28, 4,272 bars each) were retrieved 2026-12-29 from Yahoo Finance's
public chart API and are dividend+split adjusted; see
[`data/README.md`](data/README.md) for provenance, the adjustment method,
reproduction steps, and redistribution caveats. The raw Yahoo JSON payloads
are not redistributed here — `fetch_real_data.py` regenerates everything.

## License

MIT. See [LICENSE](LICENSE). The bundled market data is not covered by the
MIT license; it remains subject to Yahoo Finance's terms of use.
