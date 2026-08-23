# Optional Owner-Side Backtest Cross-Check

This optional owner tool compares `DailyBacktestRunner` with JoinQuant without changing
either result to force agreement. JoinQuant is not a QuantFactory dependency, data source,
or stage gate. The comparison exists only to help the repository owner inspect simulation
differences outside the project.

## 1. Freeze the Local Run

Run the fixed Q1 fixture against the sealed four-stock Tushare snapshot and save its
evidence bundle. The comparison contract is adjusted-close signals, next-open execution,
previous-session volume limits, 100-share lots, 0.1% one-way slippage, and only the cost
fields exposed by JoinQuant's public `OrderCost` API. This fixture deliberately sets the
local transfer fee to zero; it does not change the normal simulator's historical fee
model.

```bash
conda run -n quant_factory python -B -m cli.backtest run \
  --strategy double_ma --start 2025-01-02 --end 2025-03-31 \
  --pool data/universe/blue_chip.csv \
  --data-snapshot dev-real-http-bluechip-2024-2025-suspend-20260816 \
  --signal-price adjusted --volume-reference previous_day \
  --commission-rate 0.00015 --commission-min 5 \
  --stamp-tax-mode fixed --stamp-tax-rate 0.0005 \
  --transfer-fee-mode fixed --transfer-fee-rate 0 \
  --slippage 0.001 --corporate-actions strict --save
```

The frozen local reference has 57 sessions, final equity `1,028,730.2803`, return
`2.8730%`, max drawdown `-3.6743%`, 32 trades, and zero company-action adjustments.
These values identify the input fixture; they are not an acceptance target for
JoinQuant. Do not change settings after seeing the independent result. Use a new evidence
bundle for every changed assumption.

## 2. Run the Independent Strategy

Paste [`joinquant_double_ma.py`](../joinquant_double_ma.py) into JoinQuant and use
`2025-01-02` through `2025-03-31`, daily frequency, and initial capital `1,000,000`.
The script deliberately:

- enables JoinQuant's future-data guard;
- reads only through `context.previous_date` before the open;
- uses front-adjusted close for signals and raw close for target share counts;
- converts filled suspension history back to missing values;
- caps orders using previous-session volume, not the current day's completed volume;
- emits `QF_DAILY,date,normalized_nav,nav,cash,position_value` after each session.

JoinQuant documents that daily `history` excludes the current day and that
`skip_paused=False` fills suspended rows, which is why the explicit paused mask is
required: [stock data API](https://www.joinquant.com/help/data/stock?f=home&m=footer).
The same documentation states that stock volume is measured in shares; QuantFactory
converts Tushare's lot-based volume by 100 before applying the cap. JoinQuant's public
API reference documents commission, tax, and price-related slippage but no separate
transfer-fee field: [JoinQuant API reference](https://cdn.joinquant.com/help/img/JoinQuantAPI.pdf).

Copy the emitted lines into a CSV with these columns (discard normalized NAV):

```text
date,nav,cash,position_value
2025-01-02,1000000.0,1000000.0,0.0
```

## 3. Compare Without Silent Alignment

Start with exact comparison. Tolerances are mandatory CLI arguments so the platform
cannot invent one; any later non-zero value must be approved and documented.

```bash
conda run -n quant_factory python -B -m cli.parity \
  --evidence reports/backtest/double_ma/2025-01-02_2025-03-31/<run-id> \
  --reference-daily /path/to/joinquant_daily.csv \
  --absolute-tolerance 0 --relative-tolerance 0
```

`position_value` is optional for older exports, but keeping it lets the comparator classify
the first divergence as cash/cost, holdings/mark, mixed trade/company-action, or unresolved
accounting path. These are diagnostic buckets, not automatic causal conclusions.

The comparator verifies the local evidence manifest and `daily.parquet` hash, rejects
calendar gaps instead of inner-joining dates, hashes the reference bytes, and reports
the first 20 NAV/cash differences plus a deterministic comparison hash. A mismatch is
expected until company actions, ST/suspension history, execution rules, and fee rounding
are proven equivalent. Diagnose the first divergence chronologically; never tune costs,
dates, or the universe merely to make the final return match.
