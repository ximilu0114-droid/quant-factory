# Core Execution Interface v1

`quantfactory.core-execution.v1` freezes the reusable boundary shared by CLI,
optimization, services, and the future local Web UI. Its canonical SHA-256 is
`a50ea683a204f3df9ddbee0a295b70ef60031d07551911b182af78690352db04`.
Changing a field or its meaning requires a new version and contract hash.

## Stable Inputs and Outputs

The core accepts a `DevDataSession`, strategy, explicit run dates, universe,
initial cash, and execution policy. A sealed run emits the result, ledger,
summary, run manifest, evidence manifest, and replay hash. Strategies decide
their own lookback, rebalance frequency, holding period, and target weights;
the platform does not invent those choices.

## Frozen Conservative Defaults

- Signal at close, execute at next open, using adjusted prices for signals and
  raw prices for orders/accounting.
- Commission `0.00015`, minimum CNY 5; historical stamp tax and transfer fee.
- Slippage `0.001`, no invented impact, 10% previous-day-volume cap, 100-share
  standard lot rules.
- Unknown ST state blocks execution. Missing/ambiguous market state remains
  non-tradable.
- Company actions default to `strict`: an unresolved factor change stops the
  run. `factor_receivable` remains an explicit `DEMO` approximation only.
- A stale holding mark stops the run after 20 sessions.

## Data-Quality Decisions

Missing `stk_limit.pre_close` is not actionable when the same session is
already proven non-tradable by lifecycle or sealed suspension evidence.
Provider-observed limit prices remain authoritative; an executable session
without either provider or daily reference remains blocked.

The current Tushare evidence cannot prove the 298-session `000792.SZ` quote
gap or resolve the same-day `S/R` conflict for `688005.SH`; both remain
explicitly unknown. Dividend data contains many well-dated implemented rows,
but provider history completeness, revisions, holding-period tax, fractional
shares, and delivery rules are not proven. The core therefore does not convert
those rows into account cash or shares automatically.

All explicit overrides are allowed only when recorded in the run recipe and
evidence hash; they never mutate this v1 default contract.
