# Historical Index-Universe Semantics

QuantFactory captures historical constituents through Tushare `index_weight`, but the
provider field `trade_date` is not treated as a historical publication timestamp.
This distinction is required to prevent a backtest from using a membership change
before it was public.

## What the Sources Establish

The [Tushare `index_weight` contract](https://tushare.pro/document/2?doc_id=96)
describes monthly constituent and weight data sourced from index-company public data.
It returns only `index_code`, `con_code`, `trade_date`, and `weight`; it does not expose
an announcement timestamp, revision identifier, response cap, or historical
availability guarantee.

The [CSI 300 methodology](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000300_Index_Methodology_cn.pdf)
states that regular reviews normally occur in late May and November, take effect on
the trading day after the second Friday of June and December, and are generally
announced two weeks in advance. Temporary changes are announced as early as possible;
some risk-warning removals are normally announced two trading days before effect.
These rules explain the issuer's process, but do not identify the historical
announcement time of every row returned by Tushare.

## Current Runtime Rule

- A sealed snapshot must contain contiguous monthly requests, a causal seed month,
  and weights summing to 100 within the source's four-decimal rounding bound.
- No future snapshot is backfilled. A snapshot older than the current or immediately
  preceding calendar month is rejected.
- Buy eligibility uses the latest captured membership whose provider `trade_date` is
  on or before the signal day, never the execution day's newly observed membership.
- Diagnostics remain `historical_availability=UNVERIFIED`; this path is DEMO-only.

## Requirement for Research Certification

A formal campaign needs immutable issuer evidence for every regular and temporary
change: publication timestamp, effective session, additions/removals, document hash,
and exact provider-code mapping. The resulting effective schedule must reconcile with
the sealed Tushare rows without gaps or unexplained changes. A methodology document or
today's reconstructed history alone cannot satisfy this gate, and the platform does
not invent a fixed lag as a substitute.
