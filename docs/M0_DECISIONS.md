# M0 User Decision Sheet

> Status: campaign template (`TBD-USER`) — this file records per-campaign questions.
> Its undecided values do not mean the M0 engineering gate is unfinished, and this file
> is not a signed `ResearchProtocol` that can unlock `RESEARCH` runs.

The protocol's `author` field and SHA-256 content hash provide provenance and
tamper evidence only. They are not identity authentication or a cryptographic
approval signature; a later promotion gate must verify a separate owner approval
credential whose key is not stored in this repository.

## 1. Per-Campaign Research Question

There is no platform-wide default universe or benchmark to approve. Before one
formal campaign is sealed, record that campaign's:

- asset scope and exclusions (boards, ST, newly listed, suspended, delisted);
- point-in-time universe rule (recommended starting point: historical CSI 300
  constituents rather than today's fixed list);
- benchmark code, price/total-return treatment, and risk-free series;

Holding and rebalance behavior belong to each immutable `StrategyArtifact`, not
to this platform decision sheet. Initial capital is likewise explicit per run;
capacity evaluation sweeps multiple capital scenarios instead of asking the
owner for one global AUM.

The owner confirmed on 2026-08-17 that Tushare `000300.SH` maps to the CSI 300
price index with no dividend reinvestment, and accepted a `0.0051` point tolerance
against the captured official two-decimal series. This is a reusable semantics
mapping, not a platform-wide default benchmark. The content-hashed, explicitly
unauthenticated record is
`data/protocols/decisions/benchmark-000300-price-v1.json`; a formal campaign must
still select its own benchmark and use role-separated approval for promotion.

The repository owner accepted the custom `DailyBacktestRunner` as the sole execution
and accounting kernel on 2026-08-16; Qlib remains the storage/feature layer and base
exchange interface. The executable 13-scenario M2 matrix supports this architecture
choice. External-platform comparison is an optional owner-side audit outside
QuantFactory, not a project gate. See
[`ADR-0001`](adr/0001-retain-a-share-daily-runner.md).

## 2. Execution, Costs, and Risk

For each formal campaign, provide or approve:

- broker commission rate and minimum commission;
- base slippage and stressed slippage/impact multiplier;
- gross exposure, single-name weight, daily/annual turnover, minimum average
  daily turnover, and maximum volume participation;
- signal decision time and next executable price convention.

Statutory fees must be date-versioned rather than treated as user preferences.
The current runner models the 2023-08-28 securities stamp-tax reduction and the
2022-04-29 transfer-fee reduction. Exchange handling/regulatory fees still need
an explicit decision on whether the supplied broker commission is all-in.
Ordinary individual-account dividend-tax semantics and the remaining execution-data
gap are documented in
[`INDIVIDUAL_ACCOUNT_SEMANTICS.md`](INDIVIDUAL_ACCOUNT_SEMANTICS.md); the platform must
not replace FIFO deferred tax with a fixed percentage.

## 3. Experiment and Promotion Gates

Trial budget, family size, wall-clock budget, significance level, statistical
power, Walk-forward/CPCV thresholds, parameter-plateau threshold, and locked-OOS
effective sample size remain undecided. They should be calibrated from the
registered strategy family's declared data and timing dependencies;
the repository must not invent them as defaults.

## 4. Locked OOS and Vault

The legacy shared cache cannot become a credible locked set after the fact. It may be
used only as `DEMO`, and a `DEMO` run has no locked OOS boundary. Each future formal
`ResearchProtocol`/research campaign chooses its complete train/valid/locked partition
before sealing; the partition is immutable once sealed, and a different window requires
a new or cloned campaign. Historical data already visible to development cannot be
retroactively represented as untouched OOS or as a sealed snapshot.
The repository has an append-only hash-chain SQLite audit trail and locked-vault
reserve/seal/status management skeleton. That admin API still cannot read/evaluate data;
a separate evaluator package now provides owner-signed, at-most-once access, a canonical
frozen-strategy/decision-policy entry that reuses the existing Runner, and signed receipts.
Physical independent deployment remains a campaign blocker.

M1 now has a complete infrastructure path from allowlisted Tushare requests to a sealed
DEV session. Tushare Pro is the sole upstream market-data provider. Ten endpoints that
are either documented at `<=2100` points or explicitly account-tested within the project
policy are statically
allowlisted before network access; default `--tables all` plans eight, including
`suspend_d` and `dividend`, while the
parameterized `index_weight` and `index_daily` remain explicit. Requests are rate-limited across this
project's processes. The production HTTPS adapter denies redirects and content decoding,
embeds each exact JSON response body in the corresponding unmerged DataFrame Parquet
shard, and binds request/body/Parquet hashes. Each body is re-parsed and compared with the
stored DataFrame before publication, then reverified by sealed reads. Shards are converted into a fresh Qlib tree and
atomically published with a canonical manifest and full object hashes. The production
entry point is `cli.data publish-snapshot`; backtest, generation-with-backtest,
optimization, and P5 CLIs can select a published snapshot and persist its ID, manifest
hash, and authorized window. Selection failure never falls back to legacy data. Legacy
raw pull/`convert()` remain blocked and the legacy cache cannot be sealed.

This closes the M1 platform engineering gate; it does not research-certify every snapshot.
New production captures preserve the identity-encoded HTTPS JSON body, but old snapshots are
not retroactively certified; the 2026-08-12 real checkpoint therefore
retains its raw-response blocker. The information watermark conservatively uses the actual Shanghai-market
receipt date. Official daily limit prices now flow through snapshot conversion into the
execution rules, and publication emits a basic machine-readable coverage summary. The
backtest consumer now authorizes and merges the sealed stock-basic shards, distinguishing
active, not-yet-listed, delisted, and unexplained no-quote rows; a known delisted holding
without a terminal event fails closed. Explicit `index_weight` requests now produce a
sealed, schedule-hashed point-in-time index universe used by backtest, generation,
optimization, and P5 without a static-pool fallback. No default index is selected. The
planning-only discovery command can obtain the historical constituent union before the
market-data request plan is built, but its create-only artifact is never accepted as research
data: final snapshot publication repeats the weight requests and fails if the pool omitted a
returned constituent. A real 2020-01-01 through 2026-08-14 CSI 300 planning run observed 493
unique constituents across 81 monthly requests; it did not choose or seal campaign dates. The
provider's historical availability timing and monthly completeness remain unverified,
so this path is still DEMO-only. A real 10-stock, 2024–2025 immutable DEV snapshot was
published and fully hash-verified on 2026-08-12; this validates the transport/storage
pipeline, not point-in-time or completeness semantics. The sealed dividend ledger and
same-snapshot RAW market/factor reconciliation are diagnostic-only and remain
`DEMO/UNVERIFIED`; a cross-snapshot full-row fingerprint diff records additions and
disappearances without interpreting them as revisions or cancellations. These paths never post
cash, shares, pay-date receipts, or account-specific taxes to `DailyBacktestRunner`.
Explicit `index_daily` capture can produce a manifest-bound, SSE-calendar-aligned benchmark series
for the backtest evidence bundle, but no default is selected and price-versus-total-return/dividend
meaning is not inferred from the provider API. An optional evidence-bound attestation now hashes an
issuer methodology, provider-code mapping, and complete independent official level series, then
compares every session using an owner-supplied point tolerance. A successful comparison remains
`DEMO` until the owner approves the evidence meaning and benchmark selection; it also does not prove
historical availability or provider completeness. See `docs/BENCHMARK_SEMANTICS.md`.
Exact sealed `suspend_d` S/R events now drive nullable market-state classification and
execution blocking; absent rows remain unknown because the provider publishes no response-cap
or completeness contract. Executable corporate-action accounting, certified benchmark return
basis, point-in-time field availability, and provider revision semantics/certification are still absent.
DEV snapshots are reusable content across campaigns with each read re-authorized by the current
protocol; only the future LOCKED vault is campaign-bound.

Choose one isolation level:

1. **Strong (recommended):** evaluator under a separate OS identity/service,
   separate API credential, encrypted external vault, and one-time evidence-only
   interface. The development/AI process never receives the vault path or key.
2. **Logical only:** encrypted directory under the same user. This is useful for
   accidental-access prevention but does **not** satisfy a formal campaign's strict
   locked-OOS isolation requirement.

For each future formal campaign, confirm the complete train/valid/locked partition and
minimum effective sample count, plus vault location, encryption/key custody, and
authorized human evaluator identity. Ordinary backtest `start/end` remains a per-run
selection and does not require a locked OOS boundary.

The M0 platform engineering gate is passed. A particular formal campaign remains
unauthorized until it seals its own research settings, benchmark, universe, complete
partition, and independently isolated evaluator/vault credentials. That campaign state
does not reopen the completed platform stage.

## 5. Product Boundary

Confirmed by the repository owner: single user, local-only Web UI, no broker
connection, no real orders, and no required live, forward-performance, or external
fidelity-validation stage. The existing no-order forward code is an optional diagnostic
only and may be left unused. Any change requires a new protocol version.

M8 now has an append-only no-order observation ledger and a persistent local Web job
registry. A live decision is immutable on its signal session and may be replayed only
after the next SSE session's sealed data arrives. On 2026-08-17 the owner removed all
real-session waiting requirements: forward observation is optional diagnostic evidence
and never blocks export. Any owner-side platform comparison is outside QuantFactory and
is not tracked as a project gate.
No broker credentials or order submission adapter exist. A direct-exec process adapter can confirm cancellation after
reaping its process group; existing thread-backed Web work has not migrated and therefore
still remains `cancel_requested` when termination cannot be proved.
