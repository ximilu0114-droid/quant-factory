# ADR-0001: Retain the A-Share Daily Runner

- Status: Accepted
- Decision date: 2026-08-16
- Owner decision: retain the current architecture when it provides the more complete,
  faithful A-share simulation; Web UI and feature breadth do not take priority over accuracy.

## Context

QuantFactory needs auditable daily A-share simulation, including next-open causality,
account-level T+1, board/date-specific price limits, suspension and missing-data states,
100-share lots, partial fills, historical statutory fees, and explicit company-action
accounting. Qlib remains valuable for immutable feature storage and expression access.

Qlib officially supports loosely coupled custom portfolio strategies and exchanges, and its
standard workflow exposes a generic `SimulatorExecutor` plus configurable deal price, limit,
and cost parameters ([strategy documentation](https://qlib.readthedocs.io/en/latest/component/strategy.html),
[official workflow example](https://github.com/microsoft/qlib/blob/main/examples/workflow_by_code.py),
[executor source](https://github.com/microsoft/qlib/blob/main/qlib/backtest/executor.py)). This
means Qlib can host custom execution behavior; it does not by itself certify QuantFactory's
project-specific A-share contracts. Migrating would therefore replace a tested event loop
without removing the need to implement and verify those contracts.

## Decision

`DailyBacktestRunner` is the sole portfolio execution and accounting kernel.
Qlib is retained for data storage, feature/expression access, and the base exchange interface;
production research paths must not invoke Qlib's native `SimulatorExecutor`.

The default `ResearchProtocol.backtest_kernel` is fixed to `self_built`. A future change is an
architecture migration requiring a superseding ADR, equivalent gold scenarios, independent
revalidation evidence, and a new protocol version—not a per-run option.

## Evidence and Consequences

The executable M2 matrix currently covers 13 non-cancelling scenarios. The 2026-08-16
checkpoint produced runner source hash `296ede4f…19fc7` and engineering report hash
`fc7fed0d…8252`; run `pytest -q tests/test_m2_gold_scenarios.py tests/test_m2_engineering_gate.py`
to regenerate the current evidence.

This decision reduces semantic duplication and keeps one deterministic ledger, but the project
owns maintenance of the A-share simulator. It does not certify market-data completeness,
company-action sources, or suspension-history completeness. An owner may compare results with
an external platform, but that comparison is outside QuantFactory and is not a project gate.
