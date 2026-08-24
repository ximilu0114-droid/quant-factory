# Contributing to QuantFactory

QuantFactory prioritizes causal correctness, accounting integrity, and
reproducible evidence over feature breadth. Before changing execution semantics,
read `docs/PLAN.md`, `docs/CORE_INTERFACE_V1.md`, and the relevant ADR.

## Development Setup

```bash
conda env create -f environment.yml
conda run -n quant_factory python -m pip install -e ".[dev]"
```

Keep reusable logic in `src/`; keep `cli/` and Web routes thin. Use Python 3.11,
four-space indentation, type hints, and a 100-character line length.

## Required Checks

```bash
conda run -n quant_factory ruff check src cli tests
conda run -n quant_factory black --check src cli tests
conda run -n quant_factory python -B -m pytest -q
```

Add `tests/test_*.py` regressions for date boundaries, A-share execution rules,
leakage, accounting, and fail-closed behavior. Local-data tests must use the
`integration` marker.

## Pull Requests

Use subjects such as `M3: verify evidence reconstruction` or `web: improve
result navigation`. Explain the rationale, affected phase/protocol, tests, and
known limitations. Include screenshots for Web/report changes. Never introduce
an unstated default that affects dates, universe, costs, risk, or promotion.
