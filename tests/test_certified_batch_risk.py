"""Risk reconciliation and RAW rounding; synthetic source fixtures are never production proof."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data_access import DateWindow
from src.research_protocol import RunBlockedError, batch_risk, execution
from src.research_protocol.batch_evidence import verify_certified_batch_evidence
from tests.test_certified_batch_evidence import completed
from tests.test_certified_batch_execution import batch_controller
from tests.test_certified_execution_controller import controller
from tests.test_certified_execution_kernel import MAC, _kernel_inputs


def _quotes():
    return pd.DataFrame(
        {"$volume": 10_000.0, "$amount": 1000.0},
        index=pd.MultiIndex.from_product(
            [pd.date_range("2026-08-01", periods=3), ["000001.SZ"]],
            names=["datetime", "instrument"],
        ),
    )


@pytest.fixture
def case(tmp_path, monkeypatch):
    base = controller.__wrapped__(tmp_path, monkeypatch)
    batch = batch_controller.__wrapped__(base, monkeypatch, tmp_path)
    batch.risk_calculator = lambda request, ledger: batch_risk.recompute_batch_item_risk(
        payload=ledger, request=request, certificate=batch.kwargs["certificate"], quotes=_quotes()
    )
    # This fixture uses an invented source with no liquidity files. Only its quote
    # loader is substituted; actual risk arithmetic, signatures and history are real.
    monkeypatch.setattr(batch_risk, "load_certified_risk_quotes", lambda **k: _quotes())
    return completed.__wrapped__(batch, monkeypatch)


def test_recomputes_every_report_without_execution_or_new_trial(case, monkeypatch):
    before = case.base.registry.verified_snapshot()
    monkeypatch.setattr(
        execution,
        "_execute_verified_kernel",
        lambda **k: pytest.fail("read-only risk must not execute"),
    )
    result = verify_certified_batch_evidence(
        **case.verification, market_session=case.base.kwargs["session"]
    ).to_dict()
    assert result["market_risk_recomputed"] is True
    assert len(result["risk_recomputations"]) == 2
    assert [r["catalogue_index"] for r in result["risk_recomputations"]] == [0, 1]
    assert result["research_ready"] is result["promotion_allowed"] is False
    assert case.base.registry.verified_snapshot() == before


def test_wrong_session_blocked_before_quote_read(case, monkeypatch):
    monkeypatch.setattr(
        batch_risk, "load_certified_risk_quotes", lambda **k: pytest.fail("no market read")
    )
    session = replace(case.base.kwargs["session"], window=DateWindow("2026-08-03", "2026-08-03"))
    with pytest.raises(RunBlockedError, match="scope"):
        verify_certified_batch_evidence(**case.verification, market_session=session)


def test_recorded_but_incorrect_risk_report_is_rejected(tmp_path, monkeypatch):
    base = controller.__wrapped__(tmp_path, monkeypatch)
    batch = batch_controller.__wrapped__(base, monkeypatch, tmp_path)
    # The original fake kernel deliberately records empty risk measurements.
    bad = completed.__wrapped__(batch, monkeypatch)
    monkeypatch.setattr(batch_risk, "load_certified_risk_quotes", lambda **k: _quotes())
    before = base.registry.verified_snapshot()
    with pytest.raises(RunBlockedError, match="risk measurements differ"):
        verify_certified_batch_evidence(**bad.verification, market_session=base.kwargs["session"])
    assert base.registry.verified_snapshot() == before


def _source(rows):
    certificate = SimpleNamespace(
        window=DateWindow("2024-01-02", "2024-01-04"),
        fields=("$volume", "$amount"),
        securities=("000001.SZ",),
        to_dict=lambda: {
            "scope": {
                "session_cutoffs": {d: None for d in ("2024-01-02", "2024-01-03", "2024-01-04")}
            }
        },
    )
    frame = pd.DataFrame(rows, columns=["ts_code", "trade_date", "vol", "amount"])
    session = SimpleNamespace(
        read_sealed_raw_parquet_table=lambda table: (SimpleNamespace(frame=frame),)
    )
    return {"session": session, "certificate": certificate, "window": certificate.window}


def test_raw_loader_matches_float32_engine_and_leaves_missing_sessions_missing():
    args = _source([("000001.SZ", "20240102", 1234.56789, 9876.54321)])
    quotes = batch_risk.load_certified_risk_quotes(**args)
    assert quotes.iloc[0].tolist() == [float(np.float32(1234.56789)), float(np.float32(9876.54321))]
    assert quotes.iloc[1:].isna().all().all()
    assert quotes.shape == (3, 2)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, True, 1e39])
def test_raw_loader_never_repairs_bad_source_numbers(bad):
    with pytest.raises(RunBlockedError):
        batch_risk.load_certified_risk_quotes(**_source([("000001.SZ", "20240102", bad, 10)]))


@pytest.mark.parametrize(
    "rows",
    [
        [("000001.SZ", "20240102", 10, 10)] * 2,
        [("999999.SZ", "20240102", 10, 10)],
    ],
)
def test_raw_loader_rejects_duplicate_or_uncertified_security(rows):
    with pytest.raises(RunBlockedError, match="out-of-scope"):
        batch_risk.load_certified_risk_quotes(**_source(rows))


@MAC
def test_actual_synthetic_certificate_raw_reads_match_original_kernel_risk(tmp_path, monkeypatch):
    session, certificate, contract, artifact, bindings, _ = _kernel_inputs(
        tmp_path, form="func", corporate_action=False, include_verification_bindings=True
    )
    batch_risk.assert_batch_risk_session(session, certificate, bindings["protocol"])
    monkeypatch.setattr(execution, "assert_execution_session_scope", lambda supplied: None)
    result, original_risk = execution._execute_verified_kernel(
        session=session, certificate=certificate, contract=contract, artifact=artifact
    )
    assert result.n_trades > 0
    monkeypatch.setattr(
        execution, "_execute_verified_kernel", lambda **k: pytest.fail("must not rerun strategy")
    )
    request = contract.request
    start = (
        request.warmup_window["start"] if request.warmup_window else request.score_window["start"]
    )
    quotes = batch_risk.load_certified_risk_quotes(
        session=session,
        certificate=certificate,
        window=DateWindow(start, request.score_window["end"]),
    )
    actual = batch_risk.recompute_batch_item_risk(
        payload=result.ledger_payload, request=request, certificate=certificate, quotes=quotes
    )
    assert actual == original_risk.to_dict()
    assert actual["liquidity"] and actual["participation"]


def test_quote_slice_excludes_later_data_and_respects_declared_warmup():
    args = _source(
        [
            ("000001.SZ", "20240102", 100, 200),
            ("000001.SZ", "20240103", 300, 400),
            ("000001.SZ", "20240104", 999999, 999999),
        ]
    )
    args["window"] = DateWindow("2024-01-02", "2024-01-03")
    result = batch_risk.load_certified_risk_quotes(**args)
    assert result.shape == (2, 2)
    assert result["$volume"].tolist() == [100.0, 300.0]


def test_uncertified_fields_refused_before_reading_raw_table():
    args = _source([])
    args["certificate"].fields = ("$close",)
    args["session"].read_sealed_raw_parquet_table = lambda *a: pytest.fail("no source access")
    with pytest.raises(RunBlockedError, match="certified volume"):
        batch_risk.load_certified_risk_quotes(**args)
