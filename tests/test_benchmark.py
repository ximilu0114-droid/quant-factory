from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.data_access import DateWindow, DevDataSession
from src.data_layer import benchmark as benchmark_module
from src.data_layer.benchmark import (
    BenchmarkDataError,
    attest_benchmark_semantics,
    bind_owner_benchmark_semantics_approval,
    load_sealed_benchmark_series,
)

SHA = "a" * 64
AVAILABLE_AT = datetime(2026, 8, 11, tzinfo=UTC)
WINDOW = DateWindow("2024-01-02", "2024-01-03")


def _index_frame(*, reverse: bool = False) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "ts_code": ["000300.SH", "000300.SH"],
            "trade_date": ["20240102", "20240103"],
            "open": [10.0, 10.2],
            "high": [10.8, 10.9],
            "low": [9.8, 10.0],
            "close": [10.5, 10.7],
            "pre_close": [10.0, 10.5],
            "change": [0.5, 0.2],
            "pct_chg": [5.0, 1.9],
            "vol": [100.0, 120.0],
            "amount": [1000.0, 1200.0],
        },
        columns=benchmark_module._INDEX_DAILY_COLUMNS,
    )
    return frame.iloc[::-1].reset_index(drop=True) if reverse else frame


def _index_shard(*, reverse: bool = False, semantics: dict[str, str] | None = None):
    params = {
        "ts_code": "000300.SH",
        "start_date": "20240102",
        "end_date": "20240103",
        "fields": benchmark_module._INDEX_DAILY_FIELDS,
    }
    relative_path = "index_daily/request-000001.parquet"
    payload = [
        {
            "endpoint": "index_daily",
            "sequence": 1,
            "params": params,
            "relative_path": relative_path,
        }
    ]
    return SimpleNamespace(
        relative_path=relative_path,
        source="tushare.index_daily",
        request={
            "endpoint": "index_daily",
            "params": params,
            "capture_format": benchmark_module._CAPTURE_FORMAT,
            "endpoint_sequence": 1,
            "endpoint_request_count": 1,
            "endpoint_plan_hash": benchmark_module._request_payload_hash(payload),
            "benchmark_semantics": (
                dict(benchmark_module._BENCHMARK_SEMANTICS) if semantics is None else semantics
            ),
        },
        available_at=AVAILABLE_AT,
        frame=_index_frame(reverse=reverse),
    )


def _calendar_shard(*, dates: tuple[str, ...] = ("20240102", "20240103")):
    params = {
        "exchange": "SSE",
        "start_date": "20240102",
        "end_date": "20240103",
        "is_open": "1",
        "fields": benchmark_module._TRADE_CAL_FIELDS,
    }
    relative_path = "trade_cal/request-000001.parquet"
    payload = [
        {
            "endpoint": "trade_cal",
            "sequence": 1,
            "params": params,
            "relative_path": relative_path,
        }
    ]
    return SimpleNamespace(
        relative_path=relative_path,
        source="tushare.trade_cal",
        request={
            "endpoint": "trade_cal",
            "params": params,
            "capture_format": benchmark_module._CAPTURE_FORMAT,
            "endpoint_sequence": 1,
            "endpoint_request_count": 1,
            "endpoint_plan_hash": benchmark_module._request_payload_hash(payload),
        },
        frame=pd.DataFrame(
            {
                "exchange": ["SSE"] * len(dates),
                "cal_date": list(dates),
                "is_open": [1] * len(dates),
                "pretrade_date": [""] * len(dates),
            },
            columns=benchmark_module._TRADE_CAL_COLUMNS,
        ),
    )


def _session(
    monkeypatch: pytest.MonkeyPatch,
    *,
    index_shards: tuple[object, ...] = (),
    calendar_shards: tuple[object, ...] = (),
) -> DevDataSession:
    session = object.__new__(DevDataSession)
    object.__setattr__(session, "raw_permit", SimpleNamespace(snapshot_manifest_hash=SHA))
    object.__setattr__(session, "qlib_permit", SimpleNamespace(snapshot_manifest_hash=SHA))
    object.__setattr__(session, "context", SimpleNamespace(snapshot_id="benchmark-snapshot"))
    object.__setattr__(session, "window", WINDOW)

    def read(_self, table: str):
        if table == "index_daily":
            return index_shards
        if table == "trade_cal":
            return calendar_shards
        return ()

    monkeypatch.setattr(DevDataSession, "read_sealed_raw_parquet_table", read)
    return session


def _write_owner_approval(
    path: Path,
    benchmark,
    **overrides: object,
) -> Path:
    attestation = benchmark.semantics_attestation
    assert attestation is not None
    body: dict[str, object] = {
        "schema_version": "quantfactory.owner-benchmark-semantics-approval.v1",
        "decision_id": "owner-benchmark-test-v1",
        "approved_by": "repository_owner",
        "approved_on": "2026-08-17",
        "provider_index_code": attestation.provider_index_code,
        "official_index_code": attestation.official_index_code,
        "return_basis": attestation.return_basis,
        "dividend_treatment": attestation.dividend_treatment,
        "evidence_manifest_hash": attestation.evidence_manifest_hash,
        "semantics_attestation_hash": attestation.attestation_hash,
        "allowed_absolute_error": attestation.allowed_absolute_error,
        "scope": "SEMANTICS_MAPPING_AND_TOLERANCE_ONLY",
        "authentication": "OWNER_EXPLICIT_CONFIRMATION_RECORDED_BY_CODEX_UNAUTHENTICATED",
    }
    body.update(overrides)
    approval_hash = hashlib.sha256(
        json.dumps(
            body,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    path.write_text(
        json.dumps({**body, "approval_hash": approval_hash}, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _loaded_benchmark(monkeypatch: pytest.MonkeyPatch):
    return load_sealed_benchmark_series(
        _session(
            monkeypatch,
            index_shards=(_index_shard(),),
            calendar_shards=(_calendar_shard(),),
        ),
        "000300.SH",
    )


def _write_semantics_evidence(
    root: Path,
    *,
    provider_index_code: str = "000300.SH",
    official_index_code: str = "000300",
    return_basis: str = "PRICE_INDEX",
    dividend_treatment: str = "NOT_REINVESTED",
    rows: tuple[tuple[str, float], ...] = (
        ("2024-01-02", 10.5),
        ("2024-01-03", 10.7),
    ),
) -> dict[str, object]:
    root.mkdir(mode=0o700)
    files = {
        "methodology": ("methodology.pdf", b"official methodology test fixture\n"),
        "provider_mapping": ("provider-mapping.html", b"provider mapping test fixture\n"),
        "reference_series": (
            "reference.csv",
            (
                "official_index_code,trade_date,close\n"
                + "".join(
                    f"{official_index_code},{trade_day},{close:.17g}\n" for trade_day, close in rows
                )
            ).encode("utf-8"),
        ),
    }
    artifacts = {}
    for name, (relative_path, payload) in files.items():
        (root / relative_path).write_bytes(payload)
        artifacts[name] = {
            "relative_path": relative_path,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "source_uri": f"https://example.test/{relative_path}",
        }
    evidence = {
        "schema_version": benchmark_module._SEMANTICS_EVIDENCE_SCHEMA,
        "provider_index_code": provider_index_code,
        "official_index_code": official_index_code,
        "official_index_name": "沪深300指数",
        "issuer": "中证指数有限公司",
        "return_basis": return_basis,
        "dividend_treatment": dividend_treatment,
        "artifacts": artifacts,
    }
    (root / "evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    return evidence


def test_loader_sorts_provider_rows_and_hashes_the_replay_series(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forward = load_sealed_benchmark_series(
        _session(
            monkeypatch,
            index_shards=(_index_shard(),),
            calendar_shards=(_calendar_shard(),),
        ),
        "000300.sh",
    )
    reverse = load_sealed_benchmark_series(
        _session(
            monkeypatch,
            index_shards=(_index_shard(reverse=True),),
            calendar_shards=(_calendar_shard(),),
        ),
        "000300.SH",
    )

    assert forward.close_series().tolist() == [10.5, 10.7]
    assert forward.series_hash == reverse.series_hash
    assert forward.first_available_at == AVAILABLE_AT
    assert forward.diagnostics()["return_basis"] == "UNVERIFIED_PRICE_OR_TOTAL_RETURN"


def test_loader_rejects_missing_or_extra_sse_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _session(
        monkeypatch,
        index_shards=(_index_shard(),),
        calendar_shards=(_calendar_shard(dates=("20240102",)),),
    )

    with pytest.raises(BenchmarkDataError, match="不完全对齐"):
        load_sealed_benchmark_series(session, "000300.SH")


def test_loader_rejects_semantics_or_request_hash_tampering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_semantics = _index_shard(semantics={"trust": "RESEARCH"})
    session = _session(
        monkeypatch,
        index_shards=(bad_semantics,),
        calendar_shards=(_calendar_shard(),),
    )
    with pytest.raises(BenchmarkDataError, match="benchmark_semantics"):
        load_sealed_benchmark_series(session, "000300.SH")

    bad_hash = _index_shard()
    bad_hash.request["endpoint_plan_hash"] = "b" * 64
    session = _session(
        monkeypatch,
        index_shards=(bad_hash,),
        calendar_shards=(_calendar_shard(),),
    )
    with pytest.raises(BenchmarkDataError, match="endpoint_plan_hash"):
        load_sealed_benchmark_series(session, "000300.SH")


def test_loader_rejects_incomplete_trade_calendar_request_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calendar = _calendar_shard()
    calendar.request["params"]["start_date"] = "20240103"
    session = _session(
        monkeypatch,
        index_shards=(_index_shard(),),
        calendar_shards=(calendar,),
    )

    with pytest.raises(BenchmarkDataError, match="越出 request 窗口"):
        load_sealed_benchmark_series(session, "000300.SH")


def test_loader_rejects_legacy_session_and_missing_index_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _session(monkeypatch, calendar_shards=(_calendar_shard(),))
    with pytest.raises(BenchmarkDataError, match="不含 index_daily"):
        load_sealed_benchmark_series(session, "000300.SH")

    object.__setattr__(session, "raw_permit", SimpleNamespace(snapshot_manifest_hash=None))
    with pytest.raises(BenchmarkDataError, match="sealed DEV snapshot"):
        load_sealed_benchmark_series(session, "000300.SH")


def test_semantics_attestation_binds_documents_and_full_reference_series(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    benchmark = _loaded_benchmark(monkeypatch)
    evidence_dir = tmp_path / "evidence"
    _write_semantics_evidence(evidence_dir)

    attested = attest_benchmark_semantics(
        benchmark,
        evidence_dir=evidence_dir,
        max_absolute_error=0.0,
    )
    repeated = attest_benchmark_semantics(
        benchmark,
        evidence_dir=evidence_dir,
        max_absolute_error=0.0,
    )

    assert benchmark.semantics_attestation is None
    assert attested.semantics_attestation is not None
    assert attested.semantics_attestation.attestation_hash == (
        repeated.semantics_attestation.attestation_hash
    )
    assert attested.semantics_attestation.matched_session_count == 2
    assert attested.optimization_identity()["return_basis"] == "PRICE_INDEX"
    assert attested.optimization_identity()["dividend_treatment"] == "NOT_REINVESTED"
    assert attested.diagnostics()["trust"] == "DEMO_SEMANTICS_EVIDENCE_MATCHED"
    assert attested.research_ready is False
    assert "benchmark_price_or_total_return_basis_unverified" not in attested.research_blockers
    assert "benchmark_semantics_evidence_requires_owner_approval" in attested.research_blockers
    with pytest.raises(BenchmarkDataError, match="已绑定"):
        attest_benchmark_semantics(
            attested,
            evidence_dir=evidence_dir,
            max_absolute_error=0.0,
        )


def test_owner_approval_binds_exact_attestation_without_claiming_campaign_selection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    benchmark = _loaded_benchmark(monkeypatch)
    evidence_dir = tmp_path / "evidence"
    _write_semantics_evidence(evidence_dir)
    attested = attest_benchmark_semantics(
        benchmark,
        evidence_dir=evidence_dir,
        max_absolute_error=0.0,
    )
    approval_path = _write_owner_approval(tmp_path / "owner-approval.json", attested)

    approved = bind_owner_benchmark_semantics_approval(
        attested,
        approval_path=approval_path,
    )

    assert approved.diagnostics()["trust"] == "DEMO_SEMANTICS_OWNER_CONFIRMED"
    assert approved.semantics_owner_approval is not None
    assert (
        approved.optimization_identity()["semantics_owner_approval_hash"]
        == approved.semantics_owner_approval.approval_hash
    )
    assert "benchmark_semantics_evidence_requires_owner_approval" not in (
        approved.research_blockers
    )
    assert "owner_benchmark_selection_not_bound_here" in approved.research_blockers
    assert approved.research_ready is False
    with pytest.raises(BenchmarkDataError, match="已绑定 owner"):
        bind_owner_benchmark_semantics_approval(approved, approval_path=approval_path)


def test_owner_approval_rejects_unattested_or_mismatched_record(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    benchmark = _loaded_benchmark(monkeypatch)
    with pytest.raises(BenchmarkDataError, match="只能绑定已验证"):
        bind_owner_benchmark_semantics_approval(
            benchmark,
            approval_path=tmp_path / "missing.json",
        )

    evidence_dir = tmp_path / "evidence"
    _write_semantics_evidence(evidence_dir)
    attested = attest_benchmark_semantics(
        benchmark,
        evidence_dir=evidence_dir,
        max_absolute_error=0.0,
    )
    mismatch = _write_owner_approval(
        tmp_path / "mismatch.json",
        attested,
        allowed_absolute_error=0.01,
    )
    with pytest.raises(BenchmarkDataError, match="attestation 不一致"):
        bind_owner_benchmark_semantics_approval(attested, approval_path=mismatch)


def test_semantics_attestation_accepts_exact_official_csi_json_response(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    benchmark = _loaded_benchmark(monkeypatch)
    evidence_dir = tmp_path / "evidence"
    evidence = _write_semantics_evidence(evidence_dir)
    response = {
        "code": "200",
        "msg": "Success",
        "data": [
            {"tradeDate": "20240102", "indexCode": "000300", "close": 10.5},
            {"tradeDate": "20240103", "indexCode": "000300", "close": 10.7},
        ],
        "success": True,
    }
    payload = json.dumps(response, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    reference_path = evidence_dir / "reference.csv"
    reference_path.write_bytes(payload)
    evidence["artifacts"]["reference_series"]["sha256"] = hashlib.sha256(payload).hexdigest()
    (evidence_dir / "evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )

    attested = attest_benchmark_semantics(
        benchmark,
        evidence_dir=evidence_dir,
        max_absolute_error=0.0,
    )

    assert attested.semantics_attestation is not None
    assert attested.semantics_attestation.matched_session_count == 2


@pytest.mark.parametrize(
    ("response_update", "message"),
    [
        ({"code": "500"}, "返回失败"),
        ({"data": []}, "非空数组"),
        (
            {"data": [{"tradeDate": "20240102", "indexCode": "H00300", "close": 10.5}]},
            "错误指数代码",
        ),
    ],
)
def test_official_csi_json_reference_fails_closed(
    response_update: dict[str, object],
    message: str,
) -> None:
    response = {
        "code": "200",
        "msg": "Success",
        "data": [{"tradeDate": "20240102", "indexCode": "000300", "close": 10.5}],
        "success": True,
    }
    response.update(response_update)

    with pytest.raises(BenchmarkDataError, match=message):
        benchmark_module._validated_reference_series(
            json.dumps(response).encode("utf-8"),
            official_index_code="000300",
        )


@pytest.mark.parametrize(
    ("provider_code", "return_basis", "dividend_treatment", "message"),
    [
        ("000905.SH", "PRICE_INDEX", "NOT_REINVESTED", "代码不一致"),
        ("000300.SH", "PRICE_INDEX", "GROSS_REINVESTED", "组合不一致"),
        ("000300.SH", "UNKNOWN", "NOT_REINVESTED", "return_basis"),
    ],
)
def test_semantics_attestation_rejects_identity_or_meaning_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider_code: str,
    return_basis: str,
    dividend_treatment: str,
    message: str,
) -> None:
    evidence_dir = tmp_path / "evidence"
    _write_semantics_evidence(
        evidence_dir,
        provider_index_code=provider_code,
        return_basis=return_basis,
        dividend_treatment=dividend_treatment,
    )

    with pytest.raises(BenchmarkDataError, match=message):
        attest_benchmark_semantics(
            _loaded_benchmark(monkeypatch),
            evidence_dir=evidence_dir,
            max_absolute_error=0.0,
        )


def test_semantics_attestation_requires_complete_ordered_reference_and_explicit_tolerance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    benchmark = _loaded_benchmark(monkeypatch)
    missing_dir = tmp_path / "missing"
    _write_semantics_evidence(missing_dir, rows=(("2024-01-02", 10.5),))
    with pytest.raises(BenchmarkDataError, match="交易日不完全一致"):
        attest_benchmark_semantics(
            benchmark,
            evidence_dir=missing_dir,
            max_absolute_error=0.0,
        )

    reverse_dir = tmp_path / "reverse"
    _write_semantics_evidence(
        reverse_dir,
        rows=(("2024-01-03", 10.7), ("2024-01-02", 10.5)),
    )
    with pytest.raises(BenchmarkDataError, match="严格递增"):
        attest_benchmark_semantics(
            benchmark,
            evidence_dir=reverse_dir,
            max_absolute_error=0.0,
        )

    mismatch_dir = tmp_path / "mismatch"
    _write_semantics_evidence(
        mismatch_dir,
        rows=(("2024-01-02", 10.5), ("2024-01-03", 10.71)),
    )
    with pytest.raises(BenchmarkDataError, match="超出显式容差"):
        attest_benchmark_semantics(
            benchmark,
            evidence_dir=mismatch_dir,
            max_absolute_error=0.009,
        )
    accepted = attest_benchmark_semantics(
        benchmark,
        evidence_dir=mismatch_dir,
        max_absolute_error=0.011,
    )
    assert accepted.semantics_attestation is not None
    assert accepted.semantics_attestation.max_observed_absolute_error == pytest.approx(0.01)

    for invalid in (True, -1.0, float("inf"), float("nan")):
        with pytest.raises(BenchmarkDataError, match="有限非负数"):
            attest_benchmark_semantics(
                benchmark,
                evidence_dir=mismatch_dir,
                max_absolute_error=invalid,
            )


def test_semantics_attestation_rejects_document_tamper_and_symlink(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    benchmark = _loaded_benchmark(monkeypatch)
    tampered_dir = tmp_path / "tampered"
    _write_semantics_evidence(tampered_dir)
    (tampered_dir / "methodology.pdf").write_bytes(b"tampered")
    with pytest.raises(BenchmarkDataError, match="SHA-256"):
        attest_benchmark_semantics(
            benchmark,
            evidence_dir=tampered_dir,
            max_absolute_error=0.0,
        )

    symlink_dir = tmp_path / "symlink"
    evidence = _write_semantics_evidence(symlink_dir)
    external = tmp_path / "external.pdf"
    external.write_bytes(b"external")
    methodology = symlink_dir / "methodology.pdf"
    methodology.unlink()
    methodology.symlink_to(external)
    evidence["artifacts"]["methodology"]["sha256"] = hashlib.sha256(
        external.read_bytes()
    ).hexdigest()
    (symlink_dir / "evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    with pytest.raises(BenchmarkDataError, match="symlink"):
        attest_benchmark_semantics(
            benchmark,
            evidence_dir=symlink_dir,
            max_absolute_error=0.0,
        )


def test_semantics_attestation_rejects_duplicate_json_keys_and_path_escape(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    benchmark = _loaded_benchmark(monkeypatch)
    duplicate_dir = tmp_path / "duplicate"
    _write_semantics_evidence(duplicate_dir)
    (duplicate_dir / "evidence.json").write_text(
        '{"schema_version":"one","schema_version":"two"}',
        encoding="utf-8",
    )
    with pytest.raises(BenchmarkDataError, match="重复 key"):
        attest_benchmark_semantics(
            benchmark,
            evidence_dir=duplicate_dir,
            max_absolute_error=0.0,
        )

    escaped_dir = tmp_path / "escaped"
    evidence = _write_semantics_evidence(escaped_dir)
    evidence["artifacts"]["methodology"]["relative_path"] = "../methodology.pdf"
    (escaped_dir / "evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    with pytest.raises(BenchmarkDataError, match="受限相对路径"):
        attest_benchmark_semantics(
            benchmark,
            evidence_dir=escaped_dir,
            max_absolute_error=0.0,
        )
