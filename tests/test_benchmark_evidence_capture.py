from __future__ import annotations

import json
import stat
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from cli import data as data_cli
from src.data_access import DateWindow
from src.data_layer import benchmark_evidence as capture_module
from src.data_layer.benchmark import (
    BenchmarkDataError,
    BenchmarkLevelObservation,
    SealedBenchmarkSeries,
    attest_benchmark_semantics,
)
from src.data_layer.benchmark_evidence import capture_official_csi_benchmark_evidence


def _benchmark(index_code: str = "000300.SH") -> SealedBenchmarkSeries:
    closes = (4709.92, 4698.72) if index_code == "H00300.CSI" else (3386.35, 3378.30)
    return SealedBenchmarkSeries(
        snapshot_id="sealed-csi300",
        manifest_hash="a" * 64,
        authorized_window=DateWindow("2024-01-02", "2024-01-03"),
        index_code=index_code,
        observations=(
            BenchmarkLevelObservation(date(2024, 1, 2), closes[0], closes[0]),
            BenchmarkLevelObservation(date(2024, 1, 3), closes[1], closes[0]),
        ),
        first_available_at=datetime(2026, 8, 17, tzinfo=UTC),
        last_available_at=datetime(2026, 8, 17, tzinfo=UTC),
        series_hash="b" * 64,
    )


def _official_response(
    *,
    official_code: str = "000300",
    dates: tuple[str, ...] = ("20240102", "20240103"),
) -> bytes:
    closes = (4709.92, 4698.72) if official_code == "H00300" else (3386.35, 3378.30)
    return json.dumps(
        {
            "code": "200",
            "msg": "Success",
            "data": [
                {
                    "tradeDate": trade_date,
                    "indexCode": official_code,
                    "close": closes[index],
                }
                for index, trade_date in enumerate(dates)
            ],
            "success": True,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _install_fetcher(
    monkeypatch: pytest.MonkeyPatch,
    *,
    response: bytes | None = None,
) -> list[str]:
    calls: list[str] = []

    def fake_fetch(url: str, *, allowed_media_types: frozenset[str]) -> bytes:
        calls.append(url)
        if "factsheet.pdf" in url:
            assert allowed_media_types == frozenset({"application/pdf"})
            return b"%PDF-1.7\nofficial factsheet\n"
        if "tushare.pro" in url:
            assert allowed_media_types == frozenset({"text/html"})
            return b"<html>official Tushare index_daily documentation</html>"
        assert allowed_media_types == frozenset({"application/json"})
        return response if response is not None else _official_response()

    monkeypatch.setattr(capture_module, "_fetch_https_bytes", fake_fetch)
    return calls


def test_capture_publishes_read_only_exact_response_evidence_and_attests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls = _install_fetcher(monkeypatch)
    target = tmp_path / "csi300-evidence"

    captured = capture_official_csi_benchmark_evidence(
        _benchmark(),
        output_dir=target,
    )

    assert captured.root == target
    assert captured.session_count == 2
    assert captured.max_observed_absolute_error == pytest.approx(0.0)
    assert len(calls) == 3
    assert "startDate=20240102" in calls[-1]
    assert "endDate=20240103" in calls[-1]
    assert {path.name for path in target.iterdir()} == {
        "000300-factsheet.pdf",
        "tushare-index-daily.html",
        "000300-official-levels.json",
        "evidence.json",
    }
    assert stat.S_IMODE(target.stat().st_mode) == 0o500
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o400 for path in target.iterdir())

    attested = attest_benchmark_semantics(
        _benchmark(),
        evidence_dir=target,
        max_absolute_error=0.0,
    )
    assert attested.semantics_attestation is not None
    assert attested.semantics_attestation.return_basis == "PRICE_INDEX"
    assert attested.semantics_attestation.reference_document_hash == (
        json.loads((target / "evidence.json").read_text(encoding="utf-8"))["artifacts"][
            "reference_series"
        ]["sha256"]
    )


def test_capture_rejects_unsupported_mapping_before_network_or_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        capture_module,
        "_fetch_https_bytes",
        lambda *_args, **_kwargs: pytest.fail("network must not start"),
    )
    target = tmp_path / "unsupported"

    with pytest.raises(BenchmarkDataError, match="尚未登记映射"):
        capture_official_csi_benchmark_evidence(
            _benchmark("000905.SH"),
            output_dir=target,
        )

    assert not target.exists()


def test_capture_supports_csi300_gross_total_return_mapping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_fetcher(
        monkeypatch,
        response=_official_response(official_code="H00300"),
    )
    target = tmp_path / "csi300-gross-return-evidence"

    captured = capture_official_csi_benchmark_evidence(
        _benchmark("H00300.CSI"),
        output_dir=target,
    )
    attested = attest_benchmark_semantics(
        _benchmark("H00300.CSI"),
        evidence_dir=target,
        max_absolute_error=0.0,
    )

    assert captured.official_index_code == "H00300"
    assert attested.semantics_attestation is not None
    assert attested.semantics_attestation.return_basis == "GROSS_TOTAL_RETURN_INDEX"
    assert attested.semantics_attestation.dividend_treatment == "GROSS_REINVESTED"


def test_capture_rejects_existing_target_before_network(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    target = tmp_path / "existing"
    target.mkdir()
    monkeypatch.setattr(
        capture_module,
        "_fetch_https_bytes",
        lambda *_args, **_kwargs: pytest.fail("network must not start"),
    )

    with pytest.raises(BenchmarkDataError, match="已存在"):
        capture_official_csi_benchmark_evidence(_benchmark(), output_dir=target)


def test_capture_rejects_reference_calendar_mismatch_without_partial_publication(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_fetcher(
        monkeypatch,
        response=_official_response(dates=("20240102",)),
    )
    target = tmp_path / "calendar-mismatch"

    with pytest.raises(BenchmarkDataError, match="交易日不完全一致"):
        capture_official_csi_benchmark_evidence(_benchmark(), output_dir=target)

    assert not target.exists()
    assert not tuple(tmp_path.glob(".calendar-mismatch.*"))


def test_capture_publish_failure_removes_read_only_staging(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_fetcher(monkeypatch)
    target = tmp_path / "rename-failure"
    monkeypatch.setattr(
        capture_module.os,
        "rename",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("forced")),
    )

    with pytest.raises(BenchmarkDataError, match="发布失败"):
        capture_official_csi_benchmark_evidence(_benchmark(), output_dir=target)

    assert not target.exists()
    assert not tuple(tmp_path.glob(".rename-failure.*"))


def test_cli_capture_uses_explicit_snapshot_benchmark_and_output(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    authorization = object()
    session = object()
    benchmark = object()
    captured = SimpleNamespace(to_dict=lambda: {"status": "CAPTURED"})
    observed: dict[str, object] = {}
    monkeypatch.setattr(data_cli, "preflight", lambda *_args, **_kwargs: authorization)

    def fake_open(args, received_authorization, *, snapshot_id, actor):
        observed.update(
            args=args,
            authorization=received_authorization,
            snapshot_id=snapshot_id,
            actor=actor,
        )
        return session

    monkeypatch.setattr(data_cli, "_open_quality_session", fake_open)
    monkeypatch.setattr(
        data_cli,
        "load_sealed_benchmark_series",
        lambda received_session, code: (
            benchmark
            if (received_session, code) == (session, "000300.SH")
            else pytest.fail("unexpected benchmark identity")
        ),
    )
    monkeypatch.setattr(
        data_cli,
        "capture_official_csi_benchmark_evidence",
        lambda received_benchmark, *, output_dir: (
            captured
            if (received_benchmark, output_dir) == (benchmark, "evidence-dir")
            else pytest.fail("unexpected capture arguments")
        ),
    )
    args = SimpleNamespace(
        start="2024-01-02",
        end="2024-01-03",
        data_snapshot="sealed",
        benchmark_index="000300.SH",
        output="evidence-dir",
    )

    data_cli.cmd_capture_benchmark_evidence(args)

    assert json.loads(capsys.readouterr().out) == {"status": "CAPTURED"}
    assert observed == {
        "args": args,
        "authorization": authorization,
        "snapshot_id": "sealed",
        "actor": "cli.data.capture_benchmark_evidence",
    }


def test_cli_verify_uses_explicit_tolerance_without_promoting_research(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    authorization = object()
    session = object()
    benchmark = object()
    verified = SimpleNamespace(
        diagnostics=lambda: {
            "trust": "DEMO_SEMANTICS_EVIDENCE_MATCHED",
            "research_ready": False,
        }
    )
    observed: dict[str, object] = {}
    monkeypatch.setattr(data_cli, "preflight", lambda *_args, **_kwargs: authorization)
    monkeypatch.setattr(
        data_cli,
        "_open_quality_session",
        lambda args, received_authorization, *, snapshot_id, actor: (
            observed.update(
                args=args,
                authorization=received_authorization,
                snapshot_id=snapshot_id,
                actor=actor,
            )
            or session
        ),
    )
    monkeypatch.setattr(
        data_cli,
        "load_sealed_benchmark_series",
        lambda received_session, code: (
            benchmark
            if (received_session, code) == (session, "000300.SH")
            else pytest.fail("unexpected benchmark identity")
        ),
    )

    def fake_attest(received_benchmark, *, evidence_dir, max_absolute_error):
        observed["attest"] = (received_benchmark, evidence_dir, max_absolute_error)
        return verified

    monkeypatch.setattr(data_cli, "attest_benchmark_semantics", fake_attest)
    args = SimpleNamespace(
        start="2024-01-02",
        end="2024-01-03",
        data_snapshot="sealed",
        benchmark_index="000300.SH",
        evidence="evidence-dir",
        max_absolute_error=0.0051,
    )

    data_cli.cmd_verify_benchmark_evidence(args)

    assert json.loads(capsys.readouterr().out) == {
        "trust": "DEMO_SEMANTICS_EVIDENCE_MATCHED",
        "research_ready": False,
    }
    assert observed["actor"] == "cli.data.verify_benchmark_evidence"
    assert observed["attest"] == (benchmark, "evidence-dir", 0.0051)
