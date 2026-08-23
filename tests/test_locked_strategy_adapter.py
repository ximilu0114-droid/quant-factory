from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.backtest.costs import CostConfig
from src.data_access import AuditLedger, DateWindow, LockedManifest, LockedManifestEntry
from src.data_access.snapshot import DevSnapshotManifest, DevSnapshotManifestEntry
from src.locked_evaluator import (
    LockedDecisionPolicy,
    LockedEvaluationDataset,
    LockedEvaluationOutcomeStatus,
    LockedEvaluatorService,
    LockedMetricRule,
    LockedStrategyAdapterError,
    LockedStrategyBacktestEvaluator,
    LockedStrategyPackage,
    fixed_universe_schedule_hash,
    locked_decision_policy_from_dict,
    locked_strategy_package_from_dict,
)
from src.locked_evaluator.contracts import LockedEvaluationRequest
from src.locked_evaluator.strategy_adapter import _open_evaluator_session
from src.strategy_factory.artifact import build_strategy_artifact

PROTOCOL_HASH = "a" * 64
CANDIDATE_ID = "c" * 64
FREEZE_HASH = "f" * 64
SNAPSHOT_ID = "locked-snapshot"
WINDOW = DateWindow("2024-01-02", "2024-01-05")


def _artifact():
    response = json.dumps(
        {
            "schema_version": 1,
            "form": "expr",
            "code": "Mean($close, 2) / $close - 1",
            "contract": {
                "required_fields": ["$close"],
                "max_signal_lookback_sessions": 2,
                "signal_time": "close",
                "execution_time": "next_open",
                "rebalance_every_sessions": 2,
                "max_holding_sessions": 5,
                "selection_count": 1,
                "parameter_constraints": {},
            },
        }
    )
    return build_strategy_artifact(
        response,
        expected_form="expr",
        backend="mock",
        model="fixture",
        prompt="locked adapter test",
        selection_limit=1,
    )


def _package(*, pit: bool = False, warmup_days: int = 10) -> LockedStrategyPackage:
    codes = () if pit else ("000001.SZ",)
    index_code = "000300.SH" if pit else None
    schedule_hash = "9" * 64 if pit else fixed_universe_schedule_hash(codes)
    return LockedStrategyPackage.create(
        candidate_id=CANDIDATE_ID,
        candidate_freeze_hash=FREEZE_HASH,
        protocol_hash=PROTOCOL_HASH,
        snapshot_id=SNAPSHOT_ID,
        window=WINDOW,
        strategy_artifact=_artifact(),
        strategy_parameters={},
        warmup_days=warmup_days,
        universe_mode="point_in_time_index_weight" if pit else "fixed_user_csv",
        universe_codes=codes,
        index_universe=index_code,
        universe_schedule_hash=schedule_hash,
        benchmark_index="000300.SH" if pit else None,
        init_cash=1_000_000.0,
        cost_config=asdict(CostConfig()),
        signal_price="adjusted",
        corporate_action_mode="strict",
        unknown_st_policy="block",
        max_stale_mark_sessions=20,
        risk_free_rate=0.02,
        trading_days_per_year=244,
    )


def _policy() -> LockedDecisionPolicy:
    return LockedDecisionPolicy(
        (
            LockedMetricRule("n_days", ">=", 4),
            LockedMetricRule("total_return", ">=", -0.50),
        )
    )


def _request(package: LockedStrategyPackage, policy: LockedDecisionPolicy):
    return LockedEvaluationRequest(
        reservation_id="reservation-1",
        candidate_id=package.candidate_id,
        protocol_hash=package.protocol_hash,
        snapshot_id=package.snapshot_id,
        window=package.window,
        locked_manifest_hash="1" * 64,
        candidate_package_hash=package.package_hash,
        decision_policy_hash=policy.policy_hash,
        evaluator_identity_hash="2" * 64,
        evaluator_environment_hash="3" * 64,
        credential_hash="4" * 64,
        issued_at="2024-01-01T00:00:00+00:00",
        expires_at="2030-01-01T00:00:00+00:00",
        nonce="locked-adapter-test",
    )


def test_package_and_policy_are_canonical_and_have_no_threshold_defaults() -> None:
    package = _package()
    policy = _policy()

    assert locked_strategy_package_from_dict(package.to_dict()) == package
    assert locked_decision_policy_from_dict(policy.to_dict()) == policy
    assert len(package.package_hash) == 64
    assert len(policy.policy_hash) == 64
    assert [rule.threshold for rule in policy.rules] == [4.0, -0.5]

    changed = package.to_dict()
    changed["risk_free_rate"] = 0.03
    with pytest.raises(LockedStrategyAdapterError, match="package_hash"):
        locked_strategy_package_from_dict(changed)
    with pytest.raises(LockedStrategyAdapterError, match="精确完整"):
        LockedStrategyPackage.create(candidate_id=CANDIDATE_ID)


def test_request_binding_fails_before_locked_snapshot_is_opened(
    monkeypatch, tmp_path: Path
) -> None:
    package = _package()
    policy = _policy()
    evaluator = LockedStrategyBacktestEvaluator(
        package=package,
        decision_policy=policy,
        audit=AuditLedger(tmp_path / "audit.sqlite3"),
    )
    monkeypatch.setattr(
        "src.locked_evaluator.strategy_adapter._open_evaluator_session",
        lambda **_kwargs: pytest.fail("locked data must not be opened"),
    )
    request = replace(_request(package, policy), candidate_package_hash="8" * 64)

    with pytest.raises(LockedStrategyAdapterError, match="candidate_package_hash"):
        evaluator(object(), request)  # type: ignore[arg-type]


def test_service_fixed_entry_constructs_the_frozen_adapter(monkeypatch, tmp_path: Path) -> None:
    package = _package()
    policy = _policy()
    service = object.__new__(LockedEvaluatorService)
    service._audit = AuditLedger(tmp_path / "audit.sqlite3")
    captured = {}

    def fake_evaluate(**kwargs):
        captured.update(kwargs)
        return "receipt"

    monkeypatch.setattr(service, "evaluate", fake_evaluate)

    result = service.evaluate_frozen_strategy(
        context="context",  # type: ignore[arg-type]
        request_hash="1" * 64,
        credential="secret",
        package=package,
        decision_policy=policy,
    )

    assert result == "receipt"
    assert isinstance(captured["evaluator"], LockedStrategyBacktestEvaluator)
    assert captured["request_hash"] == "1" * 64


def _snapshot_tree(tmp_path: Path):
    root = tmp_path / "vault"
    raw_path = root / "objects" / "raw" / "daily" / "request.parquet"
    calendar_path = root / "objects" / "qlib" / "calendars" / "day.txt"
    raw_path.parent.mkdir(parents=True)
    calendar_path.parent.mkdir(parents=True)
    raw_payload = b"manifest-only-test"
    calendar_payload = b"2024-01-02\n2024-01-03\n2024-01-04\n2024-01-05\n"
    raw_path.write_bytes(raw_payload)
    calendar_path.write_bytes(calendar_payload)
    observed_at = datetime(2024, 1, 5, 8, tzinfo=UTC)
    entries = (
        DevSnapshotManifestEntry(
            root_id="raw",
            relative_path="daily/request.parquet",
            content_hash=hashlib.sha256(raw_payload).hexdigest(),
            size_bytes=len(raw_payload),
            row_count=0,
            schema_hash=None,
            source="tushare.daily",
            event_time=WINDOW,
            available_at=observed_at,
            fetched_at=observed_at,
            as_of=WINDOW.end,
            request={},
        ),
        DevSnapshotManifestEntry(
            root_id="qlib",
            relative_path="calendars/day.txt",
            content_hash=hashlib.sha256(calendar_payload).hexdigest(),
            size_bytes=len(calendar_payload),
            row_count=4,
            schema_hash=None,
            source="quantfactory.qlib-daily-v1",
            event_time=WINDOW,
            available_at=observed_at,
            fetched_at=observed_at,
            as_of=WINDOW.end,
            request={},
        ),
    )
    embedded = DevSnapshotManifest(
        snapshot_id=SNAPSHOT_ID,
        created_at=observed_at,
        coverage=WINDOW,
        max_event_date=WINDOW.end,
        entries=entries,
        audit_event_hash="7" * 64,
    )
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(embedded.to_dict(), sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    locked_entries = []
    for file_path in sorted(path for path in root.rglob("*") if path.is_file()):
        payload = file_path.read_bytes()
        locked_entries.append(
            LockedManifestEntry(
                relative_path=file_path.relative_to(root).as_posix(),
                content_hash=hashlib.sha256(payload).hexdigest(),
                size_bytes=len(payload),
            )
        )
        os.chmod(file_path, 0o400)
    for directory in sorted(
        (path for path in root.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        os.chmod(directory, 0o500)
    os.chmod(root, 0o500)
    locked = LockedManifest(
        snapshot_id=SNAPSHOT_ID,
        protocol_hash=PROTOCOL_HASH,
        window=WINDOW,
        entries=tuple(locked_entries),
    )
    return root, embedded, locked


def _restore_tree(root: Path) -> None:
    for current, directories, files in os.walk(root, topdown=False):
        current_path = Path(current)
        for name in files:
            os.chmod(current_path / name, 0o600)
        for name in directories:
            os.chmod(current_path / name, 0o700)
        os.chmod(current_path, 0o700)


def test_locked_tree_must_be_an_exact_sealed_snapshot_before_session_open(tmp_path: Path) -> None:
    os.chmod(tmp_path, 0o700)
    root, embedded, locked = _snapshot_tree(tmp_path)
    package = _package(warmup_days=0)
    policy = _policy()
    dataset = LockedEvaluationDataset(root=root, manifest=locked)
    try:
        session, observed = _open_evaluator_session(
            dataset=dataset,
            request=_request(package, policy),
            package=package,
            audit=AuditLedger(tmp_path / "audit.sqlite3"),
        )
        assert observed.manifest_hash == embedded.manifest_hash
        assert session.raw_root() == root / "objects" / "raw"
        assert session.qlib_root() == root / "objects" / "qlib"
        assert session.to_manifest_dict()["manifest_hash"] == embedded.manifest_hash
    finally:
        _restore_tree(root)


class _ReadyQuality:
    research_ready = True
    research_blockers = ()
    report_hash = "5" * 64


class _ReadyUniverse:
    schedule_hash = "9" * 64

    @staticmethod
    def members_between(_start, _end):
        return {"000001.SZ"}

    @staticmethod
    def diagnostics():
        return {"historical_availability": "VERIFIED"}


class _ReadyBenchmark:
    research_ready = True
    research_blockers = ()
    series_hash = "6" * 64

    @staticmethod
    def close_series():
        return pd.Series(
            [100.0, 101.0, 102.0, 103.0],
            index=pd.date_range("2024-01-02", periods=4, freq="D"),
        )

    @staticmethod
    def diagnostics():
        return {"trust": "TEST_CERTIFIED"}


class _FakeExchange:
    def __init__(self, **kwargs):
        assert kwargs["data_session"] == "session"
        dates = pd.date_range("2023-12-29", "2024-01-05", freq="D")
        self.quote_df = pd.DataFrame(
            {"$close": [10.0] * len(dates)},
            index=pd.MultiIndex.from_arrays(
                [dates, ["000001.SZ"] * len(dates)],
                names=["datetime", "instrument"],
            ),
        )
        self.factor_diagnostics = {"missing_factor_rows": 0}
        self.rule_diagnostics = {
            "market_state_unknown_rows": 0,
            "limit_rule_unknown_rows": 0,
            "suspension_source": "tushare.suspend_d",
        }


class _FakeRunner:
    def __init__(self, **kwargs):
        assert kwargs["strategy"].strategy_artifact.artifact_hash == _artifact().artifact_hash

    @staticmethod
    def run():
        daily = pd.DataFrame(
            {"nav": [1_000_000.0, 1_010_000.0, 1_020_000.0, 1_030_000.0]},
            index=pd.date_range("2024-01-02", periods=4, freq="D"),
        )
        return SimpleNamespace(
            daily=daily,
            trades=[],
            ledger_hash="8" * 64,
            final_value=1_030_000.0,
            n_days=4,
            n_trades=0,
            total_commission=0.0,
            total_stamp_tax=0.0,
            total_transfer_fee=0.0,
            total_impact_cost=0.0,
        )


def test_frozen_adapter_reuses_runner_and_emits_only_aggregate_signed_payload_inputs(
    monkeypatch,
    tmp_path: Path,
) -> None:
    package = _package(pit=True)
    policy = _policy()
    embedded = SimpleNamespace(manifest_hash="e" * 64)
    monkeypatch.setattr(
        "src.locked_evaluator.strategy_adapter._open_evaluator_session",
        lambda **_kwargs: ("session", embedded),
    )
    monkeypatch.setattr(
        "src.locked_evaluator.strategy_adapter.assess_sealed_snapshot_quality",
        lambda _session: _ReadyQuality(),
    )
    monkeypatch.setattr(
        "src.locked_evaluator.strategy_adapter.load_point_in_time_index_universe",
        lambda *_args: _ReadyUniverse(),
    )
    monkeypatch.setattr(
        "src.locked_evaluator.strategy_adapter.load_sealed_benchmark_series",
        lambda *_args: _ReadyBenchmark(),
    )
    monkeypatch.setattr(
        "src.locked_evaluator.strategy_adapter.FileFeatureExchange",
        _FakeExchange,
    )
    monkeypatch.setattr(
        "src.locked_evaluator.strategy_adapter.DailyBacktestRunner",
        _FakeRunner,
    )
    evaluator = LockedStrategyBacktestEvaluator(
        package=package,
        decision_policy=policy,
        audit=AuditLedger(tmp_path / "audit.sqlite3"),
    )

    outcome = evaluator(object(), _request(package, policy))  # type: ignore[arg-type]

    assert outcome.status is LockedEvaluationOutcomeStatus.PASSED
    assert outcome.blockers == ()
    assert outcome.metrics["n_days"] == 4.0
    assert outcome.metrics["total_return"] == pytest.approx(0.03)
    assert set(outcome.evidence_hashes).issuperset(
        {
            "backtest_ledger",
            "benchmark_series",
            "decision_policy",
            "embedded_snapshot_manifest",
            "locked_strategy_package",
            "metrics",
        }
    )
    serialized = json.dumps(outcome.to_dict(), sort_keys=True)
    assert "000001.SZ" not in serialized
    assert "2024-01-02" not in serialized


def test_known_data_uncertainty_blocks_even_when_numeric_policy_passes(monkeypatch, tmp_path: Path):
    package = _package()
    policy = _policy()
    monkeypatch.setattr(
        "src.locked_evaluator.strategy_adapter._open_evaluator_session",
        lambda **_kwargs: ("session", SimpleNamespace(manifest_hash="e" * 64)),
    )
    monkeypatch.setattr(
        "src.locked_evaluator.strategy_adapter.assess_sealed_snapshot_quality",
        lambda _session: SimpleNamespace(
            research_ready=False,
            research_blockers=("provider_completeness_unverified",),
            report_hash="5" * 64,
        ),
    )
    monkeypatch.setattr(
        "src.locked_evaluator.strategy_adapter.FileFeatureExchange",
        _FakeExchange,
    )
    monkeypatch.setattr(
        "src.locked_evaluator.strategy_adapter.DailyBacktestRunner",
        _FakeRunner,
    )
    evaluator = LockedStrategyBacktestEvaluator(
        package=package,
        decision_policy=policy,
        audit=AuditLedger(tmp_path / "audit.sqlite3"),
    )

    outcome = evaluator(object(), _request(package, policy))  # type: ignore[arg-type]

    assert outcome.status is LockedEvaluationOutcomeStatus.BLOCKED
    assert "data_quality_not_research_ready" in outcome.blockers
    assert "benchmark_not_provided" in outcome.blockers
    assert "fixed_universe_historical_availability_unverified" in outcome.blockers
