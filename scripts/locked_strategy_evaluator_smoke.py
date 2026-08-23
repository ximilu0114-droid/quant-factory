"""Exercise the fixed locked evaluator entry with a synthetic sealed snapshot.

This is engineering evidence only.  The generated market bytes are synthetic and
the expected strategy decision is ``BLOCKED`` because source semantics are not
research-certified.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.backtest.costs import CostConfig
from src.data_access import (
    AccessPurpose,
    AuditLedger,
    DataPlane,
    DateWindow,
    ImmutableDevSnapshotStore,
    LockedManifest,
    LockedManifestEntry,
    LockedVaultAdmin,
    RunDataContext,
)
from src.data_layer.staged_ingest import (
    CapturedTushareResponse,
    _provider_request_hash,
    _publish_tushare_dev_snapshot,
)
from src.data_layer.tushare_policy import TushareEndpoint
from src.locked_evaluator import (
    LockedDecisionPolicy,
    LockedEvaluationOutcomeStatus,
    LockedEvaluationRequest,
    LockedEvaluationState,
    LockedEvaluationTrustPolicy,
    LockedEvaluatorError,
    LockedEvaluatorService,
    LockedMetricRule,
    LockedStrategyPackage,
    fixed_universe_schedule_hash,
    generate_one_time_credential,
    sign_locked_evaluation_request,
    verify_locked_evaluation_receipt,
)
from src.strategy_factory.artifact import build_strategy_artifact

_PROTOCOL_HASH = "a" * 64
_CANDIDATE_ID = "c" * 64
_FREEZE_HASH = "f" * 64
_SNAPSHOT_ID = "locked-strategy-smoke-snapshot"
_CAPTURE_WINDOW = DateWindow("2024-01-01", "2024-01-05")
_EVALUATION_WINDOW = DateWindow("2024-01-02", "2024-01-05")
_RECEIVED_AT = datetime(2026, 8, 17, 8, 0, tzinfo=UTC)
_ENVIRONMENT_HASH = hashlib.sha256(b"locked-strategy-evaluator-smoke-v1").hexdigest()


def _public_key(private_key: Ed25519PrivateKey) -> bytes:
    return private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


def _context(purpose: AccessPurpose, *, plane: DataPlane) -> RunDataContext:
    return RunDataContext(
        run_id=f"locked-strategy-smoke-{purpose.value}",
        actor="locked-strategy-evaluator-smoke",
        protocol_hash=_PROTOCOL_HASH,
        snapshot_id=_SNAPSHOT_ID,
        plane=plane,
        purpose=purpose,
        candidate_id=_CANDIDATE_ID if plane is DataPlane.LOCKED else None,
    )


def _daily_frame(params: dict[str, object]) -> pd.DataFrame:
    dates = pd.date_range(
        pd.to_datetime(params["start_date"], format="%Y%m%d"),
        pd.to_datetime(params["end_date"], format="%Y%m%d"),
        freq="D",
    )
    closes = [10.0 + index * 0.1 for index in range(len(dates))]
    previous = [10.0, *closes[:-1]]
    return pd.DataFrame(
        {
            "ts_code": [params["ts_code"]] * len(dates),
            "trade_date": [item.strftime("%Y%m%d") for item in dates],
            "open": previous,
            "high": [value + 0.2 for value in closes],
            "low": [value - 0.2 for value in closes],
            "close": closes,
            "pre_close": previous,
            "change": [close - prior for close, prior in zip(closes, previous, strict=True)],
            "pct_chg": [
                (close / prior - 1.0) * 100.0 for close, prior in zip(closes, previous, strict=True)
            ],
            "vol": [100_000.0] * len(dates),
            "amount": [1_000_000.0] * len(dates),
        }
    )


def _calendar_frame(params: dict[str, object]) -> pd.DataFrame:
    dates = pd.date_range(
        pd.to_datetime(params["start_date"], format="%Y%m%d"),
        pd.to_datetime(params["end_date"], format="%Y%m%d"),
        freq="D",
    )
    return pd.DataFrame(
        {
            "exchange": ["SSE"] * len(dates),
            "cal_date": [item.strftime("%Y%m%d") for item in dates],
            "is_open": [1] * len(dates),
            "pretrade_date": [""] * len(dates),
        }
    )


class _SyntheticCapturedClient:
    def request(
        self,
        endpoint: TushareEndpoint,
        *,
        params: dict[str, object],
    ) -> CapturedTushareResponse:
        if endpoint is TushareEndpoint.DAILY:
            frame = _daily_frame(params)
        elif endpoint is TushareEndpoint.TRADE_CAL:
            frame = _calendar_frame(params)
        else:  # pragma: no cover - the plan is fixed below
            raise AssertionError(f"unexpected endpoint: {endpoint.value}")
        values = frame.astype(object).where(pd.notna(frame), None).values.tolist()
        body = json.dumps(
            {
                "code": 0,
                "msg": "",
                "data": {"fields": list(frame.columns), "items": values},
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return CapturedTushareResponse(
            frame=frame,
            body=body,
            status_code=200,
            content_type="application/json",
            request_hash=_provider_request_hash(endpoint, params),
        )


def _strategy_package() -> LockedStrategyPackage:
    response = json.dumps(
        {
            "schema_version": 1,
            "form": "expr",
            "code": "$close",
            "contract": {
                "required_fields": ["$close"],
                "max_signal_lookback_sessions": 1,
                "signal_time": "close",
                "execution_time": "next_open",
                "rebalance_every_sessions": 1,
                "max_holding_sessions": 5,
                "selection_count": 1,
                "parameter_constraints": {},
            },
        }
    )
    artifact = build_strategy_artifact(
        response,
        expected_form="expr",
        backend="mock",
        model="offline-synthetic-fixture",
        prompt="locked strategy deployment smoke",
        selection_limit=1,
    )
    codes = ("000001.SZ",)
    return LockedStrategyPackage.create(
        candidate_id=_CANDIDATE_ID,
        candidate_freeze_hash=_FREEZE_HASH,
        protocol_hash=_PROTOCOL_HASH,
        snapshot_id=_SNAPSHOT_ID,
        window=_EVALUATION_WINDOW,
        strategy_artifact=artifact,
        strategy_parameters={},
        warmup_days=1,
        universe_mode="fixed_user_csv",
        universe_codes=codes,
        index_universe=None,
        universe_schedule_hash=fixed_universe_schedule_hash(codes),
        benchmark_index=None,
        init_cash=100_000.0,
        cost_config=asdict(CostConfig()),
        signal_price="raw",
        corporate_action_mode="none",
        unknown_st_policy="assume_non_st",
        max_stale_mark_sessions=5,
        risk_free_rate=0.0,
        trading_days_per_year=244,
    )


def _locked_manifest(snapshot_root: Path) -> LockedManifest:
    entries: list[LockedManifestEntry] = []
    files = sorted(path for path in snapshot_root.rglob("*") if path.is_file())
    for path in files:
        payload = path.read_bytes()
        entries.append(
            LockedManifestEntry(
                relative_path=path.relative_to(snapshot_root).as_posix(),
                content_hash=hashlib.sha256(payload).hexdigest(),
                size_bytes=len(payload),
            )
        )
        os.chmod(path, 0o400)
    directories = sorted(
        (path for path in snapshot_root.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for path in directories:
        os.chmod(path, 0o500)
    os.chmod(snapshot_root, 0o500)
    return LockedManifest(
        snapshot_id=_SNAPSHOT_ID,
        protocol_hash=_PROTOCOL_HASH,
        window=_EVALUATION_WINDOW,
        entries=tuple(entries),
    )


def _restore_writable(root: Path) -> None:
    if not root.exists():
        return
    for current, directories, files in os.walk(root, topdown=False):
        current_path = Path(current)
        for name in files:
            os.chmod(current_path / name, 0o600)
        for name in directories:
            os.chmod(current_path / name, 0o700)
        os.chmod(current_path, 0o700)


def run_smoke() -> dict[str, object]:
    """Run the actual fixed adapter and return path-free engineering evidence."""
    with tempfile.TemporaryDirectory(prefix="quantfactory-locked-strategy-") as raw:
        # macOS exposes /var as an OS-owned symlink to /private/var.  Resolve that
        # trusted prefix before the data-access layer applies its no-symlink rule
        # to the smoke workspace itself.
        workspace = Path(raw).resolve(strict=True)
        os.chmod(workspace, 0o700)
        audit = AuditLedger(workspace / "locked-evaluator.sqlite3")
        store = ImmutableDevSnapshotStore(workspace / "snapshots", audit=audit)
        staging = workspace / "staging"
        staging.mkdir(mode=0o700)
        published = _publish_tushare_dev_snapshot(
            context=_context(AccessPurpose.INGEST, plane=DataPlane.DEV),
            snapshot_store=store,
            staging_parent=staging,
            client_factory=_SyntheticCapturedClient,
            window=_CAPTURE_WINDOW,
            pool=("000001.SZ",),
            tables=("daily", "trade_cal"),
            fields=("open", "high", "low", "close", "pre_close", "volume", "amount"),
            locked_oos_start=None,
            now=lambda: _RECEIVED_AT,
            sleep=lambda _seconds: None,
        )
        snapshot_root = published.snapshot_root
        manifest = _locked_manifest(snapshot_root)
        package = _strategy_package()
        policy = LockedDecisionPolicy(
            (
                LockedMetricRule("n_days", ">=", 4),
                LockedMetricRule("total_return", ">=", -1.0),
            )
        )
        admin_context = _context(AccessPurpose.LOCKED_ADMIN, plane=DataPlane.LOCKED)
        eval_context = _context(AccessPurpose.LOCKED_EVAL, plane=DataPlane.LOCKED)
        owner_key = Ed25519PrivateKey.generate()
        evaluator_key = Ed25519PrivateKey.generate()
        reservation_id = "locked-strategy-smoke-reservation"
        try:
            admin = LockedVaultAdmin(audit)
            admin.reserve(
                context=admin_context,
                reservation_id=reservation_id,
                window=_EVALUATION_WINDOW,
            )
            admin.seal(
                context=admin_context,
                reservation_id=reservation_id,
                manifest=manifest,
            )
            service = LockedEvaluatorService(
                audit=audit,
                trust_policy=LockedEvaluationTrustPolicy({"smoke-owner": _public_key(owner_key)}),
                evaluator_key_id="isolated-strategy-evaluator",
                evaluator_private_key=evaluator_key,
                evaluator_environment_hash=_ENVIRONMENT_HASH,
            )
            credential, credential_hash = generate_one_time_credential()
            now = datetime.now(UTC)
            request = LockedEvaluationRequest(
                reservation_id=reservation_id,
                candidate_id=_CANDIDATE_ID,
                protocol_hash=_PROTOCOL_HASH,
                snapshot_id=_SNAPSHOT_ID,
                window=_EVALUATION_WINDOW,
                locked_manifest_hash=manifest.manifest_hash,
                candidate_package_hash=package.package_hash,
                decision_policy_hash=policy.policy_hash,
                evaluator_identity_hash=service.evaluator_identity_hash,
                evaluator_environment_hash=_ENVIRONMENT_HASH,
                credential_hash=credential_hash,
                issued_at=(now - timedelta(minutes=1)).isoformat(),
                expires_at=(now + timedelta(hours=1)).isoformat(),
                nonce="locked-strategy-smoke-request",
            )
            signed = sign_locked_evaluation_request(
                request,
                owner_key_id="smoke-owner",
                private_key=owner_key,
            )
            service.register(
                context=admin_context,
                signed_request=signed,
                manifest=manifest,
                vault_root=snapshot_root,
            )
            receipt = service.evaluate_frozen_strategy(
                context=eval_context,
                request_hash=request.request_hash,
                credential=credential,
                package=package,
                decision_policy=policy,
            )
            verify_locked_evaluation_receipt(
                receipt,
                evaluator_public_key=service.evaluator_public_key,
                expected_request=request,
            )
            retry_blocked = False
            try:
                service.evaluate_frozen_strategy(
                    context=eval_context,
                    request_hash=request.request_hash,
                    credential=credential,
                    package=package,
                    decision_policy=policy,
                )
            except LockedEvaluatorError:
                retry_blocked = True
            status = service.status(context=admin_context, request_hash=request.request_hash)
            if receipt.outcome.status is not LockedEvaluationOutcomeStatus.BLOCKED:
                raise AssertionError(
                    "synthetic uncertified data must be BLOCKED, observed "
                    f"{receipt.outcome.to_dict()}"
                )
            if status.state is not LockedEvaluationState.BLOCKED or not retry_blocked:
                raise AssertionError("one-time BLOCKED evaluation state was not preserved")
            return {
                "schema_version": "quantfactory.locked-strategy-evaluator-smoke.v1",
                "status": "ENGINEERING_VALID",
                "research_ready": False,
                "outcome_status": receipt.outcome.status.value,
                "research_blockers": list(receipt.outcome.blockers),
                "fixed_strategy_entry_exercised": True,
                "one_time_retry_blocked": retry_blocked,
                "request_hash": request.request_hash,
                "candidate_package_hash": package.package_hash,
                "decision_policy_hash": policy.policy_hash,
                "embedded_snapshot_manifest_hash": published.manifest.manifest_hash,
                "locked_manifest_hash": manifest.manifest_hash,
                "receipt_hash": receipt.receipt_hash,
                "ledger_hash": receipt.outcome.evidence_hashes.get("backtest_ledger"),
                "n_days": receipt.outcome.metrics.get("n_days"),
            }
        finally:
            _restore_writable(snapshot_root)


def main() -> None:
    print(json.dumps(run_smoke(), ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
