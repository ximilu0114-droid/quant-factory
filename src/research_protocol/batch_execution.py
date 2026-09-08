"""Closed finite batch controller; all claimed executions remain in the campaign.

This module never receives an evaluator callback. Selection is a DEV ranking of
the exact signed catalogue, and cannot replace M7 or authorize Locked exposure.
"""

from __future__ import annotations

import hashlib
import math
import os
import stat
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

from src.backtest.runner import hash_backtest_ledger_payload
from src.data_access import DevDataSession
from src.data_access.fs_safety import assert_trusted_creation_boundary
from src.experiments import ExperimentRegistry, ExperimentStatus
from src.strategy_factory.artifact import strategy_artifact_from_dict
from src.utils.redaction import redact_secrets

from . import execution
from .batch_execution_contract import (
    _derive_batch_item_contract,
    verify_signed_research_batch_execution_request,
)
from .continuous_account import check_continuous_prefix, scored_account
from .execution_contract import _canonical, _plain, execution_contract_hash
from .runtime import RunBlockedError, verify_research_run_authorization


def _bounded_error_reason(error):
    """Redact before truncation so a cut token cannot escape exact secret matching."""
    try:
        return (
            redact_secrets(error)
            .encode("utf-8", errors="replace")[:4096]
            .decode("utf-8", errors="ignore")
        )
    except BaseException:  # noqa: BLE001 - error rendering cannot replace the original failure
        return f"{type(error).__name__}: error text unavailable"


class _BatchEvidenceStore:
    """Create-only bounded evidence files; successful files are fsynced before return."""

    def __init__(self, directory):
        requested = assert_trusted_creation_boundary(Path(directory), label="batch evidence")
        missing = []
        ancestor = requested.parent
        while not ancestor.exists():
            missing.append(ancestor)
            ancestor = ancestor.parent
        for parent in reversed(missing):
            parent.mkdir(mode=0o700, exist_ok=True)
            self._sync_parent(parent)
        assert_trusted_creation_boundary(requested, label="batch evidence")
        requested.mkdir(mode=0o700, exist_ok=False)
        self._sync_parent(requested)
        self.path = requested.resolve(strict=True)
        info = self.path.stat(follow_symlinks=False)
        self.identity = info.st_dev, info.st_ino

    @staticmethod
    def _sync_parent(path):
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def write(self, name, value):
        if Path(name).name != name or not name.endswith(".json"):
            raise RunBlockedError("invalid batch evidence filename")
        payload = _canonical(value)
        if len(payload) > 8 * 1024 * 1024:
            raise RunBlockedError("one batch evidence JSON exceeds the explicit 8 MiB IO bound")
        descriptor = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(descriptor)
            if (info.st_dev, info.st_ino) != self.identity or not stat.S_ISDIR(info.st_mode):
                raise RunBlockedError("batch evidence directory was replaced")
            temporary = name + ".incomplete"
            target = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=descriptor,
            )
            try:
                view = memoryview(payload)
                while view:
                    written = os.write(target, view)
                    if written <= 0:
                        raise OSError("short batch evidence write")
                    view = view[written:]
                os.fsync(target)
            finally:
                os.close(target)
            # link() publishes atomically and cannot overwrite an existing file.
            os.link(
                temporary, name, src_dir_fd=descriptor, dst_dir_fd=descriptor, follow_symlinks=False
            )
            os.unlink(temporary, dir_fd=descriptor)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return {"file": name, "sha256": hashlib.sha256(payload).hexdigest()}


def _assert_exact_transition(before, after, *, started, terminal=None):
    """Do not silently adopt concurrent claims, annotations or signed revisions."""
    expected_events = (
        before.experiment_events + (started,)
        if terminal is None
        else before.experiment_events + (terminal,)
    )
    if (
        after.revisions != before.revisions
        or after.families != before.families
        or after.experiment_events != expected_events
    ):
        raise RunBlockedError("batch campaign history changed outside its own execution")
    if terminal is None:
        if len(after.events) != len(before.events) + 1 or after.events[:-1] != before.events:
            raise RunBlockedError("batch campaign ledger changed outside its own claim")
        added = after.events[-1]
        if (
            added.kind != "trial_claim"
            or added.previous_hash != before.ledger_head_hash
            or added.payload["experiment_event_hash"] != started.event_hash
            or after.ledger_head_hash != added.event_hash
            or after.trial_count != before.trial_count + 1
        ):
            raise RunBlockedError("batch global ledger head does not match its exact claim")
    elif (
        after.events != before.events
        or after.ledger_head_hash != before.ledger_head_hash
        or after.trial_count != before.trial_count
    ):
        raise RunBlockedError("batch global ledger changed while recording its terminal outcome")


def _ledger_statistics(result, request, certificate):
    """Compute comparable net statistics from the ledger, not strategy reports."""
    ledger = result.ledger_payload
    if hash_backtest_ledger_payload(ledger) != result.ledger_hash:
        raise RunBlockedError("batch execution ledger hash mismatch")
    if ledger["init_cash"] != request.init_cash:
        raise RunBlockedError("batch ledger initial cash differs from approved capital")
    base, scored = scored_account(ledger, request, certificate)
    dates = [str(row["date"])[:10] for row in scored]
    previous = peak = base
    positive = 0
    drawdown = 0.0
    for row in scored:
        nav = row["nav"]
        if type(nav) not in (int, float) or not math.isfinite(nav) or nav <= 0:
            raise RunBlockedError("batch NAV must be finite and positive")
        positive += int(nav > previous)
        peak = max(peak, nav)
        drawdown = max(drawdown, 1.0 - nav / peak)
        previous = nav
    return {
        "total_return_after_costs": previous / base - 1.0,
        "positive_nav_changes": positive,
        "nav_changes": len(dates),
        "daily_win_rate": positive / len(dates),
        "max_drawdown": drawdown,
        "filled_trade_count": (
            sum(str(row["date"])[:10] >= dates[0] for row in ledger["trades"])
            if request.account_replay_window is not None
            else len(ledger["trades"])
        ),
    }


def _rank_candidates(items, evaluation):
    rows = []
    for candidate_id in sorted({item["candidate_id"] for item in items}):
        validation = [
            item["statistics"]
            for item in items
            if item["candidate_id"] == candidate_id and item["stage"] == "validation"
        ]
        count = sum(item["nav_changes"] for item in validation)
        drawdown = max(item["max_drawdown"] for item in validation)
        blockers = []
        if count < evaluation["minimum_validation_nav_changes"]:
            blockers.append("insufficient_validation_nav_changes")
        if drawdown > evaluation["max_drawdown_cap"]:
            blockers.append("validation_drawdown_cap_breached")
        if not any(item["filled_trade_count"] for item in validation):
            blockers.append("no_validation_fills")
        rows.append(
            {
                "candidate_id": candidate_id,
                "mean_validation_total_return_after_costs": math.fsum(
                    item["total_return_after_costs"] for item in validation
                )
                / len(validation),
                "validation_daily_win_rate": sum(
                    item["positive_nav_changes"] for item in validation
                )
                / count,
                "max_validation_window_drawdown": drawdown,
                "validation_nav_changes": count,
                "validation_filled_trade_count": sum(
                    item["filled_trade_count"] for item in validation
                ),
                "eligible_for_dev_ranking": not blockers,
                "blockers": blockers,
            }
        )
    rows.sort(
        key=lambda row: (
            not row["eligible_for_dev_ranking"],
            -row["mean_validation_total_return_after_costs"],
            -row["validation_daily_win_rate"],
            row["max_validation_window_drawdown"],
            row["candidate_id"],
        )
    )
    return rows


def batch_promotion_blockers(request):
    """Preserve legacy manifests; new schemas name their actual remaining gates."""
    if request.stress_plan is None and all(
        item.execution.account_replay_window is None for item in request.items
    ):
        return [
            "m6_m7_batch_evidence_adapter_required",
            "campaign_independence_not_certified",
            "holding_horizon_purging_not_certified",
        ]
    blockers = [
        "campaign_independence_not_certified",
        "authenticated_m7_assessment_required",
        "locked_oos_not_evaluated",
    ]
    if request.stress_plan is None:
        blockers.append("signed_m7_capacity_and_perturbation_execution_required")
    if any(item.execution.account_replay_window is None for item in request.items):
        blockers.append("holding_horizon_or_continuous_account_evidence_required")
    return blockers


def run_certified_batch(
    *,
    signed_batch_request,
    data_authorization,
    certificate,
    protocol,
    session,
    registry,
    approval_trust_policy,
    evidence_directory,
    source_batch_evidence=None,
):
    """Execute the entire predeclared catalogue with one signature and no retry refunds."""
    if type(session) is not DevDataSession or type(registry) is not ExperimentRegistry:
        raise RunBlockedError("batch requires a real sealed DEV session and campaign registry")
    identity = verify_research_run_authorization(data_authorization)
    if session._research_authorization is not data_authorization:
        raise RunBlockedError("batch requires the exact data-authorized session")
    session._verified_research_identity()
    execution.assert_verified_research_data_certification(certificate)
    if certificate.evidence_class != "PRODUCTION":
        raise RunBlockedError("synthetic certificates cannot grant production batch execution")
    first = signed_batch_request.request.items[0].execution
    if (
        first.run_id != data_authorization.run_id
        or first.actor != identity["actor"]
        or first.purpose != data_authorization.purpose
        or first.certificate_hash != identity["certificate_hash"]
        or first.manifest_hash != identity["manifest_hash"]
        or first.snapshot_id != identity["snapshot_id"]
        or first.protocol_hash != data_authorization.protocol_hash
        or first.data_approval_request_hash != identity["approval_request_hash"]
    ):
        raise RunBlockedError("batch identity differs from authenticated data authorization")
    revision = registry.assert_family_campaign(
        first.family_id, first.campaign_identity["revision_hash"]
    )
    campaign_id = revision.campaign.campaign_id
    initial = registry.campaign_snapshot(campaign_id)
    if signed_batch_request.request.stress_plan is not None:
        from .stress_batch import assert_stress_source, stress_profiles

        assert_stress_source(
            signed_batch_request.request,
            source_batch_evidence,
            ledger_head=initial.ledger_head_hash,
            campaign_history=initial.history_hash,
        )
        profiles = stress_profiles(signed_batch_request.request.stress_plan)
        source_claims = source_batch_evidence.to_dict()["execution_claims"]
    batch = verify_signed_research_batch_execution_request(
        signed_batch_request,
        approval_trust_policy=approval_trust_policy,
        certificate=certificate,
        protocol=protocol,
        expected_data_approval_request_hash=identity["approval_request_hash"],
        expected_campaign_identity=execution._campaign_identity(registry, revision),
        expected_ledger_head_hash=initial.ledger_head_hash,
        expected_campaign_history_hash=initial.history_hash,
    )
    if (
        initial.trial_count + batch.request.total_execution_budget
        > revision.campaign.total_trial_budget
    ):
        raise RunBlockedError("the complete batch exceeds the signed remaining campaign budget")
    engine = execution.execution_engine_identity()
    if execution_contract_hash(engine) != batch.request.execution_engine_identity_hash:
        raise RunBlockedError("batch execution engine differs from owner-approved implementation")
    artifacts = []
    for item in batch.request.items:
        bound = registry.assert_family_campaign(item.execution.family_id, revision.content_hash)
        artifact = strategy_artifact_from_dict(_plain(item.artifact))
        execution._check_supported_execution(item.execution, certificate, artifact, bound, session)
        artifacts.append(artifact)
    evidence = _BatchEvidenceStore(evidence_directory)
    evidence.write(
        "batch-request.json",
        {
            "batch_contract": batch.to_dict(),
            "engine_identity": engine,
            "status": "DECLARED_NOT_COMPLETED",
        },
    )
    previous = initial
    reports = []
    account_prefixes = {}
    for index, (item, artifact) in enumerate(zip(batch.request.items, artifacts, strict=True)):
        if datetime.fromisoformat(first.expires_at) <= datetime.now(UTC):
            raise RunBlockedError("owner batch approval expired before the next execution")
        contract = _derive_batch_item_contract(
            batch,
            index,
            ledger_head_hash=previous.ledger_head_hash,
            campaign_history_hash=previous.history_hash,
        )
        request = contract.request
        stage = f"certified_batch.{item.stage}"
        context = {
            "run_id": request.run_id,
            "protocol_hash": request.protocol_hash,
            "actor": request.actor,
            "purpose": "research",
            "batch_contract_hash": batch.contract_hash,
            "batch_id": batch.request.batch_id,
        }
        binding = {
            "batch_contract_hash": batch.contract_hash,
            "catalogue_index": index,
            "item_hash": item.item_hash,
            "candidate_id": item.candidate_id,
            "window_id": item.window_id,
            "stage": item.stage,
            "score_window": _plain(request.score_window),
            "warmup_window": _plain(request.warmup_window),
            "artifact_hash": request.artifact_hash,
            "parameters_hash": execution_contract_hash(request.parameters),
            "execution_contract_hash": contract.contract_hash,
        }
        claim = registry.claim_attempt(
            context=context,
            family_id=request.family_id,
            attempt_number=request.attempt_number,
            stage=stage,
            payload=binding,
            expected_campaign_head_hash=previous.ledger_head_hash,
            expected_campaign_history_hash=previous.history_hash,
        )
        terminal = None
        try:
            claimed = registry.campaign_snapshot(campaign_id)
            _assert_exact_transition(previous, claimed, started=claim)
            with execution._execution_scope(session, data_authorization, contract):
                result, risk = execution._execute_verified_kernel(
                    session=session, certificate=certificate, contract=contract, artifact=artifact
                )
                session.physical_snapshot_window()
                execution.assert_execution_session_scope(session)
                if execution.execution_engine_identity() != engine:
                    raise RunBlockedError(
                        "execution implementation changed during the signed batch"
                    )
            statistics = _ledger_statistics(result, request, certificate)
            if batch.request.stress_plan is not None and profiles[index][2]["kind"] == "baseline":
                source_item = profiles[index][1]
                expected = next(
                    claim["ledger_hash"]
                    for claim in source_claims
                    if claim["candidate_id"] == source_item.candidate_id
                    and claim["window_id"] == source_item.window_id
                    and claim["stage"] == "validation"
                )
                if result.ledger_hash != expected:
                    raise RunBlockedError(
                        "stress baseline replay differs from original complete ledger"
                    )
            check_continuous_prefix(item, result.ledger_payload, account_prefixes)
            report = {
                "schema_version": "quantfactory.certified-batch-item.v1",
                **binding,
                "evidence_class": certificate.evidence_class,
                "research_ready": False,
                "promotion_allowed": False,
                "claim_event_hash": claim.event_hash,
                "ledger_hash": result.ledger_hash,
                "risk_measurement": risk.to_dict(),
                "statistics": statistics,
                "execution_contract": contract.to_dict(),
            }
            report["report_hash"] = execution_contract_hash(report)
            evidence_item = evidence.write(
                f"item-{index:04d}.json",
                {
                    "report": report,
                    "ledger": _plain(result.ledger_payload),
                    "completion_authority": "PERSISTENT_CAMPAIGN_LEDGER",
                },
            )
            terminal = registry.record_attempt(
                context=context,
                family_id=request.family_id,
                attempt_number=request.attempt_number,
                stage=stage,
                status=ExperimentStatus.SUCCESS,
                payload={
                    **binding,
                    "report_hash": report["report_hash"],
                    "ledger_hash": result.ledger_hash,
                    "evidence": evidence_item,
                },
            )
            evidence.write(
                f"item-{index:04d}-terminal.json",
                {
                    "status": terminal.status.value,
                    "terminal_event_hash": terminal.event_hash,
                    "claim_event_hash": claim.event_hash,
                    "evidence": evidence_item,
                },
            )
            current = registry.campaign_snapshot(campaign_id)
            _assert_exact_transition(claimed, current, started=claim, terminal=terminal)
            reports.append(
                {
                    **report,
                    "terminal_event_hash": terminal.event_hash,
                    "ledger": _plain(result.ledger_payload),
                    "evidence": evidence_item,
                }
            )
            previous = current
        except BaseException as exc:
            if terminal is None:
                terminal = registry.record_attempt(
                    context=context,
                    family_id=request.family_id,
                    attempt_number=request.attempt_number,
                    stage=stage,
                    status=ExperimentStatus.ERROR,
                    payload={**binding, "error_type": type(exc).__name__},
                )
                try:
                    evidence.write(
                        f"item-{index:04d}-error.json",
                        {
                            "status": terminal.status.value,
                            "terminal_event_hash": terminal.event_hash,
                            "claim_event_hash": claim.event_hash,
                            "error_type": type(exc).__name__,
                            "reason": _bounded_error_reason(exc),
                        },
                    )
                except (OSError, RunBlockedError):
                    # The durable campaign ERROR remains authoritative when
                    # the evidence volume itself cannot accept further writes.
                    pass
            raise
    ranking = (
        []
        if batch.request.stress_plan is not None
        else _rank_candidates(reports, batch.request.evaluation_policy)
    )
    # Capture the exact post-batch history, rather than adopting later activity.
    final = registry.campaign_snapshot(campaign_id)
    if (final.ledger_head_hash, final.history_hash) != (
        previous.ledger_head_hash,
        previous.history_hash,
    ):
        raise RunBlockedError("campaign changed before the complete batch manifest was sealed")
    manifest = {
        "schema_version": "quantfactory.certified-dev-batch.v1",
        "batch_contract": batch.to_dict(),
        "engine_identity": engine,
        "evidence_class": certificate.evidence_class,
        "execution_scope": (
            "DEV_M7_PREDECLARED_STRESS"
            if batch.request.stress_plan is not None
            else "DEV_FIXED_CATALOGUE_TRAIN_VALIDATION"
        ),
        "research_ready": False,
        "promotion_allowed": False,
        "promotion_blockers": batch_promotion_blockers(signed_batch_request.request),
        "initial_ledger_head_hash": initial.ledger_head_hash,
        "initial_campaign_history_hash": initial.history_hash,
        "final_ledger_head_hash": final.ledger_head_hash,
        "final_campaign_history_hash": final.history_hash,
        "execution_count": len(reports),
        "campaign_total_trial_count": final.trial_count,
        "item_report_hashes": [report["report_hash"] for report in reports],
        "item_evidence": [
            {**report["evidence"], "terminal_event_hash": report["terminal_event_hash"]}
            for report in reports
        ],
        "ranking": ranking,
        "selected_dev_candidate_id": next(
            (row["candidate_id"] for row in ranking if row["eligible_for_dev_ranking"]), None
        ),
    }
    manifest["manifest_hash"] = execution_contract_hash(manifest)
    evidence.write("manifest.json", manifest)
    return MappingProxyType({"manifest": manifest, "items": reports})
