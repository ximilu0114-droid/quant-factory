"""Read-only reconciliation of signed batch files against their actual ledger history.

This issues only a fact-verification receipt, never an execution capability or an
M7 pass. Historical prefixes are rebuilt from the independently verified registry;
later events remain visible and are never silently removed from campaign counts.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import stat
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from src.backtest.costs import CostConfig
from src.backtest.research_risk import _daily_nav, _fills, _ledger, _session
from src.data_access import DateWindow
from src.data_access.fs_safety import assert_trusted_creation_boundary
from src.experiments import ExperimentRegistry, ExperimentStatus
from src.experiments.registry import _event_from_row, _family_from_row
from src.productization.lifecycle import ApprovalRole, LifecycleError, LifecycleTrustPolicy

from . import execution_contract as single
from .batch_execution import (
    _assert_exact_transition,
    _ledger_statistics,
    _rank_candidates,
    batch_promotion_blockers,
)
from .batch_execution_contract import signed_research_batch_execution_request_from_dict
from .continuous_account import check_continuous_prefix, replay_window, scored_account
from .runtime import RunBlockedError

_SECRET = secrets.token_bytes(32)


def _fail(reason):
    raise RunBlockedError("certified batch evidence: " + reason)


class _EvidenceReader:
    def __init__(self, directory):
        path = assert_trusted_creation_boundary(Path(directory), label="batch evidence read")
        self.path = path.resolve(strict=True)
        self.descriptor = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        self.observed = {}

    def close(self):
        os.close(self.descriptor)

    def read(self, name):
        if Path(name).name != name or not name.endswith(".json"):
            _fail("nonlocal evidence locator")
        descriptor = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.descriptor
        )
        try:
            before = os.fstat(descriptor)
            if (
                not stat.S_ISREG(before.st_mode)
                or before.st_nlink != 1
                or before.st_size > 8 * 1024 * 1024
            ):
                _fail("bounded ordinary evidence file required")
            chunks = []
            remaining = 8 * 1024 * 1024 + 1
            while remaining:
                chunk = os.read(descriptor, min(65536, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            payload = b"".join(chunks)
            after = os.fstat(descriptor)
            identity = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            if remaining == 0 or identity(before) != identity(after):
                _fail("evidence file changed during bounded read")
        finally:
            os.close(descriptor)
        digest = hashlib.sha256(payload).hexdigest()
        if name in self.observed and self.observed[name] != digest:
            _fail("evidence file changed during verification")
        self.observed[name] = digest

        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    _fail("duplicate evidence JSON key")
                result[key] = value
            return result

        def invalid(_value):
            _fail("nonfinite evidence JSON")

        try:
            value = json.loads(payload, object_pairs_hook=unique, parse_constant=invalid)
            single._canonical(value)
        except (ValueError, TypeError, UnicodeDecodeError, RecursionError) as exc:
            raise RunBlockedError("invalid batch evidence JSON") from exc
        if not isinstance(value, dict):
            _fail("evidence JSON object required")
        return value, digest

    def recheck(self):
        info = os.fstat(self.descriptor)
        current = self.path.stat(follow_symlinks=False)
        if (info.st_dev, info.st_ino) != (current.st_dev, current.st_ino):
            _fail("evidence directory was replaced")
        for name in tuple(self.observed):
            self.read(name)


@dataclass(frozen=True, slots=True, init=False)
class VerifiedBatchEvidence:
    """Authenticated read-only facts; no source execution or promotion permission."""

    evidence_hash: str
    _body: Mapping
    _signature: str

    def __init__(self, *args, **kwargs):
        raise TypeError("VerifiedBatchEvidence can only be issued by reconciliation")

    def to_dict(self):
        assert_verified_batch_evidence(self)
        return {**single._plain(self._body), "evidence_hash": self.evidence_hash}


def assert_verified_batch_evidence(evidence):
    if type(evidence) is not VerifiedBatchEvidence:
        _fail("verified fact receipt required")
    try:
        digest = single.execution_contract_hash(evidence._body)
        valid = evidence.evidence_hash == digest and hmac.compare_digest(
            evidence._signature, hmac.new(_SECRET, digest.encode(), hashlib.sha256).hexdigest()
        )
    except (AttributeError, TypeError, ValueError):
        valid = False
    if not valid:
        _fail("fact receipt was forged or tampered")


def _owner_and_source(signed, trust, certificate, protocol):
    first = signed.request.items[0].execution
    if (
        not isinstance(trust, LifecycleTrustPolicy)
        or first.approval_trust_policy_hash != trust.policy_hash
    ):
        _fail("independent owner trust mismatch")
    try:
        key = trust.public_key(signed.key_id, role=ApprovalRole.RESEARCH_OWNER)
        Ed25519PublicKey.from_public_bytes(key).verify(
            signed.signature, single._canonical(signed.request.to_dict())
        )
    except (InvalidSignature, LifecycleError, ValueError) as exc:
        raise RunBlockedError("batch evidence owner signature verification failed") from exc
    single.assert_verified_research_data_certification(certificate)
    single._verify_protocol(first, protocol, certificate)
    for name in (
        "certificate_hash",
        "protocol_hash",
        "snapshot_id",
        "manifest_hash",
        "corporate_action_contract_hash",
        "corporate_action_schedule_hash",
    ):
        if getattr(first, name) != getattr(certificate, name):
            _fail("source certificate identity mismatch: " + name)
    cutoffs = certificate.to_dict()["scope"]["session_cutoffs"]
    if first.decision_cutoffs_hash != single.execution_contract_hash(cutoffs):
        _fail("source decision cutoffs mismatch")
    train = DateWindow(protocol.locked_oos_window.train_start, protocol.locked_oos_window.train_end)
    validation = DateWindow(train.end + timedelta(days=1), protocol.locked_oos_window.valid_end)
    for item in signed.request.items:
        request = item.execution
        if not (train if item.stage == "train" else validation).contains(
            DateWindow(**request.score_window)
        ):
            _fail("stage crosses sealed train/validation boundary")
        for window in (request.score_window, request.warmup_window, request.account_replay_window):
            if window is not None and (
                not certificate.window.contains(DateWindow(**window))
                or window["start"] not in cutoffs
                or window["end"] not in cutoffs
            ):
                _fail("uncertified score/warmup session")
        if request.warmup_window is not None and any(
            request.warmup_window["end"] < day < replay_window(request)["start"] for day in cutoffs
        ):
            _fail("warmup/score calendar gap")


def _registry_state(registry):
    if type(registry) is not ExperimentRegistry:
        _fail("real authority-bound registry required")
    # Only SELECTs occur here. One transaction protects the full independent
    # campaign and experiment-chain inventory from mixed-time reads.
    with registry._transaction() as connection:
        registry._verify_connection(connection)
        registry._campaign.require()
        families = tuple(
            _family_from_row(row)
            for row in connection.execute("SELECT * FROM experiment_families ORDER BY family_id")
        )
        events = tuple(
            _event_from_row(row)
            for row in connection.execute("SELECT * FROM experiment_events ORDER BY sequence")
        )
        campaign_events = registry._campaign._events(connection)
        return families, events, campaign_events, registry._campaign.authority


def _prefix(registry, state, campaign_id, *, experiment_sequence, campaign_sequence):
    families, events, campaign_events, _authority = state
    selected_events = tuple(event for event in events if event.sequence <= experiment_sequence)
    hashes = {event.event_hash for event in selected_events}
    selected_families = tuple(family for family in families if family.created_event_hash in hashes)
    selected_campaign = tuple(
        event for event in campaign_events if event.sequence <= campaign_sequence
    )
    return registry._campaign._build_snapshot(
        campaign_id, selected_families, selected_events, selected_campaign
    )


def _exact_hash(value, name):
    body = {key: item for key, item in value.items() if key != name}
    if value.get(name) != single.execution_contract_hash(body):
        _fail(name + " differs from complete content")


def _verify(directory, registry, approval_trust_policy, certificate, protocol, market_session=None):
    manifest, _ = directory.read("manifest.json")
    _exact_hash(manifest, "manifest_hash")
    declared, _ = directory.read("batch-request.json")
    if declared != {
        "batch_contract": manifest.get("batch_contract"),
        "engine_identity": manifest.get("engine_identity"),
        "status": "DECLARED_NOT_COMPLETED",
    }:
        _fail("declared batch and completed manifest differ")
    batch_body = manifest["batch_contract"]
    _exact_hash(batch_body, "contract_hash")
    signed = signed_research_batch_execution_request_from_dict(batch_body["signed_request"])
    _owner_and_source(signed, approval_trust_policy, certificate, protocol)
    if market_session is not None:
        from .batch_risk import assert_batch_risk_session

        assert_batch_risk_session(market_session, certificate, protocol)
    expected_batch = {
        "schema_version": "quantfactory.verified-research-batch-execution.v1",
        "signed_request": signed.to_dict(),
        "evidence_class": certificate.evidence_class,
        "research_ready": False,
        "executable": False,
    }
    if batch_body != {
        **expected_batch,
        "contract_hash": single.execution_contract_hash(expected_batch),
    }:
        _fail("batch contract has unsupported authority claims")
    if (
        single.execution_contract_hash(manifest["engine_identity"])
        != signed.request.execution_engine_identity_hash
    ):
        _fail("recorded execution implementation differs from signature")
    state = _registry_state(registry)
    families, events, campaign_events, authority = state
    event_by_hash = {event.event_hash: event for event in events}
    first_request = signed.request.items[0].execution
    campaign_id = first_request.campaign_identity["campaign_id"]
    if authority.content_hash != first_request.campaign_identity["authority_hash"]:
        _fail("batch belongs to another independently configured campaign authority")
    proofs = []
    for item in signed.request.items:
        matches = [
            claim
            for claim in campaign_events
            if claim.kind == "trial_claim"
            and claim.campaign_id == campaign_id
            and claim.payload.get("family_id") == item.execution.family_id
            and claim.payload.get("run_id") == item.execution.run_id
            and claim.payload.get("attempt_number") == item.execution.attempt_number
            and claim.payload.get("stage") == f"certified_batch.{item.stage}"
        ]
        if len(matches) != 1:
            _fail("catalogue item lacks its unique actual batch-stage claim")
        claim = matches[0]
        started = event_by_hash[claim.payload["experiment_event_hash"]]
        terminals = [
            event
            for event in events
            if event.family_id == item.execution.family_id
            and event.context.get("run_id") == item.execution.run_id
            and event.attempt_number == item.execution.attempt_number
            and event.stage == f"certified_batch.{item.stage}"
        ]
        if len(terminals) != 1 or terminals[0].status is not ExperimentStatus.SUCCESS:
            _fail("catalogue item lacks one real SUCCESS terminal")
        terminal = terminals[0]
        if (
            started.sequence >= terminal.sequence
            or started.status is not ExperimentStatus.STARTED
            or datetime.fromisoformat(started.created_at)
            >= datetime.fromisoformat(item.execution.expires_at)
        ):
            _fail("execution chronology or approval expiry mismatch")
        proofs.append((claim, started, terminal))
    first_claim, first_started, _ = proofs[0]
    initial = _prefix(
        registry,
        state,
        campaign_id,
        experiment_sequence=first_started.sequence - 1,
        campaign_sequence=first_claim.sequence - 1,
    )
    if (initial.ledger_head_hash, initial.history_hash) != (
        first_request.expected_ledger_head_hash,
        first_request.expected_campaign_history_hash,
    ):
        _fail("signed initial history does not match the actual ledger prefix")
    if (
        initial.trial_count + signed.request.total_execution_budget
        > initial.campaign.total_trial_budget
    ):
        _fail("batch exceeded the independently signed global budget")
    previous = initial
    reports = []
    curves = []
    observations = []
    risk_recomputations = []
    quote_cache = {}
    account_prefixes = {}
    for index, (item, (claim, started, terminal)) in enumerate(
        zip(signed.request.items, proofs, strict=True)
    ):
        revision = next(
            (
                revision
                for revision in previous.revisions
                if revision.content_hash == item.execution.campaign_identity["revision_hash"]
            ),
            None,
        )
        family = next(
            (
                family
                for family in previous.families
                if family.family_id == item.execution.family_id
            ),
            None,
        )
        if (
            revision is None
            or family is None
            or family.definition.get("campaign_binding", {}).get("campaign_revision_hash")
            != revision.content_hash
        ):
            _fail("candidate family/revision was not present in the approved prefix")
        identity = {
            "campaign_id": campaign_id,
            "campaign_hash": revision.campaign.content_hash,
            "revision_hash": revision.content_hash,
            "authority_hash": authority.content_hash,
            "analysis_policy_hash": revision.campaign.analysis_policy_hash,
        }
        if dict(item.execution.campaign_identity) != identity:
            _fail("candidate campaign identity mismatch")
        request = replace(
            item.execution,
            expected_ledger_head_hash=previous.ledger_head_hash,
            expected_campaign_history_hash=previous.history_hash,
        )
        child_body = {
            "schema_version": "quantfactory.verified-batch-item-execution.v1",
            "batch_contract_hash": batch_body["contract_hash"],
            "catalogue_index": index,
            "item_hash": item.item_hash,
            "execution_request": request.to_dict(),
            **(
                {"stress_scenario": item.window_id}
                if signed.request.stress_plan is not None
                else {}
            ),
            "evidence_class": certificate.evidence_class,
            "research_ready": False,
        }
        child = {**child_body, "contract_hash": single.execution_contract_hash(child_body)}
        binding = {
            "batch_contract_hash": batch_body["contract_hash"],
            "catalogue_index": index,
            "item_hash": item.item_hash,
            "candidate_id": item.candidate_id,
            "window_id": item.window_id,
            "stage": item.stage,
            "score_window": single._plain(request.score_window),
            "warmup_window": single._plain(request.warmup_window),
            "artifact_hash": request.artifact_hash,
            "parameters_hash": single.execution_contract_hash(request.parameters),
            "execution_contract_hash": child["contract_hash"],
        }
        context = {
            "run_id": request.run_id,
            "protocol_hash": request.protocol_hash,
            "actor": request.actor,
            "purpose": "research",
            "batch_contract_hash": batch_body["contract_hash"],
            "batch_id": signed.request.batch_id,
        }
        if (
            started.stage != f"certified_batch.{item.stage}.started"
            or started.payload != binding
            or started.context != context
            or terminal.context != context
        ):
            _fail("actual start/context differs from exact signed catalogue binding")
        claimed = _prefix(
            registry,
            state,
            campaign_id,
            experiment_sequence=started.sequence,
            campaign_sequence=claim.sequence,
        )
        _assert_exact_transition(previous, claimed, started=started)
        completed = _prefix(
            registry,
            state,
            campaign_id,
            experiment_sequence=terminal.sequence,
            campaign_sequence=claim.sequence,
        )
        _assert_exact_transition(claimed, completed, started=started, terminal=terminal)
        item_file, digest = directory.read(f"item-{index:04d}.json")
        single._exact(
            item_file, {"report", "ledger", "completion_authority"}, "batch item evidence"
        )
        if item_file["completion_authority"] != "PERSISTENT_CAMPAIGN_LEDGER":
            _fail("unsupported item completion authority")
        report, ledger = item_file["report"], item_file["ledger"]
        _exact_hash(report, "report_hash")
        payload = _ledger(ledger, report["ledger_hash"], CostConfig(**dict(request.cost_config)))
        if certificate.evidence_class == "PRODUCTION" and any(
            row.get("event_type") == "source_factor_revision"
            for row in payload["corporate_actions"]
        ):
            _fail("DEV factor revisions cannot appear in production execution evidence")
        if certificate.evidence_class == "PRODUCTION" and any(
            row.get("event_type") == "dev_suspended_ex_date_mark"
            for row in payload["corporate_actions"]
        ):
            _fail("DEV suspended references cannot appear in production execution evidence")
        if (
            payload["corporate_action_mode"] != "explicit"
            or payload.get("corporate_action_schedule_hash")
            != request.corporate_action_schedule_hash
            or payload["use_adjusted_signal_prices"] != (request.signal_price == "adjusted")
            or str(payload["start_date"])[:10] != replay_window(request)["start"]
            or str(payload["end_date"])[:10] != request.score_window["end"]
        ):
            _fail("complete ledger execution settings differ from approval")
        days, _navs = _daily_nav(
            payload,
            [
                _session(day, "certified calendar")
                for day in sorted(certificate.to_dict()["scope"]["session_cutoffs"])
            ],
        )
        _fills(payload, days)
        statistics = _ledger_statistics(
            SimpleNamespace(ledger_payload=ledger, ledger_hash=report["ledger_hash"]),
            request,
            certificate,
        )
        check_continuous_prefix(item, payload, account_prefixes)
        risk = report["risk_measurement"]
        if (
            risk.get("schema_version") != "quantfactory.research-risk-measurements.v1"
            or risk.get("ledger_hash") != report["ledger_hash"]
            or risk.get("measurement_contract_hash")
            != single.execution_contract_hash(request.risk_measurement_contract)
            or risk.get("policy_hash") != single.execution_contract_hash(request.risk_policy)
        ):
            _fail("risk report is not bound to the signed ledger and risk policy")
        if market_session is not None:
            from .batch_risk import load_certified_risk_quotes, recompute_batch_item_risk

            history_start = (
                request.warmup_window["start"]
                if request.warmup_window is not None
                else replay_window(request)["start"]
            )
            key = (history_start, request.score_window["end"])
            if key not in quote_cache:
                quote_cache.clear()  # Retain at most one bounded materialization.
                quote_cache[key] = load_certified_risk_quotes(
                    session=market_session, certificate=certificate, window=DateWindow(*key)
                )
            recomputed = recompute_batch_item_risk(
                payload=payload,
                request=request,
                certificate=certificate,
                quotes=quote_cache[key],
                stress=signed.request.stress_plan is not None,
            )
            if recomputed != risk:
                _fail("recorded risk measurements differ from certified market recomputation")
            risk_recomputations.append(
                {
                    "catalogue_index": index,
                    "ledger_hash": report["ledger_hash"],
                    "risk_measurement_hash": single.execution_contract_hash(recomputed),
                }
            )
        expected_report = {
            "schema_version": "quantfactory.certified-batch-item.v1",
            **binding,
            "evidence_class": certificate.evidence_class,
            "research_ready": False,
            "promotion_allowed": False,
            "claim_event_hash": started.event_hash,
            "ledger_hash": report["ledger_hash"],
            "risk_measurement": risk,
            "statistics": statistics,
            "execution_contract": child,
        }
        expected_report["report_hash"] = single.execution_contract_hash(expected_report)
        evidence_locator = {"file": f"item-{index:04d}.json", "sha256": digest}
        if report != expected_report or terminal.payload != {
            **binding,
            "report_hash": report["report_hash"],
            "ledger_hash": report["ledger_hash"],
            "evidence": evidence_locator,
        }:
            _fail("item report/file is not the exact evidence committed by the real terminal")
        receipt, _ = directory.read(f"item-{index:04d}-terminal.json")
        if receipt != {
            "status": "success",
            "terminal_event_hash": terminal.event_hash,
            "claim_event_hash": started.event_hash,
            "evidence": evidence_locator,
        }:
            _fail("terminal receipt differs from persistent history")
        reports.append(
            {
                **report,
                "evidence": evidence_locator,
                "terminal_event_hash": terminal.event_hash,
                "campaign_claim_event_hash": claim.event_hash,
            }
        )
        score_base, scored = scored_account(payload, request, certificate)
        score_orders = [
            row
            for row in payload["orders"]
            if request.score_window["start"] <= str(row["date"])[:10] <= request.score_window["end"]
        ]
        score_trades = [
            row
            for row in payload["trades"]
            if request.score_window["start"] <= str(row["date"])[:10] <= request.score_window["end"]
        ]
        observations.append(
            {
                "catalogue_index": index,
                "ledger_hash": report["ledger_hash"],
                "total_return": statistics["total_return_after_costs"],
                "max_drawdown": -statistics["max_drawdown"],
                "total_cost": math.fsum(float(row["total_cost"]) for row in score_trades),
                "requested_shares": sum(row["desired_shares"] for row in score_orders),
                "dealt_shares": sum(row["dealt_shares"] for row in score_orders),
                "trade_count": len(score_trades),
                "order_count": len(score_orders),
                "rejected_order_count": sum(row["status"] == "rejected" for row in score_orders),
                "partial_order_count": sum(row["status"] == "partial" for row in score_orders),
            }
        )
        curves.append(
            {
                "catalogue_index": index,
                "ledger_hash": report["ledger_hash"],
                "initial_cash": score_base,
                "dates": [_session(row["date"], "score session").isoformat() for row in scored],
                "portfolio_nav": [row["nav"] for row in scored],
            }
        )
        previous = completed
    ranking = (
        []
        if signed.request.stress_plan is not None
        else _rank_candidates(reports, signed.request.evaluation_policy)
    )
    expected_manifest = {
        "schema_version": "quantfactory.certified-dev-batch.v1",
        "batch_contract": batch_body,
        "engine_identity": manifest["engine_identity"],
        "evidence_class": certificate.evidence_class,
        "execution_scope": (
            "DEV_M7_PREDECLARED_STRESS"
            if signed.request.stress_plan is not None
            else "DEV_FIXED_CATALOGUE_TRAIN_VALIDATION"
        ),
        "research_ready": False,
        "promotion_allowed": False,
        "promotion_blockers": batch_promotion_blockers(signed.request),
        "initial_ledger_head_hash": initial.ledger_head_hash,
        "initial_campaign_history_hash": initial.history_hash,
        "final_ledger_head_hash": previous.ledger_head_hash,
        "final_campaign_history_hash": previous.history_hash,
        "execution_count": len(reports),
        "campaign_total_trial_count": previous.trial_count,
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
    expected_manifest["manifest_hash"] = single.execution_contract_hash(expected_manifest)
    if manifest != expected_manifest:
        _fail("complete manifest, counts, ranking or historical prefix mismatch")
    current = registry._campaign._build_snapshot(campaign_id, families, events, campaign_events)
    if market_session is not None:
        assert_batch_risk_session(market_session, certificate, protocol)
    directory.recheck()
    if _registry_state(registry) != state:
        _fail("independent registry changed during evidence reconciliation")
    return {
        "schema_version": "quantfactory.verified-batch-evidence.v1",
        "status": "FIXED_BATCH_FILES_AND_EXECUTION_HISTORY_VERIFIED",
        "evidence_class": certificate.evidence_class,
        "batch_manifest_hash": manifest["manifest_hash"],
        "original_file_hashes": dict(sorted(directory.observed.items())),
        "batch_contract_hash": batch_body["contract_hash"],
        "campaign_id": campaign_id,
        "batch_request_hash": signed.request.request_hash,
        "signed_catalogue": signed.to_dict(),
        "source_identity": {
            "certificate_hash": certificate.certificate_hash,
            "snapshot_id": certificate.snapshot_id,
            "manifest_hash": certificate.manifest_hash,
            "authorized_window": certificate.window.to_dict(),
            "universe_id": certificate.universe_id,
            "benchmark_id": certificate.benchmark_id,
            "benchmark_return_basis": certificate.benchmark_return_basis,
        },
        "execution_curves": curves,
        "execution_observations": observations,
        "stress_source_cross_binding_required": signed.request.stress_plan is not None,
        "execution_count": len(reports),
        "strategy_candidate_count": len(ranking),
        "current_campaign_trial_count": current.trial_count,
        "initial_ledger_head_hash": initial.ledger_head_hash,
        "initial_campaign_history_hash": initial.history_hash,
        "completed_ledger_head_hash": previous.ledger_head_hash,
        "completed_campaign_history_hash": previous.history_hash,
        "current_ledger_head_hash": current.ledger_head_hash,
        "current_campaign_history_hash": current.history_hash,
        "later_campaign_history_present": (current.ledger_head_hash, current.history_hash)
        != (previous.ledger_head_hash, previous.history_hash),
        "execution_claims": [
            {
                "catalogue_index": report["catalogue_index"],
                "candidate_id": report["candidate_id"],
                "window_id": report["window_id"],
                "stage": report["stage"],
                "campaign_claim_event_hash": report["campaign_claim_event_hash"],
                "started_event_hash": report["claim_event_hash"],
                "terminal_event_hash": report["terminal_event_hash"],
                "ledger_hash": report["ledger_hash"],
                "evidence": report["evidence"],
            }
            for report in reports
        ],
        "ranking": ranking,
        "executable": False,
        "research_ready": False,
        "promotion_allowed": False,
        "market_risk_recomputed": market_session is not None,
        "risk_recomputations": risk_recomputations,
        "continuous_account_verified": all(
            item.execution.account_replay_window is not None for item in signed.request.items
        ),
        "blockers": [
            "certified_benchmark_curve_and_m7_scenario_execution_required",
            "campaign_complete_family_analysis_required",
            *(
                ["market_risk_requires_certified_snapshot_recomputation"]
                if market_session is None
                else []
            ),
        ],
    }


def verify_certified_batch_evidence(
    *,
    evidence_directory,
    registry,
    approval_trust_policy,
    certificate,
    protocol,
    market_session=None,
    exposure_receipt=None,
    expected_campaign_history_hash=None,
):
    """Read and independently reconcile a completed batch; never execute source code."""
    reader = _EvidenceReader(evidence_directory)
    try:
        body = _verify(
            reader, registry, approval_trust_policy, certificate, protocol, market_session
        )
    finally:
        reader.close()
    if exposure_receipt is not None:
        from src.experiments.independence import review_campaign_snapshot

        before = review_campaign_snapshot(
            registry, body["campaign_id"], exposure_receipt, expected_campaign_history_hash
        )
        body.update(
            current_ledger_head_hash=before.ledger_head_hash,
            current_campaign_history_hash=before.history_hash,
            current_campaign_trial_count=before.trial_count,
            later_campaign_history_present=(before.ledger_head_hash, before.history_hash)
            != (body["completed_ledger_head_hash"], body["completed_campaign_history_hash"]),
        )
    digest = single.execution_contract_hash(body)
    result = object.__new__(VerifiedBatchEvidence)
    for name, value in {
        "evidence_hash": digest,
        "_body": single._freeze(body),
        "_signature": hmac.new(_SECRET, digest.encode(), hashlib.sha256).hexdigest(),
    }.items():
        object.__setattr__(result, name, value)
    assert_verified_batch_evidence(result)
    return result
