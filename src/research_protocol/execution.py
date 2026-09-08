"""Closed, single-candidate DEV execution from independently verified approvals.

This entry point owns strategy construction, market-data materialization, the
permanent campaign claim, and risk checks. A data-only authorization still cannot
be used by generic optimization, generation, or Web execution entry points.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, time
from pathlib import Path
from types import MappingProxyType
from zoneinfo import ZoneInfo

from src.data_access import DateWindow, DevDataSession
from src.experiments import ExperimentRegistry, ExperimentStatus
from src.research_certification import assert_verified_research_data_certification
from src.strategy_factory.artifact import strategy_artifact_from_dict, validate_strategy_parameters

from .execution_contract import (
    assert_verified_research_execution_contract,
    execution_contract_hash,
    verify_signed_research_execution_request,
)
from .runtime import RunBlockedError, verify_research_run_authorization

_ACTIVE_EXECUTION: ContextVar[tuple | None] = ContextVar("certified_dev_execution", default=None)
_EXECUTION_FIELDS = frozenset(
    {
        "$open",
        "$high",
        "$low",
        "$close",
        "$pre_close",
        "$volume",
        "$amount",
        "$factor",
        "$up_limit",
        "$down_limit",
    }
)
_STAGE = "certified_backtest"


def execution_engine_identity() -> dict:
    """Record the actual installed implementation and dependency versions for replay."""
    source_root = Path(__file__).resolve().parents[1]
    inventory = []
    for path in sorted(source_root.rglob("*.py")):
        if path.is_symlink():
            raise RunBlockedError("execution source inventory cannot contain symlinks")
        inventory.append(
            {
                "module": path.relative_to(source_root).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return {
        "schema_version": "quantfactory.execution-engine-identity.v1",
        "source_manifest_hash": execution_contract_hash(inventory),
        "python_executable_hash": hashlib.sha256(
            Path(sys.executable).resolve().read_bytes()
        ).hexdigest(),
        "python_version": platform.python_version(),
        "platform": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scipy", "pyqlib", "psutil", "cryptography")
        },
    }


def assert_execution_session_scope(session: DevDataSession) -> None:
    """Check the live private scope at every existing strategy-data entry point."""
    active = _ACTIVE_EXECUTION.get()
    if active is None or active[0] is not session:
        raise RunBlockedError("DEV_DATA_ONLY does not authorize strategy execution")
    _, authorization, contract = active
    identity = verify_research_run_authorization(authorization)
    from .batch_execution_contract import (
        VerifiedBatchItemExecutionContract,
        assert_verified_batch_item_execution_contract,
    )

    if type(contract) is VerifiedBatchItemExecutionContract:
        assert_verified_batch_item_execution_contract(contract)
    else:
        assert_verified_research_execution_contract(contract)
    request = contract.request
    if (
        not contract.production_eligible
        or request.run_id != authorization.run_id
        or request.certificate_hash != identity["certificate_hash"]
        or request.manifest_hash != identity["manifest_hash"]
        or request.data_approval_request_hash != identity["approval_request_hash"]
        or datetime.fromisoformat(request.expires_at) <= datetime.now(UTC)
    ):
        raise RunBlockedError("certified execution scope was replaced or expired")


@contextmanager
def _execution_scope(session, authorization, contract):
    token = _ACTIVE_EXECUTION.set((session, authorization, contract))
    try:
        assert_execution_session_scope(session)
        yield
    finally:
        _ACTIVE_EXECUTION.reset(token)


def _campaign_identity(registry, revision):
    return {
        "campaign_id": revision.campaign.campaign_id,
        "campaign_hash": revision.campaign.content_hash,
        "revision_hash": revision.content_hash,
        "authority_hash": registry.campaign_authority.content_hash,
        "analysis_policy_hash": revision.campaign.analysis_policy_hash,
    }


def _check_supported_execution(request, certificate, artifact, revision, session):
    if request.purpose != "backtest":
        raise RunBlockedError("this closed executor supports signed backtest requests only")
    if request.artifact_hash != artifact.artifact_hash:
        raise RunBlockedError("execution artifact differs from owner approval")
    validate_strategy_parameters(artifact, request.parameters)
    required = _EXECUTION_FIELDS | set(artifact.contract.required_fields)
    if not required <= set(certificate.fields):
        raise RunBlockedError(
            "certified execution fields missing: "
            + ", ".join(sorted(required - set(certificate.fields)))
        )
    if (
        certificate.universe_id != revision.campaign.universe_id
        or certificate.benchmark_id != revision.campaign.benchmark_id
        or certificate.benchmark_return_basis != revision.campaign.benchmark_return_basis
        or certificate.manifest_hash not in revision.campaign.snapshot_lineage
        or not revision.campaign.development_window.contains(session.physical_snapshot_window())
    ):
        raise RunBlockedError("actual certified physical data scope differs from campaign")
    costs = request.cost_config
    if (
        costs["trade_unit"] != 100
        or costs["enforce_board_lot_rules"] is not True
        or costs["stamp_tax_mode"] != "historical"
        or costs["transfer_fee_mode"] != "historical"
        or costs["volume_reference"] != "previous_day"
        or costs["volume_unit_multiplier"] != 100
    ):
        raise RunBlockedError("execution settings are outside the certified A-share rule contract")
    cutoffs = certificate.to_dict()["scope"]["session_cutoffs"]
    for day, value in cutoffs.items():
        cutoff = datetime.fromisoformat(value).astimezone(ZoneInfo("Asia/Shanghai"))
        if cutoff.date().isoformat() != day or cutoff.time() < time(15):
            raise RunBlockedError("close strategy requires same-session post-close decision cutoff")
    if artifact.contract.signal_time != "close" or artifact.contract.execution_time != "next_open":
        raise RunBlockedError("unsupported strategy decision/execution timing")
    # The closed kernel explicitly creates a new cash-only account for this
    # signed score window. Historical events remain in the unchanged schedule;
    # the runner records zero prestart ownership rather than dropping events.
    from .continuous_account import replay_window

    if replay_window(request)["start"] not in cutoffs:
        raise RunBlockedError("new account start must be a certified execution session")
    # The dependency root is readable by the OS worker. It cannot also contain
    # the DEV/Locked data tree or a checkout with owner credentials.
    from src.strategy_factory.strict_runtime import _runtime_roots

    for data_root in (session.raw_root(), session.qlib_root()):
        if any(data_root.resolve().is_relative_to(root) for root in _runtime_roots()):
            raise RunBlockedError("market-data root overlaps isolated worker dependency roots")


def _execute_verified_kernel(*, session, certificate, contract, artifact):
    """Materialize authenticated data and own the entire simulation; no caller callbacks."""
    from src.backtest.corporate_action_events import FreshAccountCorporateActionInitialization
    from src.backtest.costs import CostConfig
    from src.backtest.file_exchange import FileFeatureExchange
    from src.backtest.research_risk import (
        research_risk_policy_from_dict,
        risk_measurement_contract_from_dict,
        validate_research_executed_fills,
        validate_research_target_weights,
    )
    from src.backtest.runner import DailyBacktestRunner, Strategy
    from src.data_layer.index_universe import load_point_in_time_index_universe
    from src.strategy_factory.adapter import instantiate_strategy_artifact
    from src.strategy_factory.strict_runtime import StrictRuntimePolicy

    request = contract.request
    from .continuous_account import replay_window

    score = DateWindow(**replay_window(request))
    history_start = (
        request.warmup_window["start"]
        if request.warmup_window is not None
        else score.start.isoformat()
    )
    runtime_values = dict(request.runtime_policy)
    runtime_values.pop("schema_version")
    runtime_policy = StrictRuntimePolicy(**runtime_values)
    costs = CostConfig(**dict(request.cost_config))
    risk_policy = research_risk_policy_from_dict(request.risk_policy)
    measurement = risk_measurement_contract_from_dict(request.risk_measurement_contract)
    universe = load_point_in_time_index_universe(session, certificate.universe_id)
    if not universe.all_members <= frozenset(certificate.securities):
        raise RunBlockedError("runtime universe contains uncertified instruments")
    exchange = FileFeatureExchange(
        codes=list(certificate.securities),
        start_time=score.start.isoformat(),
        end_time=score.end.isoformat(),
        history_start_time=history_start,
        data_session=session,
        deal_price=("$open", "$open"),
        unknown_st_policy="block",
    )
    quotes = exchange.quote_df
    required_flags = {"market_state_known", "official_limit_available", "limit_rule_known"}
    if not required_flags <= set(quotes.columns) or not quotes["market_state_known"].eq(True).all():
        raise RunBlockedError("materialized execution market-state evidence is incomplete")
    active_prices = quotes["$open"].gt(0) | quotes["$close"].gt(0)
    if not (
        quotes.loc[active_prices, "official_limit_available"].eq(True).all()
        and quotes.loc[active_prices, "limit_rule_known"].eq(True).all()
    ):
        raise RunBlockedError("materialized execution price-limit evidence is incomplete")
    inner = instantiate_strategy_artifact(
        artifact,
        parameters=request.parameters,
        strict_runtime_policy=runtime_policy,
        state_contract=request.state_contract,
    )

    class CheckedStrategy(Strategy):
        def generate_target(self, trade_date, current_holdings, history, cash):
            assert_execution_session_scope(session)
            target = inner.generate_target(trade_date, current_holdings, history, cash)
            if target is not None:
                validate_research_target_weights(
                    target,
                    policy=risk_policy,
                    measurement_contract=measurement,
                    allowed_codes=certificate.securities,
                )
            return target

    runner = DailyBacktestRunner(
        exchange=exchange,
        strategy=CheckedStrategy(),
        init_cash=request.init_cash,
        cost_cfg=costs,
        start_date=score.start.isoformat(),
        end_date=score.end.isoformat(),
        use_adjusted_signal_prices=request.signal_price == "adjusted",
        corporate_action_mode="explicit",
        explicit_corporate_actions=certificate.corporate_action_instructions,
        explicit_account_initialization=FreshAccountCorporateActionInitialization(
            account_start=score.start,
            initial_cash=request.init_cash,
            corporate_action_schedule_hash=certificate.corporate_action_schedule_hash,
        ),
        strict_target_validation=True,
        max_stale_mark_sessions=request.max_stale_mark_sessions,
        point_in_time_universe=universe,
    )
    result = runner.run()
    if result.corporate_action_schedule_hash != request.corporate_action_schedule_hash:
        raise RunBlockedError("actual runner corporate-action schedule differs from approval")
    measurement_report = validate_research_executed_fills(
        ledger_payload=result.ledger_payload,
        expected_ledger_hash=result.ledger_hash,
        policy=risk_policy,
        cost_config=costs,
        measurement_contract=measurement,
        quote_df=exchange.quote_df,
        market_sessions=sorted(certificate.to_dict()["scope"]["session_cutoffs"]),
        execution_participation_cap=(
            costs.volume_participation if "stress_scenario" in contract.to_dict() else None
        ),
    )
    return result, measurement_report


def run_certified_backtest(
    *,
    signed_execution_request,
    data_authorization,
    certificate,
    protocol,
    session,
    registry,
    approval_trust_policy,
    artifact,
):
    """Verify, atomically consume one signed trial, simulate, and persist its outcome."""
    if type(session) is not DevDataSession or type(registry) is not ExperimentRegistry:
        raise RunBlockedError("real sealed DEV session and authority-bound registry required")
    data_identity = verify_research_run_authorization(data_authorization)
    if session._research_authorization is not data_authorization:
        raise RunBlockedError("execution must use the exact data-authorized session")
    session._verified_research_identity()
    assert_verified_research_data_certification(certificate)
    if certificate.evidence_class != "PRODUCTION":
        raise RunBlockedError("synthetic certificates cannot grant production execution")
    request = signed_execution_request.request
    if (
        request.run_id != data_authorization.run_id
        or request.actor != data_identity["actor"]
        or request.purpose != data_authorization.purpose
    ):
        raise RunBlockedError("signed execution run, actor or purpose differs from data approval")
    if (
        request.certificate_hash != data_identity["certificate_hash"]
        or request.manifest_hash != data_identity["manifest_hash"]
        or request.snapshot_id != data_identity["snapshot_id"]
        or request.protocol_hash != data_authorization.protocol_hash
        or request.data_approval_request_hash != data_identity["approval_request_hash"]
    ):
        raise RunBlockedError("signed execution certificate/snapshot differs from data approval")
    revision = registry.assert_family_campaign(
        request.family_id, request.campaign_identity["revision_hash"]
    )
    snapshot = registry.campaign_snapshot(revision.campaign.campaign_id)
    contract = verify_signed_research_execution_request(
        signed_execution_request,
        approval_trust_policy=approval_trust_policy,
        certificate=certificate,
        protocol=protocol,
        expected_data_approval_request_hash=data_identity["approval_request_hash"],
        expected_campaign_identity=_campaign_identity(registry, revision),
        expected_ledger_head_hash=snapshot.ledger_head_hash,
        expected_campaign_history_hash=snapshot.history_hash,
    )
    verified_artifact = strategy_artifact_from_dict(artifact.to_dict())
    _check_supported_execution(request, certificate, verified_artifact, revision, session)
    engine = execution_engine_identity()
    context = {
        "run_id": request.run_id,
        "protocol_hash": request.protocol_hash,
        "actor": request.actor,
        "purpose": "research",
        "execution_request_hash": request.request_hash,
    }
    claim = registry.claim_attempt(
        context=context,
        family_id=request.family_id,
        attempt_number=request.attempt_number,
        stage=_STAGE,
        payload={
            "execution_contract_hash": contract.contract_hash,
            "artifact_hash": request.artifact_hash,
        },
        expected_campaign_head_hash=request.expected_ledger_head_hash,
        expected_campaign_history_hash=request.expected_campaign_history_hash,
    )
    try:
        with _execution_scope(session, data_authorization, contract):
            result, risk = _execute_verified_kernel(
                session=session,
                certificate=certificate,
                contract=contract,
                artifact=verified_artifact,
            )
            # Revalidate every snapshot byte and the session capability before
            # claiming success; generated code never receives a filesystem root.
            session.physical_snapshot_window()
            assert_execution_session_scope(session)
            if execution_engine_identity() != engine:
                raise RunBlockedError("execution implementation changed during the signed trial")
        report = {
            "schema_version": "quantfactory.certified-dev-backtest.v1",
            "evidence_class": certificate.evidence_class,
            "execution_scope": "DEV_SINGLE_BACKTEST",
            "research_ready": False,
            "promotion_allowed": False,
            "promotion_blockers": ["batch_m6_m7_execution_and_lifecycle_evidence_required"],
            "execution_contract": contract.to_dict(),
            "claim_event_hash": claim.event_hash,
            "engine_identity": engine,
            "ledger_hash": result.ledger_hash,
            "risk_measurement": risk.to_dict(),
            "runtime_policy_hash": execution_contract_hash(request.runtime_policy),
            "memory_enforcement": "PARENT_RSS_MONITOR_NOT_KERNEL_ALLOCATION_QUOTA",
            "state_contract": request.state_contract,
            "declared_holding_horizon_enforcement": "NOT_CERTIFIED_FOR_BATCH_PURGING",
        }
        report["report_hash"] = execution_contract_hash(report)
        terminal = registry.record_attempt(
            context=context,
            family_id=request.family_id,
            attempt_number=request.attempt_number,
            stage=_STAGE,
            status=ExperimentStatus.SUCCESS,
            payload={"report_hash": report["report_hash"], "ledger_hash": result.ledger_hash},
        )
        return result, MappingProxyType(
            {"report": report, "terminal_event_hash": terminal.event_hash}
        )
    except BaseException as exc:
        # Even process termination or an unavailable sandbox consumes the claim.
        # Record only a class, not potentially sensitive generated-code errors.
        registry.record_attempt(
            context=context,
            family_id=request.family_id,
            attempt_number=request.attempt_number,
            stage=_STAGE,
            status=ExperimentStatus.ERROR,
            payload={
                "error_type": type(exc).__name__,
                "execution_contract_hash": contract.contract_hash,
            },
        )
        raise
