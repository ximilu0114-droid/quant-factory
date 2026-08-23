"""Append-only no-order forward-observation ledger.

The ledger freezes a close-time decision before the next session's market data
arrives, then binds a later M2 replay to that immutable decision. Historical
drills use the same schema. Forward observation is optional diagnostic evidence
and never blocks strategy export.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import stat
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any
from uuid import uuid4

from src.backtest.runner import hash_backtest_ledger_payload
from src.backtest.settlement import A_SHARE_EQUITY_T1_MODEL_ID
from src.data_access import DataAccessDenied, DevDataSession
from src.data_access.fs_safety import (
    UnsafeFilesystemBoundary,
    assert_trusted_creation_boundary,
    assert_trusted_directory_ancestors,
)
from src.data_access.types import market_date, parse_date
from src.data_layer.market_calendar import load_sealed_market_calendar

_GENESIS_HASH = "0" * 64
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SNAPSHOT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SECURITY_CODE_RE = re.compile(r"^\d{6}\.(?:SH|SZ|BJ)$")
_EVENT_TYPES = frozenset({"campaign", "decision", "replay", "review"})


class ForwardObservationMode(str, Enum):
    """Whether a campaign may accumulate genuine future observations."""

    LIVE_FORWARD = "LIVE_FORWARD"
    HISTORICAL_DRILL = "HISTORICAL_DRILL"


class ForwardReviewAction(str, Enum):
    """Append-only human actions over immutable forward objects."""

    COMMENT = "COMMENT"
    APPROVE = "APPROVE"
    REJECT = "REJECT"
    FREEZE = "FREEZE"
    EXPLAIN = "EXPLAIN"


class ForwardObservationError(RuntimeError):
    """A forward record is invalid, unsafe, conflicting, or tampered."""


@dataclass(frozen=True, slots=True)
class ForwardCampaign:
    campaign_id: str
    definition: Mapping[str, object]
    registered_at: datetime
    registered_by: str
    object_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "definition", _frozen_mapping(self.definition, "definition"))

    @property
    def mode(self) -> ForwardObservationMode:
        return ForwardObservationMode(self.definition["mode"])

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.forward-campaign.v1",
            "campaign_id": self.campaign_id,
            "definition": _thaw_json(self.definition),
            "registered_at": self.registered_at.isoformat(),
            "registered_by": self.registered_by,
            "object_hash": self.object_hash,
        }


@dataclass(frozen=True, slots=True)
class ForwardDecision:
    campaign_id: str
    signal_session: date
    execution_session: date
    recorded_at: datetime
    recorded_by: str
    input_data: Mapping[str, object]
    signals: Mapping[str, object]
    target_weights: Mapping[str, float]
    theoretical_orders: tuple[Mapping[str, object], ...]
    theoretical_orders_hash: str
    record_mode: str
    request_hash: str
    decision_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_data", _frozen_mapping(self.input_data, "input_data"))
        object.__setattr__(self, "signals", _frozen_mapping(self.signals, "signals"))
        object.__setattr__(
            self,
            "target_weights",
            _frozen_mapping(self.target_weights, "target_weights"),
        )
        object.__setattr__(
            self,
            "theoretical_orders",
            tuple(_frozen_mapping(item, "theoretical_order") for item in self.theoretical_orders),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.forward-decision.v1",
            "campaign_id": self.campaign_id,
            "signal_session": self.signal_session.isoformat(),
            "execution_session": self.execution_session.isoformat(),
            "recorded_at": self.recorded_at.isoformat(),
            "recorded_by": self.recorded_by,
            "input_data": _thaw_json(self.input_data),
            "signals": _thaw_json(self.signals),
            "target_weights": _thaw_json(self.target_weights),
            "theoretical_orders": _thaw_json(self.theoretical_orders),
            "theoretical_orders_hash": self.theoretical_orders_hash,
            "record_mode": self.record_mode,
            "request_hash": self.request_hash,
            "decision_hash": self.decision_hash,
        }


@dataclass(frozen=True, slots=True)
class ForwardReplay:
    campaign_id: str
    decision_hash: str
    execution_session: date
    replayed_at: datetime
    replayed_by: str
    execution_data: Mapping[str, object]
    market_calendar_hash: str
    submitted_orders_hash: str
    m2_ledger_hash: str
    orders: tuple[Mapping[str, object], ...]
    trades: tuple[Mapping[str, object], ...]
    account_state: Mapping[str, object]
    monitoring: Mapping[str, object]
    anomaly_codes: tuple[str, ...]
    unexplained_ledger_difference_codes: tuple[str, ...]
    observation_status: str
    request_hash: str
    replay_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "execution_data",
            _frozen_mapping(self.execution_data, "execution_data"),
        )
        object.__setattr__(
            self,
            "orders",
            tuple(_frozen_mapping(item, "order") for item in self.orders),
        )
        object.__setattr__(
            self,
            "trades",
            tuple(_frozen_mapping(item, "trade") for item in self.trades),
        )
        object.__setattr__(
            self,
            "account_state",
            _frozen_mapping(self.account_state, "account_state"),
        )
        object.__setattr__(
            self,
            "monitoring",
            _frozen_mapping(self.monitoring, "monitoring"),
        )

    @property
    def forward_eligible(self) -> bool:
        return self.observation_status == "FORWARD_ELIGIBLE"

    @property
    def engineering_clean(self) -> bool:
        return self.forward_eligible and not self.unexplained_ledger_difference_codes

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.forward-replay.v1",
            "campaign_id": self.campaign_id,
            "decision_hash": self.decision_hash,
            "execution_session": self.execution_session.isoformat(),
            "replayed_at": self.replayed_at.isoformat(),
            "replayed_by": self.replayed_by,
            "execution_data": _thaw_json(self.execution_data),
            "market_calendar_hash": self.market_calendar_hash,
            "submitted_orders_hash": self.submitted_orders_hash,
            "m2_ledger_hash": self.m2_ledger_hash,
            "orders": _thaw_json(self.orders),
            "trades": _thaw_json(self.trades),
            "account_state": _thaw_json(self.account_state),
            "monitoring": _thaw_json(self.monitoring),
            "anomaly_codes": list(self.anomaly_codes),
            "unexplained_ledger_difference_codes": list(self.unexplained_ledger_difference_codes),
            "observation_status": self.observation_status,
            "request_hash": self.request_hash,
            "replay_hash": self.replay_hash,
        }


@dataclass(frozen=True, slots=True)
class ForwardReview:
    campaign_id: str
    target_hash: str
    action: ForwardReviewAction
    actor: str
    reason: str
    recorded_at: datetime
    anomaly_code: str | None
    request_hash: str
    review_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.forward-review.v1",
            "campaign_id": self.campaign_id,
            "target_hash": self.target_hash,
            "action": self.action.value,
            "actor": self.actor,
            "reason": self.reason,
            "recorded_at": self.recorded_at.isoformat(),
            "anomaly_code": self.anomaly_code,
            "request_hash": self.request_hash,
            "review_hash": self.review_hash,
        }


@dataclass(frozen=True, slots=True)
class ForwardObservationReport:
    campaign_id: str
    campaign_mode: ForwardObservationMode
    decision_count: int
    replay_count: int
    pending_decision_count: int
    forward_eligible_replay_count: int
    historical_drill_replay_count: int
    time_travel_violation_count: int
    unexplained_ledger_difference_count: int
    current_consecutive_clean_sessions: int
    maximum_consecutive_clean_sessions: int
    unresolved_anomalies: tuple[tuple[str, str], ...]
    engineering_20_status: str
    behavior_60_status: str
    event_count: int
    chain_head_hash: str
    report_hash: str

    @property
    def research_ready(self) -> bool:
        return False

    @property
    def research_blockers(self) -> tuple[str, ...]:
        blockers = [
            "no_broker_execution_observed",
            "actor_identity_not_cryptographically_authenticated",
            "upstream_research_gates_not_proven_here",
        ]
        if self.engineering_20_status != "PASSED":
            blockers.append("twenty_forward_sessions_not_completed")
        if self.behavior_60_status != "OBSERVED":
            blockers.append("sixty_forward_sessions_not_completed_or_anomalies_unresolved")
        return tuple(blockers)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.forward-observation-report.v1",
            "campaign_id": self.campaign_id,
            "campaign_mode": self.campaign_mode.value,
            "decision_count": self.decision_count,
            "replay_count": self.replay_count,
            "pending_decision_count": self.pending_decision_count,
            "forward_eligible_replay_count": self.forward_eligible_replay_count,
            "historical_drill_replay_count": self.historical_drill_replay_count,
            "time_travel_violation_count": self.time_travel_violation_count,
            "unexplained_ledger_difference_count": self.unexplained_ledger_difference_count,
            "current_consecutive_clean_sessions": self.current_consecutive_clean_sessions,
            "maximum_consecutive_clean_sessions": self.maximum_consecutive_clean_sessions,
            "unresolved_anomalies": [
                {"replay_hash": replay_hash, "anomaly_code": anomaly_code}
                for replay_hash, anomaly_code in self.unresolved_anomalies
            ],
            "engineering_20_status": self.engineering_20_status,
            "behavior_60_status": self.behavior_60_status,
            "event_count": self.event_count,
            "chain_head_hash": self.chain_head_hash,
            "research_ready": self.research_ready,
            "research_blockers": list(self.research_blockers),
            "report_hash": self.report_hash,
        }


@dataclass(frozen=True, slots=True)
class _LedgerEvent:
    sequence: int
    event_id: str
    created_at: datetime
    event_type: str
    campaign_id: str
    object_key: str
    object_body: Mapping[str, object]
    request_hash: str
    object_hash: str
    previous_hash: str
    event_hash: str


class ForwardObservationLedger:
    """Persistent append-only decisions, M2 replays, and human reviews."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self._prepare_path()
        with self._transaction() as connection:
            self._create_schema(connection)
            self._verify_connection(connection)
        os.chmod(self.path, 0o600)

    def register_campaign(
        self,
        *,
        actor: str,
        label: str,
        candidate_hash: str,
        strategy_artifact_hash: str,
        execution_contract_hash: str,
        simulator_hash: str,
        cost_config_hash: str,
        universe_contract_hash: str,
        benchmark_contract_hash: str | None,
        protocol_hash: str,
        mode: ForwardObservationMode | str,
    ) -> ForwardCampaign:
        normalized_mode = _enum(ForwardObservationMode, mode, "mode")
        definition = {
            "label": _text(label, "label"),
            "candidate_hash": _sha(candidate_hash, "candidate_hash"),
            "strategy_artifact_hash": _sha(
                strategy_artifact_hash,
                "strategy_artifact_hash",
            ),
            "execution_contract_hash": _sha(
                execution_contract_hash,
                "execution_contract_hash",
            ),
            "simulator_hash": _sha(simulator_hash, "simulator_hash"),
            "cost_config_hash": _sha(cost_config_hash, "cost_config_hash"),
            "universe_contract_hash": _sha(
                universe_contract_hash,
                "universe_contract_hash",
            ),
            "benchmark_contract_hash": (
                _sha(benchmark_contract_hash, "benchmark_contract_hash")
                if benchmark_contract_hash is not None
                else None
            ),
            "protocol_hash": _sha(protocol_hash, "protocol_hash"),
            "mode": normalized_mode.value,
            "broker_connection": "NONE",
            "order_submission": "FORBIDDEN",
        }
        campaign_id = _hash(
            {
                "schema_version": "quantfactory.forward-campaign-definition.v1",
                "definition": definition,
            }
        )
        request_hash = _hash(definition)
        with self._transaction() as connection:
            self._verify_connection(connection)
            existing = self._event_by_key(
                connection,
                campaign_id=campaign_id,
                event_type="campaign",
                object_key=campaign_id,
            )
            if existing is not None:
                if existing.request_hash != request_hash:
                    raise ForwardObservationError("campaign_id 对应了不同定义")
                return _campaign_from_event(existing)
            now = _utc_now()
            body = {
                "schema_version": "quantfactory.forward-campaign.v1",
                "campaign_id": campaign_id,
                "definition": definition,
                "registered_at": now.isoformat(),
                "registered_by": _text(actor, "actor"),
            }
            event = self._append_event(
                connection,
                event_type="campaign",
                campaign_id=campaign_id,
                object_key=campaign_id,
                body=body,
                request_hash=request_hash,
            )
            return _campaign_from_event(event)

    def record_decision(
        self,
        *,
        campaign_id: str,
        actor: str,
        data_session: DevDataSession,
        signal_session: date | str,
        execution_session: date | str,
        strategy_artifact_hash: str,
        signals: Mapping[str, object],
        target_weights: Mapping[str, object],
        theoretical_orders: Sequence[Mapping[str, object]],
    ) -> ForwardDecision:
        normalized_campaign_id = _sha(campaign_id, "campaign_id")
        signal_day = parse_date(signal_session, "signal_session")
        execution_day = parse_date(execution_session, "execution_session")
        if execution_day <= signal_day:
            raise ForwardObservationError("execution_session 必须晚于 signal_session")
        now = _utc_now()
        input_data = _sealed_input_identity(data_session, expected_end=signal_day)
        normalized_signals = _mapping(signals, "signals")
        weights = _target_weights(target_weights)
        orders = _theoretical_orders(
            theoretical_orders,
            signal_session=signal_day,
            execution_session=execution_day,
        )
        orders_hash = _hash(orders)
        strategy_hash = _sha(strategy_artifact_hash, "strategy_artifact_hash")
        actor_text = _text(actor, "actor")
        with self._transaction() as connection:
            self._verify_connection(connection)
            campaign = self._campaign(connection, normalized_campaign_id)
            if campaign.definition["strategy_artifact_hash"] != strategy_hash:
                raise ForwardObservationError("decision strategy_artifact_hash 与 campaign 不一致")
            mode = campaign.mode
            record_mode = (
                "LIVE_FORWARD_FROZEN_BEFORE_EXECUTION_DATA"
                if mode is ForwardObservationMode.LIVE_FORWARD
                else "HISTORICAL_DRILL"
            )
            request = {
                "campaign_id": normalized_campaign_id,
                "recorded_by": actor_text,
                "signal_session": signal_day.isoformat(),
                "execution_session": execution_day.isoformat(),
                "strategy_artifact_hash": strategy_hash,
                "input_data": input_data,
                "signals": normalized_signals,
                "target_weights": weights,
                "theoretical_orders": orders,
                "theoretical_orders_hash": orders_hash,
                "record_mode": record_mode,
            }
            request_hash = _hash(request)
            object_key = signal_day.isoformat()
            existing = self._event_by_key(
                connection,
                campaign_id=normalized_campaign_id,
                event_type="decision",
                object_key=object_key,
            )
            if existing is not None:
                if existing.request_hash != request_hash:
                    raise ForwardObservationError(
                        "同一 campaign/signal_session 的决策已冻结且内容不同"
                    )
                return _decision_from_event(existing)
            if mode is ForwardObservationMode.LIVE_FORWARD:
                if market_date(now, "recorded_at") != signal_day:
                    raise ForwardObservationError(
                        "LIVE_FORWARD 决策只能在 signal_session 当日首次固化"
                    )
                latest_available = _timestamp(
                    input_data["latest_available_at"],
                    "input latest_available_at",
                )
                if latest_available > now:
                    raise ForwardObservationError("决策输入数据在 recorded_at 之后才可用")
                if (
                    parse_date(input_data["max_information_date"], "max_information_date")
                    > signal_day
                ):
                    raise ForwardObservationError("决策输入包含 signal_session 之后的信息")
            if normalized_signals.get("representation") == "RUNNER_CLOSE_DECISION_V1":
                _assert_runner_close_decision(
                    signals=normalized_signals,
                    target_weights=weights,
                    theoretical_orders=orders,
                    strategy_artifact_hash=strategy_hash,
                    signal_session=signal_day,
                    execution_session=execution_day,
                    input_data=input_data,
                )
            elif mode is ForwardObservationMode.LIVE_FORWARD:
                raise ForwardObservationError("LIVE_FORWARD 决策必须由 Runner 收盘冻结模式生成")
            body = {
                "schema_version": "quantfactory.forward-decision.v1",
                **request,
                "recorded_at": now.isoformat(),
            }
            event = self._append_event(
                connection,
                event_type="decision",
                campaign_id=normalized_campaign_id,
                object_key=object_key,
                body=body,
                request_hash=request_hash,
            )
            return _decision_from_event(event)

    def record_replay(
        self,
        *,
        campaign_id: str,
        decision_hash: str,
        actor: str,
        data_session: DevDataSession,
        m2_ledger_payload: Mapping[str, object],
        monitoring: Mapping[str, object],
        anomaly_codes: Sequence[str] = (),
        unexplained_ledger_difference_codes: Sequence[str] = (),
    ) -> ForwardReplay:
        normalized_campaign_id = _sha(campaign_id, "campaign_id")
        normalized_decision_hash = _sha(decision_hash, "decision_hash")
        now = _utc_now()
        normalized_monitoring = _monitoring(monitoring)
        normalized_anomalies = _codes(anomaly_codes, "anomaly_codes")
        supplied_unexplained = _codes(
            unexplained_ledger_difference_codes,
            "unexplained_ledger_difference_codes",
        )
        actor_text = _text(actor, "actor")
        with self._transaction() as connection:
            self._verify_connection(connection)
            campaign = self._campaign(connection, normalized_campaign_id)
            decision_event = self._event_by_hash(connection, normalized_decision_hash)
            if (
                decision_event is None
                or decision_event.event_type != "decision"
                or decision_event.campaign_id != normalized_campaign_id
            ):
                raise ForwardObservationError("decision_hash 不属于该 forward campaign")
            decision = _decision_from_event(decision_event)
            execution_data = _sealed_input_identity(
                data_session,
                expected_end=decision.execution_session,
            )
            execution_daily_available = _timestamp(
                execution_data["daily_session_earliest_available_at"],
                "execution daily_session_earliest_available_at",
            )
            if execution_daily_available > now:
                raise ForwardObservationError("execution 数据尚未到达 replayed_at")
            try:
                calendar = load_sealed_market_calendar(
                    data_session,
                    start=decision.signal_session,
                    end=decision.execution_session,
                )
            except (DataAccessDenied, TypeError, ValueError) as exc:
                raise ForwardObservationError(f"无法验证相邻 SSE session: {exc}") from exc
            if tuple(calendar.sessions) != (
                decision.signal_session,
                decision.execution_session,
            ):
                raise ForwardObservationError(
                    "signal_session 与 execution_session 必须是相邻 SSE 开市日"
                )
            (
                ledger_hash,
                normalized_orders,
                normalized_trades,
                normalized_account,
                derived_unexplained,
            ) = _validated_m2_replay(
                decision,
                m2_ledger_payload,
                market_sessions=tuple(calendar.sessions),
                execution_data=execution_data,
                require_runner_envelope=(campaign.mode is ForwardObservationMode.LIVE_FORWARD),
            )
            unexplained = tuple(sorted(set(supplied_unexplained) | set(derived_unexplained)))

            if campaign.mode is ForwardObservationMode.HISTORICAL_DRILL:
                observation_status = "HISTORICAL_DRILL"
            elif (
                decision.record_mode != "LIVE_FORWARD_FROZEN_BEFORE_EXECUTION_DATA"
                or execution_daily_available <= decision.recorded_at
                or market_date(
                    execution_daily_available,
                    "execution daily_session_earliest_available_at",
                )
                < decision.execution_session
            ):
                observation_status = "TIME_TRAVEL_VIOLATION"
            else:
                observation_status = "FORWARD_ELIGIBLE"

            request = {
                "campaign_id": normalized_campaign_id,
                "decision_hash": normalized_decision_hash,
                "execution_session": decision.execution_session.isoformat(),
                "replayed_by": actor_text,
                "execution_data": execution_data,
                "market_calendar_hash": _sha(calendar.calendar_hash, "market_calendar_hash"),
                "submitted_orders_hash": decision.theoretical_orders_hash,
                "m2_ledger_hash": ledger_hash,
                "orders": normalized_orders,
                "trades": normalized_trades,
                "account_state": normalized_account,
                "monitoring": normalized_monitoring,
                "anomaly_codes": list(normalized_anomalies),
                "unexplained_ledger_difference_codes": list(unexplained),
                "observation_status": observation_status,
            }
            request_hash = _hash(request)
            existing = self._event_by_key(
                connection,
                campaign_id=normalized_campaign_id,
                event_type="replay",
                object_key=normalized_decision_hash,
            )
            if existing is not None:
                if existing.request_hash != request_hash:
                    raise ForwardObservationError("同一 decision 的 replay 已冻结且内容不同")
                return _replay_from_event(existing)
            body = {
                "schema_version": "quantfactory.forward-replay.v1",
                **request,
                "replayed_at": now.isoformat(),
            }
            event = self._append_event(
                connection,
                event_type="replay",
                campaign_id=normalized_campaign_id,
                object_key=normalized_decision_hash,
                body=body,
                request_hash=request_hash,
            )
            return _replay_from_event(event)

    def record_review(
        self,
        *,
        campaign_id: str,
        target_hash: str,
        action: ForwardReviewAction | str,
        actor: str,
        reason: str,
        anomaly_code: str | None = None,
    ) -> ForwardReview:
        normalized_campaign_id = _sha(campaign_id, "campaign_id")
        normalized_target = _sha(target_hash, "target_hash")
        normalized_action = _enum(ForwardReviewAction, action, "action")
        actor_text = _text(actor, "actor")
        reason_text = _text(reason, "reason")
        normalized_anomaly = None
        if normalized_action is ForwardReviewAction.EXPLAIN:
            normalized_anomaly = _text(anomaly_code, "anomaly_code")
        elif anomaly_code is not None:
            raise ForwardObservationError("只有 EXPLAIN review 可携带 anomaly_code")
        with self._transaction() as connection:
            self._verify_connection(connection)
            self._campaign(connection, normalized_campaign_id)
            target = self._event_by_hash(connection, normalized_target)
            if target is None or target.campaign_id != normalized_campaign_id:
                raise ForwardObservationError("review target_hash 不属于该 campaign")
            if normalized_action is ForwardReviewAction.EXPLAIN:
                if target.event_type != "replay":
                    raise ForwardObservationError("EXPLAIN 只能指向 replay")
                replay = _replay_from_event(target)
                if normalized_anomaly not in {
                    *replay.anomaly_codes,
                    *replay.unexplained_ledger_difference_codes,
                }:
                    raise ForwardObservationError("EXPLAIN anomaly_code 不在目标 replay 中")
            request = {
                "campaign_id": normalized_campaign_id,
                "target_hash": normalized_target,
                "action": normalized_action.value,
                "actor": actor_text,
                "reason": reason_text,
                "anomaly_code": normalized_anomaly,
            }
            request_hash = _hash(request)
            existing = self._event_by_key(
                connection,
                campaign_id=normalized_campaign_id,
                event_type="review",
                object_key=request_hash,
            )
            if existing is not None:
                return _review_from_event(existing)
            now = _utc_now()
            body = {
                "schema_version": "quantfactory.forward-review.v1",
                **request,
                "recorded_at": now.isoformat(),
            }
            event = self._append_event(
                connection,
                event_type="review",
                campaign_id=normalized_campaign_id,
                object_key=request_hash,
                body=body,
                request_hash=request_hash,
            )
            return _review_from_event(event)

    def report(self, campaign_id: str) -> ForwardObservationReport:
        normalized_campaign_id = _sha(campaign_id, "campaign_id")
        with self._transaction() as connection:
            self._verify_connection(connection)
            campaign = self._campaign(connection, normalized_campaign_id)
            rows = connection.execute(
                "SELECT * FROM forward_events WHERE campaign_id = ? ORDER BY sequence",
                (normalized_campaign_id,),
            ).fetchall()
            events = tuple(_event_from_row(row) for row in rows)
            decisions = tuple(
                _decision_from_event(event) for event in events if event.event_type == "decision"
            )
            replays = tuple(
                _replay_from_event(event) for event in events if event.event_type == "replay"
            )
            reviews = tuple(
                _review_from_event(event) for event in events if event.event_type == "review"
            )
            state = connection.execute(
                "SELECT event_count, head_hash FROM forward_state WHERE singleton = 1"
            ).fetchone()
            if state is None:
                raise ForwardObservationError("forward state 缺失")
            event_count = int(state["event_count"])
            head_hash = str(state["head_hash"])

        replay_by_decision = {item.decision_hash: item for item in replays}
        pending = tuple(item for item in decisions if item.decision_hash not in replay_by_decision)
        eligible = tuple(item for item in replays if item.forward_eligible)
        historical = tuple(
            item for item in replays if item.observation_status == "HISTORICAL_DRILL"
        )
        violations = tuple(
            item for item in replays if item.observation_status == "TIME_TRAVEL_VIOLATION"
        )
        explained = {
            (item.target_hash, item.anomaly_code)
            for item in reviews
            if item.action is ForwardReviewAction.EXPLAIN and item.anomaly_code is not None
        }
        unresolved = tuple(
            sorted(
                (replay.replay_hash, code)
                for replay in replays
                for code in {
                    *replay.anomaly_codes,
                    *replay.unexplained_ledger_difference_codes,
                }
                if (replay.replay_hash, code) not in explained
            )
        )
        current, maximum = _consecutive_clean_sessions(
            decisions,
            replay_by_decision,
            explained=explained,
        )
        unresolved_ledger_difference_count = sum(
            1
            for replay in replays
            for code in replay.unexplained_ledger_difference_codes
            if (replay.replay_hash, code) not in explained
        )
        engineering_status = "PASSED" if current >= 20 else "OBSERVING"
        if current < 60:
            behavior_status = "OBSERVING"
        elif unresolved:
            behavior_status = "BLOCKED_UNEXPLAINED_ANOMALIES"
        else:
            behavior_status = "OBSERVED"
        body = {
            "schema_version": "quantfactory.forward-observation-report.v1",
            "campaign_id": normalized_campaign_id,
            "campaign_mode": campaign.mode.value,
            "decision_count": len(decisions),
            "replay_count": len(replays),
            "pending_decision_count": len(pending),
            "forward_eligible_replay_count": len(eligible),
            "historical_drill_replay_count": len(historical),
            "time_travel_violation_count": len(violations),
            "unexplained_ledger_difference_count": unresolved_ledger_difference_count,
            "current_consecutive_clean_sessions": current,
            "maximum_consecutive_clean_sessions": maximum,
            "unresolved_anomalies": [list(item) for item in unresolved],
            "engineering_20_status": engineering_status,
            "behavior_60_status": behavior_status,
            "event_count": event_count,
            "chain_head_hash": head_hash,
        }
        return ForwardObservationReport(
            campaign_id=normalized_campaign_id,
            campaign_mode=campaign.mode,
            decision_count=len(decisions),
            replay_count=len(replays),
            pending_decision_count=len(pending),
            forward_eligible_replay_count=len(eligible),
            historical_drill_replay_count=len(historical),
            time_travel_violation_count=len(violations),
            unexplained_ledger_difference_count=unresolved_ledger_difference_count,
            current_consecutive_clean_sessions=current,
            maximum_consecutive_clean_sessions=maximum,
            unresolved_anomalies=unresolved,
            engineering_20_status=engineering_status,
            behavior_60_status=behavior_status,
            event_count=event_count,
            chain_head_hash=head_hash,
            report_hash=_hash(body),
        )

    def verify(self) -> int:
        with self._transaction() as connection:
            return self._verify_connection(connection)

    def campaigns(self) -> tuple[ForwardCampaign, ...]:
        with self._transaction() as connection:
            self._verify_connection(connection)
            rows = connection.execute(
                "SELECT * FROM forward_events WHERE event_type = 'campaign' ORDER BY sequence"
            ).fetchall()
            return tuple(_campaign_from_event(_event_from_row(row)) for row in rows)

    def decision(self, campaign_id: str, decision_hash: str) -> ForwardDecision:
        """Return one verified immutable decision owned by ``campaign_id``."""
        normalized_campaign_id = _sha(campaign_id, "campaign_id")
        normalized_decision_hash = _sha(decision_hash, "decision_hash")
        with self._transaction() as connection:
            self._verify_connection(connection)
            self._campaign(connection, normalized_campaign_id)
            event = self._event_by_hash(connection, normalized_decision_hash)
            if (
                event is None
                or event.event_type != "decision"
                or event.campaign_id != normalized_campaign_id
            ):
                raise ForwardObservationError("decision_hash 不属于该 forward campaign")
            return _decision_from_event(event)

    def events(self, campaign_id: str) -> tuple[dict[str, object], ...]:
        """Return the verified campaign timeline as detached JSON objects."""
        normalized_campaign_id = _sha(campaign_id, "campaign_id")
        with self._transaction() as connection:
            self._verify_connection(connection)
            self._campaign(connection, normalized_campaign_id)
            rows = connection.execute(
                "SELECT * FROM forward_events WHERE campaign_id = ? ORDER BY sequence",
                (normalized_campaign_id,),
            ).fetchall()
            events = tuple(_event_from_row(row) for row in rows)
        return tuple(
            {
                "sequence": event.sequence,
                "event_id": event.event_id,
                "created_at": event.created_at.isoformat(),
                "event_type": event.event_type,
                "campaign_id": event.campaign_id,
                "object_key": event.object_key,
                "object": _thaw_json(event.object_body),
                "request_hash": event.request_hash,
                "object_hash": event.object_hash,
                "previous_hash": event.previous_hash,
                "event_hash": event.event_hash,
            }
            for event in events
        )

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self._verify_database_path(allow_missing=False)
        connection = sqlite3.connect(self.path, isolation_level=None, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.execute("PRAGMA synchronous = FULL")
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()
        self._verify_database_path(allow_missing=False)

    def _campaign(self, connection: sqlite3.Connection, campaign_id: str) -> ForwardCampaign:
        event = self._event_by_key(
            connection,
            campaign_id=campaign_id,
            event_type="campaign",
            object_key=campaign_id,
        )
        if event is None:
            raise ForwardObservationError("forward campaign 不存在")
        return _campaign_from_event(event)

    @staticmethod
    def _event_by_key(
        connection: sqlite3.Connection,
        *,
        campaign_id: str,
        event_type: str,
        object_key: str,
    ) -> _LedgerEvent | None:
        row = connection.execute(
            """
            SELECT * FROM forward_events
            WHERE campaign_id = ? AND event_type = ? AND object_key = ?
            """,
            (campaign_id, event_type, object_key),
        ).fetchone()
        return _event_from_row(row) if row is not None else None

    @staticmethod
    def _event_by_hash(
        connection: sqlite3.Connection,
        object_hash: str,
    ) -> _LedgerEvent | None:
        row = connection.execute(
            "SELECT * FROM forward_events WHERE object_hash = ?",
            (object_hash,),
        ).fetchone()
        return _event_from_row(row) if row is not None else None

    def _append_event(
        self,
        connection: sqlite3.Connection,
        *,
        event_type: str,
        campaign_id: str,
        object_key: str,
        body: Mapping[str, object],
        request_hash: str,
    ) -> _LedgerEvent:
        if event_type not in _EVENT_TYPES:
            raise ForwardObservationError("未知 forward event_type")
        normalized_body = _mapping(body, "event body")
        object_hash = _hash(normalized_body)
        state = connection.execute(
            "SELECT event_count, head_hash FROM forward_state WHERE singleton = 1"
        ).fetchone()
        if state is None:
            raise ForwardObservationError("forward state 缺失")
        sequence = int(state["event_count"]) + 1
        previous_hash = str(state["head_hash"])
        event_id = uuid4().hex
        created_at = _utc_now()
        event_payload = {
            "sequence": sequence,
            "event_id": event_id,
            "created_at": created_at.isoformat(),
            "event_type": event_type,
            "campaign_id": campaign_id,
            "object_key": object_key,
            "object_body": normalized_body,
            "request_hash": request_hash,
            "object_hash": object_hash,
            "previous_hash": previous_hash,
        }
        event_hash = _hash(event_payload)
        try:
            connection.execute(
                """
                INSERT INTO forward_events (
                    sequence, event_id, created_at, event_type, campaign_id,
                    object_key, object_json, request_hash, object_hash,
                    previous_hash, event_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sequence,
                    event_id,
                    created_at.isoformat(),
                    event_type,
                    campaign_id,
                    object_key,
                    _canonical_json(normalized_body),
                    request_hash,
                    object_hash,
                    previous_hash,
                    event_hash,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ForwardObservationError("forward event 与已冻结对象冲突") from exc
        connection.execute(
            "UPDATE forward_state SET event_count = ?, head_hash = ? WHERE singleton = 1",
            (sequence, event_hash),
        )
        return _LedgerEvent(
            sequence=sequence,
            event_id=event_id,
            created_at=created_at,
            event_type=event_type,
            campaign_id=campaign_id,
            object_key=object_key,
            object_body=normalized_body,
            request_hash=request_hash,
            object_hash=object_hash,
            previous_hash=previous_hash,
            event_hash=event_hash,
        )

    def _verify_connection(self, connection: sqlite3.Connection) -> int:
        rows = connection.execute("SELECT * FROM forward_events ORDER BY sequence").fetchall()
        previous_hash = _GENESIS_HASH
        campaigns: dict[str, ForwardCampaign] = {}
        decisions: dict[str, ForwardDecision] = {}
        known_hashes: dict[str, _LedgerEvent] = {}
        for expected_sequence, row in enumerate(rows, start=1):
            event = _event_from_row(row)
            if event.sequence != expected_sequence or event.previous_hash != previous_hash:
                raise ForwardObservationError("forward event sequence/hash chain 断裂")
            if _hash(event.object_body) != event.object_hash:
                raise ForwardObservationError("forward object_hash 校验失败")
            expected_event_hash = _hash(
                {
                    "sequence": event.sequence,
                    "event_id": event.event_id,
                    "created_at": event.created_at.isoformat(),
                    "event_type": event.event_type,
                    "campaign_id": event.campaign_id,
                    "object_key": event.object_key,
                    "object_body": dict(event.object_body),
                    "request_hash": event.request_hash,
                    "object_hash": event.object_hash,
                    "previous_hash": event.previous_hash,
                }
            )
            if expected_event_hash != event.event_hash:
                raise ForwardObservationError("forward event_hash 校验失败")
            if event.event_type == "campaign":
                campaign = _campaign_from_event(event)
                if campaign.campaign_id in campaigns:
                    raise ForwardObservationError("forward campaign 重复")
                campaigns[campaign.campaign_id] = campaign
            elif event.campaign_id not in campaigns:
                raise ForwardObservationError("forward event 引用了未注册 campaign")
            elif event.event_type == "decision":
                decision = _decision_from_event(event)
                campaign = campaigns[event.campaign_id]
                if decision.campaign_id != campaign.campaign_id or campaign.definition[
                    "strategy_artifact_hash"
                ] != event.object_body.get("strategy_artifact_hash"):
                    raise ForwardObservationError("forward decision/campaign 身份不一致")
                decisions[decision.decision_hash] = decision
            elif event.event_type == "replay":
                replay = _replay_from_event(event)
                decision = decisions.get(replay.decision_hash)
                if decision is None or replay.execution_session != decision.execution_session:
                    raise ForwardObservationError("forward replay/decision 身份不一致")
                if replay.submitted_orders_hash != decision.theoretical_orders_hash:
                    raise ForwardObservationError("forward replay 偷换了已冻结理论订单")
            elif event.event_type == "review":
                review = _review_from_event(event)
                if review.target_hash not in known_hashes:
                    raise ForwardObservationError("forward review target 不存在或发生在未来")
            known_hashes[event.object_hash] = event
            previous_hash = event.event_hash
        state = connection.execute(
            "SELECT event_count, head_hash FROM forward_state WHERE singleton = 1"
        ).fetchone()
        if (
            state is None
            or int(state["event_count"]) != len(rows)
            or str(state["head_hash"]) != previous_hash
        ):
            raise ForwardObservationError("forward state 与 hash chain 不一致")
        return len(rows)

    @staticmethod
    def _create_schema(connection: sqlite3.Connection) -> None:
        statements = (
            """
            CREATE TABLE IF NOT EXISTS forward_state (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                event_count INTEGER NOT NULL CHECK (event_count >= 0),
                head_hash TEXT NOT NULL
            )
            """,
            f"""
            INSERT OR IGNORE INTO forward_state (singleton, event_count, head_hash)
            VALUES (1, 0, '{_GENESIS_HASH}')
            """,
            """
            CREATE TABLE IF NOT EXISTS forward_events (
                sequence INTEGER PRIMARY KEY,
                event_id TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                event_type TEXT NOT NULL CHECK (
                    event_type IN ('campaign', 'decision', 'replay', 'review')
                ),
                campaign_id TEXT NOT NULL,
                object_key TEXT NOT NULL,
                object_json TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                object_hash TEXT NOT NULL UNIQUE,
                previous_hash TEXT NOT NULL,
                event_hash TEXT NOT NULL UNIQUE,
                UNIQUE (campaign_id, event_type, object_key)
            )
            """,
            """
            CREATE TRIGGER IF NOT EXISTS forward_events_no_update
            BEFORE UPDATE ON forward_events
            BEGIN SELECT RAISE(ABORT, 'forward events are append-only'); END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS forward_events_no_delete
            BEFORE DELETE ON forward_events
            BEGIN SELECT RAISE(ABORT, 'forward events are append-only'); END
            """,
        )
        for statement in statements:
            connection.execute(statement)

    def _prepare_path(self) -> None:
        requested = self.path.expanduser().absolute()
        try:
            assert_trusted_creation_boundary(
                requested.parent,
                label="forward ledger creation boundary",
            )
        except UnsafeFilesystemBoundary as exc:
            raise ValueError(str(exc)) from exc
        if requested.is_symlink():
            raise ValueError("forward ledger 不得是 symlink")
        requested.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = requested.parent.resolve(strict=True) / requested.name
        try:
            assert_trusted_directory_ancestors(self.path.parent, label="forward ledger")
        except UnsafeFilesystemBoundary as exc:
            raise ValueError(str(exc)) from exc
        self._create_private_database_file()
        self._verify_database_path(allow_missing=False)

    def _create_private_database_file(self) -> None:
        if os.path.lexists(self.path):
            return
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            descriptor = os.open(self.path, flags, 0o600)
        except FileExistsError:
            return
        except OSError as exc:
            raise ValueError("forward ledger 私有数据库创建失败") from exc
        else:
            os.close(descriptor)

    def _verify_database_path(self, *, allow_missing: bool) -> None:
        if not os.path.lexists(self.path):
            if allow_missing:
                return
            raise ForwardObservationError("forward ledger 数据库缺失")
        item_stat = self.path.lstat()
        if (
            not stat.S_ISREG(item_stat.st_mode)
            or item_stat.st_uid != os.geteuid()
            or item_stat.st_nlink != 1
            or item_stat.st_mode & 0o077
        ):
            raise ForwardObservationError("forward ledger 必须是当前用户的唯一私有文件")


def _sealed_input_identity(
    data_session: DevDataSession, *, expected_end: date
) -> dict[str, object]:
    if not isinstance(data_session, DevDataSession):
        raise ForwardObservationError("forward 记录需要 sealed DevDataSession")
    manifest_hash = data_session.raw_permit.snapshot_manifest_hash
    if manifest_hash is None or data_session.qlib_permit.snapshot_manifest_hash != manifest_hash:
        raise ForwardObservationError("forward 记录禁止 legacy/unsealed 数据")
    entries = data_session._sealed_raw_entries
    if not entries:
        raise ForwardObservationError("sealed data session 缺少 manifest RAW entries")
    if data_session.window.end != expected_end:
        raise ForwardObservationError("forward data session 必须精确结束于当前观察 session")
    raw_entries = tuple(entries.values())
    latest_available = max(item.available_at for item in raw_entries)
    latest_fetched = max(item.fetched_at for item in raw_entries)
    max_information = max(item.information_date for item in raw_entries)
    market_sources: dict[str, dict[str, str]] = {}
    for source in ("tushare.daily", "tushare.trade_cal"):
        selected = tuple(item for item in raw_entries if item.source == source)
        if not selected:
            raise ForwardObservationError(f"forward snapshot 缺少 {source}")
        coverage_start = min(item.event_time.start for item in selected)
        coverage_end = max(item.event_time.end for item in selected)
        if not coverage_start <= expected_end <= coverage_end:
            raise ForwardObservationError(f"{source} 未请求覆盖当前观察 session")
        session_entries = tuple(
            item
            for item in selected
            if item.event_time.start <= expected_end <= item.event_time.end
        )
        if not session_entries:
            raise ForwardObservationError(f"{source} 没有覆盖当前 session 的 manifest shard")
        market_sources[source] = {
            "start": coverage_start.isoformat(),
            "end": coverage_end.isoformat(),
            "session_earliest_available_at": min(item.available_at for item in session_entries)
            .astimezone(UTC)
            .isoformat(),
            "session_latest_available_at": max(item.available_at for item in session_entries)
            .astimezone(UTC)
            .isoformat(),
        }
    snapshot_id = data_session.context.snapshot_id
    if _SNAPSHOT_ID_RE.fullmatch(snapshot_id) is None:
        raise ForwardObservationError("snapshot_id 非规范")
    return {
        "snapshot_id": snapshot_id,
        "manifest_hash": _sha(manifest_hash, "manifest_hash"),
        "authorized_window": data_session.window.to_dict(),
        "max_information_date": max_information.isoformat(),
        "latest_available_at": latest_available.astimezone(UTC).isoformat(),
        "latest_fetched_at": latest_fetched.astimezone(UTC).isoformat(),
        "daily_session_earliest_available_at": market_sources["tushare.daily"][
            "session_earliest_available_at"
        ],
        "daily_session_latest_available_at": market_sources["tushare.daily"][
            "session_latest_available_at"
        ],
        "market_request_coverage": market_sources,
    }


def _assert_runner_close_decision(
    *,
    signals: Mapping[str, object],
    target_weights: Mapping[str, float],
    theoretical_orders: Sequence[Mapping[str, object]],
    strategy_artifact_hash: str,
    signal_session: date,
    execution_session: date,
    input_data: Mapping[str, object],
) -> None:
    if set(signals) != {"representation", "runner_close_decision"}:
        raise ForwardObservationError("Runner close decision signals schema 无效")
    proof = _mapping(signals.get("runner_close_decision"), "runner_close_decision")
    expected = {
        "schema_version",
        "signal_session",
        "execution_session",
        "strategy_artifact_hash",
        "strategy_action",
        "target_weights",
        "theoretical_orders",
        "predecision_ledger_hash",
        "data_snapshot",
        "decision_hash",
    }
    if set(proof) != expected or proof.get("schema_version") != (
        "quantfactory.runner-close-decision.v1"
    ):
        raise ForwardObservationError("Runner close decision proof schema 无效")
    if (
        parse_date(proof.get("signal_session"), "runner signal_session") != signal_session
        or parse_date(proof.get("execution_session"), "runner execution_session")
        != execution_session
    ):
        raise ForwardObservationError("Runner close decision 日期与 forward 决策不一致")
    if _sha(proof.get("strategy_artifact_hash"), "runner strategy_artifact_hash") != (
        strategy_artifact_hash
    ):
        raise ForwardObservationError("Runner close decision 偷换 strategy artifact")
    action = _text(proof.get("strategy_action"), "runner strategy_action")
    if action not in {"REBALANCE", "NO_REBALANCE"}:
        raise ForwardObservationError("Runner close decision strategy_action 无效")
    proof_weights = _target_weights(proof.get("target_weights"))
    proof_orders = _theoretical_orders(
        proof.get("theoretical_orders"),
        signal_session=signal_session,
        execution_session=execution_session,
    )
    if proof_weights != dict(target_weights) or proof_orders != list(theoretical_orders):
        raise ForwardObservationError("Runner close decision 权重/订单与 forward payload 不一致")
    if action == "NO_REBALANCE" and (proof_weights or proof_orders):
        raise ForwardObservationError("NO_REBALANCE 不得携带权重或订单")
    _sha(proof.get("predecision_ledger_hash"), "predecision_ledger_hash")

    data_snapshot = _mapping(proof.get("data_snapshot"), "runner data_snapshot")
    if set(data_snapshot) != {
        "snapshot_id",
        "manifest_hash",
        "authorized_window",
        "sealed_data_bound",
    }:
        raise ForwardObservationError("Runner close decision data_snapshot schema 无效")
    window = _mapping(data_snapshot.get("authorized_window"), "runner authorized_window")
    input_window = _mapping(input_data.get("authorized_window"), "forward authorized_window")
    if set(window) != {"start", "end"} or window != input_window:
        raise ForwardObservationError("Runner close decision 数据窗口与 forward session 不一致")
    if (
        data_snapshot.get("sealed_data_bound") is not True
        or data_snapshot.get("snapshot_id") != input_data.get("snapshot_id")
        or _sha(data_snapshot.get("manifest_hash"), "runner manifest_hash")
        != input_data.get("manifest_hash")
        or parse_date(window.get("end"), "runner authorized end") != signal_session
    ):
        raise ForwardObservationError("Runner close decision 未绑定当前 sealed 信号日数据")

    decision_hash = _sha(proof.get("decision_hash"), "runner decision_hash")
    proof_body = {key: value for key, value in proof.items() if key != "decision_hash"}
    if _hash(proof_body) != decision_hash:
        raise ForwardObservationError("Runner close decision hash 校验失败")


def _consecutive_clean_sessions(
    decisions: tuple[ForwardDecision, ...],
    replay_by_decision: Mapping[str, ForwardReplay],
    *,
    explained: set[tuple[str, str]],
) -> tuple[int, int]:
    if not replay_by_decision:
        return 0, 0
    latest_execution = max(item.execution_session for item in replay_by_decision.values())
    relevant = sorted(
        (item for item in decisions if item.signal_session < latest_execution),
        key=lambda item: item.signal_session,
    )
    current = 0
    maximum = 0
    previous_execution: date | None = None
    for decision in relevant:
        replay = replay_by_decision.get(decision.decision_hash)
        if (
            replay is None
            or not replay.forward_eligible
            or any(
                (replay.replay_hash, code) not in explained
                for code in replay.unexplained_ledger_difference_codes
            )
        ):
            current = 0
            previous_execution = None
            continue
        if previous_execution is not None and decision.signal_session == previous_execution:
            current += 1
        else:
            current = 1
        previous_execution = decision.execution_session
        maximum = max(maximum, current)
    return current, maximum


def _campaign_from_event(event: _LedgerEvent) -> ForwardCampaign:
    body = event.object_body
    if body.get("schema_version") != "quantfactory.forward-campaign.v1":
        raise ForwardObservationError("forward campaign schema 无效")
    definition = _mapping(body.get("definition"), "campaign definition")
    expected_id = _hash(
        {
            "schema_version": "quantfactory.forward-campaign-definition.v1",
            "definition": definition,
        }
    )
    if body.get("campaign_id") != expected_id or event.campaign_id != expected_id:
        raise ForwardObservationError("forward campaign_id 校验失败")
    _enum(ForwardObservationMode, definition.get("mode"), "campaign mode")
    return ForwardCampaign(
        campaign_id=expected_id,
        definition=definition,
        registered_at=_timestamp(body.get("registered_at"), "registered_at"),
        registered_by=_text(body.get("registered_by"), "registered_by"),
        object_hash=event.object_hash,
    )


def _decision_from_event(event: _LedgerEvent) -> ForwardDecision:
    body = event.object_body
    if body.get("schema_version") != "quantfactory.forward-decision.v1":
        raise ForwardObservationError("forward decision schema 无效")
    decision_hash = event.object_hash
    return ForwardDecision(
        campaign_id=_sha(body.get("campaign_id"), "campaign_id"),
        signal_session=parse_date(body.get("signal_session"), "signal_session"),
        execution_session=parse_date(body.get("execution_session"), "execution_session"),
        recorded_at=_timestamp(body.get("recorded_at"), "recorded_at"),
        recorded_by=_text(body.get("recorded_by"), "recorded_by"),
        input_data=_mapping(body.get("input_data"), "input_data"),
        signals=_mapping(body.get("signals"), "signals"),
        target_weights=_target_weights(body.get("target_weights")),
        theoretical_orders=tuple(_records(body.get("theoretical_orders"), "theoretical_orders")),
        theoretical_orders_hash=_sha(
            body.get("theoretical_orders_hash"),
            "theoretical_orders_hash",
        ),
        record_mode=_text(body.get("record_mode"), "record_mode"),
        request_hash=event.request_hash,
        decision_hash=decision_hash,
    )


def _replay_from_event(event: _LedgerEvent) -> ForwardReplay:
    body = event.object_body
    if body.get("schema_version") != "quantfactory.forward-replay.v1":
        raise ForwardObservationError("forward replay schema 无效")
    status = _text(body.get("observation_status"), "observation_status")
    if status not in {"FORWARD_ELIGIBLE", "HISTORICAL_DRILL", "TIME_TRAVEL_VIOLATION"}:
        raise ForwardObservationError("forward replay observation_status 无效")
    return ForwardReplay(
        campaign_id=_sha(body.get("campaign_id"), "campaign_id"),
        decision_hash=_sha(body.get("decision_hash"), "decision_hash"),
        execution_session=parse_date(body.get("execution_session"), "execution_session"),
        replayed_at=_timestamp(body.get("replayed_at"), "replayed_at"),
        replayed_by=_text(body.get("replayed_by"), "replayed_by"),
        execution_data=_mapping(body.get("execution_data"), "execution_data"),
        market_calendar_hash=_sha(body.get("market_calendar_hash"), "market_calendar_hash"),
        submitted_orders_hash=_sha(
            body.get("submitted_orders_hash"),
            "submitted_orders_hash",
        ),
        m2_ledger_hash=_sha(body.get("m2_ledger_hash"), "m2_ledger_hash"),
        orders=tuple(_records(body.get("orders"), "orders")),
        trades=tuple(_records(body.get("trades"), "trades")),
        account_state=_mapping(body.get("account_state"), "account_state"),
        monitoring=_mapping(body.get("monitoring"), "monitoring"),
        anomaly_codes=_codes(body.get("anomaly_codes"), "anomaly_codes"),
        unexplained_ledger_difference_codes=_codes(
            body.get("unexplained_ledger_difference_codes"),
            "unexplained_ledger_difference_codes",
        ),
        observation_status=status,
        request_hash=event.request_hash,
        replay_hash=event.object_hash,
    )


def _review_from_event(event: _LedgerEvent) -> ForwardReview:
    body = event.object_body
    if body.get("schema_version") != "quantfactory.forward-review.v1":
        raise ForwardObservationError("forward review schema 无效")
    action = _enum(ForwardReviewAction, body.get("action"), "review action")
    anomaly_code = body.get("anomaly_code")
    if anomaly_code is not None:
        anomaly_code = _text(anomaly_code, "anomaly_code")
    return ForwardReview(
        campaign_id=_sha(body.get("campaign_id"), "campaign_id"),
        target_hash=_sha(body.get("target_hash"), "target_hash"),
        action=action,
        actor=_text(body.get("actor"), "actor"),
        reason=_text(body.get("reason"), "reason"),
        recorded_at=_timestamp(body.get("recorded_at"), "recorded_at"),
        anomaly_code=anomaly_code,
        request_hash=event.request_hash,
        review_hash=event.object_hash,
    )


def _event_from_row(row: sqlite3.Row) -> _LedgerEvent:
    try:
        body = _strict_json(str(row["object_json"]))
        if not isinstance(body, Mapping):
            raise ForwardObservationError("forward object_json 必须是 object")
        event_type = str(row["event_type"])
        if event_type not in _EVENT_TYPES:
            raise ForwardObservationError("forward event_type 无效")
        return _LedgerEvent(
            sequence=int(row["sequence"]),
            event_id=_text(row["event_id"], "event_id"),
            created_at=_timestamp(row["created_at"], "created_at"),
            event_type=event_type,
            campaign_id=_sha(row["campaign_id"], "campaign_id"),
            object_key=_text(row["object_key"], "object_key"),
            object_body=_mapping(body, "object_body"),
            request_hash=_sha(row["request_hash"], "request_hash"),
            object_hash=_sha(row["object_hash"], "object_hash"),
            previous_hash=_sha(row["previous_hash"], "previous_hash"),
            event_hash=_sha(row["event_hash"], "event_hash"),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ForwardObservationError("forward event 无法解析") from exc


def _target_weights(value: object) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise ForwardObservationError("target_weights 必须是 mapping")
    result: dict[str, float] = {}
    for raw_code, raw_weight in value.items():
        code = _security_code(raw_code, "target_weights code")
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise ForwardObservationError("target weight 必须是有限非负数")
        weight = float(raw_weight)
        if not math.isfinite(weight) or weight < 0 or weight > 1:
            raise ForwardObservationError("target weight 必须位于 [0, 1]")
        result[code] = weight
    total = math.fsum(result.values())
    if total > 1 and total - 1 > 8 * math.ulp(max(total, 1.0)):
        raise ForwardObservationError("target_weights 总和不得超过 1")
    return dict(sorted(result.items()))


def _theoretical_orders(
    value: Sequence[Mapping[str, object]],
    *,
    signal_session: date,
    execution_session: date,
) -> list[dict[str, object]]:
    records = _records(value, "theoretical_orders")
    result: list[dict[str, object]] = []
    identities: set[tuple[str, str]] = set()
    for item in records:
        if set(item) != {"code", "side", "desired_shares"}:
            raise ForwardObservationError("theoretical order 必须精确包含 code/side/desired_shares")
        code = _security_code(item["code"], "order.code")
        side = _text(item["side"], "order.side").lower()
        if side not in {"buy", "sell"}:
            raise ForwardObservationError("order.side 必须是 buy/sell")
        shares = item["desired_shares"]
        if isinstance(shares, bool) or not isinstance(shares, int) or shares <= 0:
            raise ForwardObservationError("order.desired_shares 必须是正整数")
        identity = (code, side)
        if identity in identities:
            raise ForwardObservationError("同一证券/方向只能有一条理论订单")
        identities.add(identity)
        result.append(
            {
                "code": code,
                "side": side,
                "desired_shares": shares,
                "submitted_session": signal_session.isoformat(),
                "execution_session": execution_session.isoformat(),
            }
        )
    return sorted(result, key=lambda item: (str(item["code"]), str(item["side"])))


def _validated_m2_replay(
    decision: ForwardDecision,
    payload: Mapping[str, object],
    *,
    market_sessions: tuple[date, ...],
    execution_data: Mapping[str, object],
    require_runner_envelope: bool,
) -> tuple[
    str,
    list[dict[str, object]],
    list[dict[str, object]],
    dict[str, object],
    tuple[str, ...],
]:
    supplied = _mapping(payload, "m2_ledger_payload")
    runner_envelope = supplied.get("schema_version") == ("quantfactory.runner-forward-replay.v1")
    if runner_envelope:
        expected_envelope_keys = {
            "schema_version",
            "runner_close_decision_hash",
            "signal_session",
            "execution_session",
            "predecision_ledger_hash",
            "data_snapshot",
            "m2_ledger",
            "replay_hash",
        }
        if set(supplied) != expected_envelope_keys:
            raise ForwardObservationError("Runner forward replay envelope 字段集非法")
        proof = decision.signals.get("runner_close_decision")
        if not isinstance(proof, Mapping):
            raise ForwardObservationError("forward decision 缺少 Runner close proof")
        if supplied.get("runner_close_decision_hash") != proof.get("decision_hash"):
            raise ForwardObservationError("Runner replay 与冻结 close decision hash 不一致")
        if supplied.get("predecision_ledger_hash") != proof.get("predecision_ledger_hash"):
            raise ForwardObservationError("Runner replay 收盘前账本 hash 与冻结证明不一致")
        if (
            supplied.get("signal_session") != decision.signal_session.isoformat()
            or supplied.get("execution_session") != decision.execution_session.isoformat()
        ):
            raise ForwardObservationError("Runner replay signal/execution session 不一致")
        replay_snapshot = supplied.get("data_snapshot")
        if not isinstance(replay_snapshot, Mapping) or set(replay_snapshot) != {
            "snapshot_id",
            "manifest_hash",
            "authorized_window",
            "sealed_data_bound",
        }:
            raise ForwardObservationError("Runner replay data_snapshot 字段集非法")
        expected_snapshot = {
            "snapshot_id": execution_data["snapshot_id"],
            "manifest_hash": execution_data["manifest_hash"],
            "authorized_window": execution_data["authorized_window"],
            "sealed_data_bound": True,
        }
        if dict(replay_snapshot) != expected_snapshot:
            raise ForwardObservationError("Runner replay 未绑定当前 sealed execution 数据")
        replay_hash = _sha(supplied.get("replay_hash"), "runner replay_hash")
        replay_body = {key: supplied[key] for key in supplied if key != "replay_hash"}
        if _hash(replay_body) != replay_hash:
            raise ForwardObservationError("Runner replay_hash 与内容不一致")
        normalized = _mapping(supplied.get("m2_ledger"), "runner replay m2_ledger")
    else:
        if require_runner_envelope:
            raise ForwardObservationError("LIVE_FORWARD replay 必须由 Runner 原生回放生成")
        normalized = supplied
    schema_version = normalized.get("schema_version")
    expected_keys = {
        "schema_version",
        "init_cash",
        "start_date",
        "end_date",
        "cost_config",
        "corporate_action_mode",
        "use_adjusted_signal_prices",
        "settlement_model",
        "daily",
        "holdings",
        "trades",
        "orders",
        "corporate_actions",
    }
    if schema_version == 3:
        expected_keys.add("corporate_action_schedule_hash")
    if schema_version not in {2, 3} or set(normalized) != expected_keys:
        raise ForwardObservationError("forward replay 只接受 M2 ledger schema v2/v3")
    if normalized.get("settlement_model") != A_SHARE_EQUITY_T1_MODEL_ID:
        raise ForwardObservationError("forward replay settlement_model 不是 A 股 T+1")
    ledger_start = _ledger_day(normalized.get("start_date"), "ledger.start_date")
    if runner_envelope:
        if ledger_start > decision.signal_session:
            raise ForwardObservationError("Runner replay ledger.start_date 晚于冻结 signal_session")
    elif ledger_start != decision.signal_session:
        raise ForwardObservationError("M2 ledger start_date 与冻结 signal_session 不一致")
    if _ledger_day(normalized.get("end_date"), "ledger.end_date") != decision.execution_session:
        raise ForwardObservationError("M2 ledger end_date 与冻结 execution_session 不一致")
    orders = _records(normalized.get("orders"), "m2_ledger_payload.orders")
    trades = _records(normalized.get("trades"), "m2_ledger_payload.trades")
    daily = _records(normalized.get("daily"), "m2_ledger_payload.daily")
    if not daily:
        raise ForwardObservationError("M2 ledger.daily 不得为空")
    daily_dates = [_ledger_day(item.get("date"), "ledger.daily.date") for item in daily]
    if daily_dates != sorted(daily_dates) or len(daily_dates) != len(set(daily_dates)):
        raise ForwardObservationError("M2 ledger.daily 日期必须唯一递增")
    if runner_envelope:
        if (
            daily_dates[0] != ledger_start
            or daily_dates[-1] != decision.execution_session
            or tuple(daily_dates[-2:]) != market_sessions
        ):
            raise ForwardObservationError(
                "Runner replay ledger.daily 末两日必须精确匹配相邻 SSE session"
            )
    elif (
        daily_dates[0] != decision.signal_session
        or daily_dates[-1] != decision.execution_session
        or tuple(daily_dates) != market_sessions
    ):
        raise ForwardObservationError("M2 ledger.daily 必须精确匹配相邻 SSE session")

    submitted: list[dict[str, object]] = []
    execution_orders: list[dict[str, object]] = []
    for item in orders:
        required = {"code", "side", "desired_shares", "submitted_date", "date"}
        if not required.issubset(item):
            raise ForwardObservationError("M2 order 缺少冻结订单身份字段")
        code = _security_code(item["code"], "M2 order.code")
        side = _text(item["side"], "M2 order.side").lower()
        if side not in {"buy", "sell"}:
            raise ForwardObservationError("M2 order.side 必须是 buy/sell")
        shares = item["desired_shares"]
        if isinstance(shares, bool) or not isinstance(shares, int) or shares <= 0:
            raise ForwardObservationError("M2 order.desired_shares 必须是正整数")
        submitted_day = _ledger_day(item["submitted_date"], "M2 order.submitted_date")
        execution_day = _ledger_day(item["date"], "M2 order.date")
        belongs_to_frozen_decision = (
            submitted_day == decision.signal_session and execution_day == decision.execution_session
        )
        if (
            runner_envelope
            and (
                submitted_day == decision.signal_session
                or execution_day == decision.execution_session
            )
            and not belongs_to_frozen_decision
        ):
            raise ForwardObservationError("Runner replay 含与冻结日期半匹配的订单")
        if runner_envelope and not belongs_to_frozen_decision:
            continue
        submitted.append(
            {
                "code": code,
                "side": side,
                "desired_shares": shares,
                "submitted_session": submitted_day.isoformat(),
                "execution_session": execution_day.isoformat(),
            }
        )
        execution_orders.append(item)
    submitted.sort(key=lambda item: (str(item["code"]), str(item["side"])))
    if _hash(submitted) != decision.theoretical_orders_hash:
        raise ForwardObservationError("M2 ledger 未精确执行已冻结理论订单集合")

    derived: set[str] = set()
    for row in daily:
        if row.get("settlement_invariant_passed") is not True:
            derived.add("M2_SETTLEMENT_INVARIANT_NOT_PROVEN")
        if row.get("accounting_invariant_passed") is not True:
            derived.add("M2_ACCOUNTING_INVARIANT_NOT_PROVEN")
    ledger_hash = hash_backtest_ledger_payload(normalized)
    if runner_envelope:
        execution_trades = [
            item
            for item in trades
            if _ledger_day(item.get("date"), "M2 trade.date") == decision.execution_session
        ]
    else:
        execution_orders = orders
        execution_trades = trades
    return (
        ledger_hash,
        execution_orders,
        execution_trades,
        daily[-1],
        tuple(sorted(derived)),
    )


def _monitoring(value: object) -> dict[str, object]:
    normalized = _mapping(value, "monitoring")
    expected = {
        "data_latency_seconds",
        "signal_drift_l1",
        "rejected_order_count",
        "max_volume_participation",
        "modeled_slippage_bps",
        "turnover_rate",
        "nav_difference",
    }
    if set(normalized) != expected:
        raise ForwardObservationError("monitoring 必须完整记录七个固定工程指标")
    for name in expected - {"rejected_order_count", "nav_difference", "modeled_slippage_bps"}:
        value = normalized[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ForwardObservationError(f"monitoring.{name} 必须是有限非负数")
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ForwardObservationError(f"monitoring.{name} 必须是有限非负数")
        normalized[name] = number
    rejected = normalized["rejected_order_count"]
    if isinstance(rejected, bool) or not isinstance(rejected, int) or rejected < 0:
        raise ForwardObservationError("monitoring.rejected_order_count 必须是非负整数")
    for name in ("nav_difference", "modeled_slippage_bps"):
        value = normalized[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ForwardObservationError(f"monitoring.{name} 必须是有限数")
        number = float(value)
        if not math.isfinite(number):
            raise ForwardObservationError(f"monitoring.{name} 必须是有限数")
        normalized[name] = number
    if normalized["max_volume_participation"] > 1:
        raise ForwardObservationError("monitoring.max_volume_participation 不得超过 1")
    return normalized


def _ledger_day(value: object, field: str) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        raise ForwardObservationError(f"{field} 必须是日频日期")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ForwardObservationError(f"{field} 必须是日频日期") from exc
    if parsed.time() != datetime.min.time():
        raise ForwardObservationError(f"{field} 不得包含盘中时刻")
    return parsed.date()


def _records(value: object, field: str) -> list[dict[str, object]]:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Sequence):
        raise ForwardObservationError(f"{field} 必须是 object sequence")
    return [_mapping(item, f"{field}[{index}]") for index, item in enumerate(value)]


def _codes(value: object, field: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ForwardObservationError(f"{field} 必须是字符串 sequence")
    normalized = tuple(_text(item, field) for item in value)
    if len(normalized) != len(set(normalized)):
        raise ForwardObservationError(f"{field} 不得重复")
    return tuple(sorted(normalized))


def _security_code(value: object, field: str) -> str:
    normalized = _text(value, field).upper()
    if _SECURITY_CODE_RE.fullmatch(normalized) is None:
        raise ForwardObservationError(f"{field} 不是规范 A 股代码")
    return normalized


def _mapping(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ForwardObservationError(f"{field} 必须是 mapping")
    normalized = _normalize_json(dict(value), field)
    if not isinstance(normalized, dict):
        raise ForwardObservationError(f"{field} 必须是 object")
    return normalized


def _frozen_mapping(value: object, field: str) -> Mapping[str, object]:
    normalized = _mapping(value, field)
    frozen = _freeze_json(normalized)
    if not isinstance(frozen, Mapping):
        raise ForwardObservationError(f"{field} 必须是 mapping")
    return frozen


def _freeze_json(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _normalize_json(value: object, field: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ForwardObservationError(f"{field} 禁止 NaN/Infinity")
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ForwardObservationError(f"{field} key 必须是非空字符串")
            result[key] = _normalize_json(item, f"{field}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [_normalize_json(item, f"{field}[]") for item in value]
    raise ForwardObservationError(f"{field} 含不可序列化类型: {type(value).__name__}")


def _strict_json(payload: str) -> object:
    def object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ForwardObservationError(f"forward JSON 含重复 key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise ForwardObservationError(f"forward JSON 禁止非有限数: {value}")

    return json.loads(
        payload,
        object_pairs_hook=object_pairs,
        parse_constant=reject_constant,
    )


def _canonical_json(value: object) -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ForwardObservationError("forward payload 不能稳定 JSON 序列化") from exc


def _hash(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _sha(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ForwardObservationError(f"{field} 必须是小写 SHA-256")
    return value


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ForwardObservationError(f"{field} 不得为空")
    normalized = value.strip()
    if any(ord(character) < 32 for character in normalized):
        raise ForwardObservationError(f"{field} 不得含控制字符")
    return normalized


def _timestamp(value: object, field: str) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ForwardObservationError(f"{field} timestamp 无效") from exc
    else:
        raise ForwardObservationError(f"{field} 必须是带时区 timestamp")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ForwardObservationError(f"{field} 必须带时区")
    return parsed.astimezone(UTC)


def _enum(enum_type, value: object, field: str):
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        raise ForwardObservationError(f"{field} 枚举值无效") from exc


def _utc_now() -> datetime:
    return datetime.now(UTC)


__all__ = [
    "ForwardCampaign",
    "ForwardDecision",
    "ForwardObservationError",
    "ForwardObservationLedger",
    "ForwardObservationMode",
    "ForwardObservationReport",
    "ForwardReplay",
    "ForwardReview",
    "ForwardReviewAction",
]
