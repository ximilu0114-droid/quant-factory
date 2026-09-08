"""Frozen StrategyArtifact execution inside the isolated LOCKED evaluator.

The adapter deliberately reuses ``FileFeatureExchange`` and
``DailyBacktestRunner``.  It accepts no model, optimizer, callback, or mutable
strategy source.  Every result-changing input is part of a canonical package or
decision policy whose hash is owner-signed by ``LockedEvaluationRequest``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from src.backtest.costs import CostConfig
from src.backtest.file_exchange import FileFeatureExchange
from src.backtest.runner import DailyBacktestRunner
from src.data_access import (
    AccessPurpose,
    AuditLedger,
    DataPlane,
    DateWindow,
    DevDataGateway,
    DevDataSession,
    RunDataContext,
)
from src.data_access.snapshot import (
    SNAPSHOT_MANIFEST_NAME,
    DevSnapshotManifest,
    SnapshotIntegrityError,
    _attest_read_only_snapshot_tree,
)
from src.data_layer.benchmark import load_sealed_benchmark_series
from src.data_layer.data_quality import assess_sealed_snapshot_quality
from src.data_layer.index_universe import load_point_in_time_index_universe
from src.evaluation.metrics import compute_metrics
from src.experiments.campaign import LockedExposureRequest
from src.strategy_factory.adapter import instantiate_strategy_artifact
from src.strategy_factory.artifact import (
    StrategyArtifact,
    strategy_artifact_from_dict,
    validate_strategy_parameters,
)

from .contracts import (
    LockedEvaluationOutcome,
    LockedEvaluationOutcomeStatus,
    LockedEvaluationRequest,
)
from .service import LockedEvaluationDataset, LockedEvaluatorError

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_STOCK_RE = re.compile(r"^[0-9]{6}\.(?:SH|SZ|BJ)$")
_INDEX_RE = re.compile(r"^[A-Z0-9]{3,16}\.[A-Z0-9]{2,8}$")
_MAX_PACKAGE_BYTES = 4 * 1024 * 1024
_ALLOWED_UNIVERSE_MODES = frozenset(
    {
        "fixed_user_csv",
        "packaged_fixed_current_selection",
        "point_in_time_index_weight",
    }
)
_ALLOWED_METRICS = frozenset(
    {
        "active_total_return",
        "alpha",
        "annual_return",
        "beta",
        "calmar",
        "final_value",
        "information_ratio",
        "max_consecutive_loss",
        "max_drawdown",
        "n_days",
        "n_trades",
        "profit_loss_ratio",
        "sharpe",
        "total_cost_rate",
        "total_return",
        "turnover",
        "volatility",
        "win_rate",
    }
)
_OPERATORS = frozenset({">", ">=", "<", "<="})


class LockedStrategyAdapterError(LockedEvaluatorError):
    """A frozen package cannot be executed without changing its meaning."""


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _hash(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise LockedStrategyAdapterError(f"{field} 必须是小写 SHA-256")
    return value


def _identifier(value: object, field: str) -> str:
    if not isinstance(value, str) or _ID_RE.fullmatch(value) is None:
        raise LockedStrategyAdapterError(f"{field} 非规范")
    return value


def _finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LockedStrategyAdapterError(f"{field} 必须是有限数")
    result = float(value)
    if not math.isfinite(result):
        raise LockedStrategyAdapterError(f"{field} 必须是有限数")
    return result


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


def _freeze(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True, slots=True)
class LockedMetricRule:
    """One owner-chosen comparison; the platform supplies no threshold default."""

    metric: str
    operator: str
    threshold: float

    def __post_init__(self) -> None:
        if self.metric not in _ALLOWED_METRICS:
            raise LockedStrategyAdapterError(f"decision metric 不受支持: {self.metric!r}")
        if self.operator not in _OPERATORS:
            raise LockedStrategyAdapterError(f"decision operator 不受支持: {self.operator!r}")
        object.__setattr__(self, "threshold", _finite(self.threshold, "threshold"))

    def to_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "operator": self.operator,
            "threshold": self.threshold,
        }

    def evaluate(self, value: float) -> bool:
        return {
            ">": value > self.threshold,
            ">=": value >= self.threshold,
            "<": value < self.threshold,
            "<=": value <= self.threshold,
        }[self.operator]


@dataclass(frozen=True, slots=True)
class LockedDecisionPolicy:
    """Precommitted all-rules-must-pass policy for aggregate locked metrics."""

    rules: tuple[LockedMetricRule, ...]

    def __post_init__(self) -> None:
        rules = tuple(self.rules)
        if not rules or any(not isinstance(item, LockedMetricRule) for item in rules):
            raise LockedStrategyAdapterError("decision policy 至少需要一条显式 metric rule")
        keys = [(item.metric, item.operator) for item in rules]
        if len(keys) != len(set(keys)):
            raise LockedStrategyAdapterError("decision policy 不得重复 metric/operator")
        ordered = tuple(sorted(rules, key=lambda item: (item.metric, item.operator)))
        object.__setattr__(self, "rules", ordered)

    @property
    def policy_hash(self) -> str:
        return _hash(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.locked-decision-policy.v1",
            "combination": "ALL",
            "undefined_metric": "BLOCK",
            "research_blocker": "BLOCK",
            "rules": [item.to_dict() for item in self.rules],
        }


@dataclass(frozen=True, slots=True)
class LockedStrategyPackage:
    """Complete pre-LOCKED execution inputs for one frozen candidate."""

    candidate_id: str
    candidate_freeze_hash: str
    protocol_hash: str
    snapshot_id: str
    window: DateWindow
    strategy_artifact: StrategyArtifact
    strategy_parameters: Mapping[str, object]
    warmup_days: int
    universe_mode: str
    universe_codes: tuple[str, ...]
    index_universe: str | None
    universe_schedule_hash: str
    benchmark_index: str | None
    init_cash: float
    cost_config: Mapping[str, object]
    signal_price: str
    corporate_action_mode: str
    unknown_st_policy: str
    max_stale_mark_sessions: int
    risk_free_rate: float
    trading_days_per_year: int
    package_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidate_id", _sha256(self.candidate_id, "candidate_id"))
        object.__setattr__(
            self,
            "candidate_freeze_hash",
            _sha256(self.candidate_freeze_hash, "candidate_freeze_hash"),
        )
        object.__setattr__(self, "protocol_hash", _sha256(self.protocol_hash, "protocol_hash"))
        object.__setattr__(self, "snapshot_id", _identifier(self.snapshot_id, "snapshot_id"))
        if not isinstance(self.window, DateWindow):
            raise LockedStrategyAdapterError("window 必须是 DateWindow")
        if not isinstance(self.strategy_artifact, StrategyArtifact):
            raise LockedStrategyAdapterError("strategy_artifact 必须是 StrategyArtifact")
        try:
            parameters = validate_strategy_parameters(
                self.strategy_artifact,
                self.strategy_parameters,
            )
        except (TypeError, ValueError) as exc:
            raise LockedStrategyAdapterError(f"strategy_parameters 非法: {exc}") from None
        object.__setattr__(self, "strategy_parameters", _freeze(parameters))
        if (
            isinstance(self.warmup_days, bool)
            or not isinstance(self.warmup_days, int)
            or self.warmup_days < 0
        ):
            raise LockedStrategyAdapterError("warmup_days 必须是非负整数")
        if self.universe_mode not in _ALLOWED_UNIVERSE_MODES:
            raise LockedStrategyAdapterError("universe_mode 不受支持")
        codes = tuple(self.universe_codes)
        if codes != tuple(sorted(set(codes))) or any(
            _STOCK_RE.fullmatch(code) is None for code in codes
        ):
            raise LockedStrategyAdapterError("universe_codes 必须规范、唯一且排序")
        if self.universe_mode == "point_in_time_index_weight":
            if codes or not isinstance(self.index_universe, str):
                raise LockedStrategyAdapterError("点时指数模式只允许 index_universe")
            normalized_index = self.index_universe.strip().upper()
            if _INDEX_RE.fullmatch(normalized_index) is None:
                raise LockedStrategyAdapterError("index_universe 非规范")
            object.__setattr__(self, "index_universe", normalized_index)
        elif not codes or self.index_universe is not None:
            raise LockedStrategyAdapterError("固定股票池模式必须精确声明 universe_codes")
        object.__setattr__(self, "universe_codes", codes)
        object.__setattr__(
            self,
            "universe_schedule_hash",
            _sha256(self.universe_schedule_hash, "universe_schedule_hash"),
        )
        if self.universe_mode != "point_in_time_index_weight" and (
            self.universe_schedule_hash != _fixed_universe_hash(codes)
        ):
            raise LockedStrategyAdapterError("固定股票池 schedule hash 与代码集不一致")
        if self.benchmark_index is not None:
            normalized_benchmark = self.benchmark_index.strip().upper()
            if _INDEX_RE.fullmatch(normalized_benchmark) is None:
                raise LockedStrategyAdapterError("benchmark_index 非规范")
            object.__setattr__(self, "benchmark_index", normalized_benchmark)
        cash = _finite(self.init_cash, "init_cash")
        if cash <= 0:
            raise LockedStrategyAdapterError("init_cash 必须为正")
        object.__setattr__(self, "init_cash", cash)
        if not isinstance(self.cost_config, Mapping):
            raise LockedStrategyAdapterError("cost_config 必须是完整 object")
        raw_cost = dict(self.cost_config)
        try:
            normalized_cost = asdict(CostConfig(**raw_cost))
        except (TypeError, ValueError) as exc:
            raise LockedStrategyAdapterError(f"cost_config 非法: {exc}") from None
        if raw_cost != normalized_cost:
            raise LockedStrategyAdapterError("cost_config 必须是 CostConfig 完整规范形式")
        object.__setattr__(self, "cost_config", MappingProxyType(normalized_cost))
        if self.signal_price not in {"adjusted", "raw"}:
            raise LockedStrategyAdapterError("signal_price 不受支持")
        if self.corporate_action_mode not in {"factor_receivable", "strict", "none"}:
            raise LockedStrategyAdapterError("locked adapter 尚不支持该 corporate_action_mode")
        if self.unknown_st_policy not in {"assume_non_st", "block", "raise"}:
            raise LockedStrategyAdapterError("unknown_st_policy 不受支持")
        if (
            isinstance(self.max_stale_mark_sessions, bool)
            or not isinstance(self.max_stale_mark_sessions, int)
            or self.max_stale_mark_sessions < 0
        ):
            raise LockedStrategyAdapterError("max_stale_mark_sessions 必须是非负整数")
        risk_free = _finite(self.risk_free_rate, "risk_free_rate")
        if risk_free <= -1:
            raise LockedStrategyAdapterError("risk_free_rate 必须大于 -1")
        object.__setattr__(self, "risk_free_rate", risk_free)
        if (
            isinstance(self.trading_days_per_year, bool)
            or not isinstance(self.trading_days_per_year, int)
            or self.trading_days_per_year < 1
        ):
            raise LockedStrategyAdapterError("trading_days_per_year 必须是正整数")
        object.__setattr__(self, "package_hash", _sha256(self.package_hash, "package_hash"))
        if self.package_hash != _hash(self.body_dict()):
            raise LockedStrategyAdapterError("package_hash 与冻结执行内容不一致")

    @classmethod
    def create(cls, **values: object) -> LockedStrategyPackage:
        body = _package_body(values)
        return cls(**values, package_hash=_hash(body))  # type: ignore[arg-type]

    def body_dict(self) -> dict[str, object]:
        return _package_body(
            {
                "candidate_id": self.candidate_id,
                "candidate_freeze_hash": self.candidate_freeze_hash,
                "protocol_hash": self.protocol_hash,
                "snapshot_id": self.snapshot_id,
                "window": self.window,
                "strategy_artifact": self.strategy_artifact,
                "strategy_parameters": _plain(self.strategy_parameters),
                "warmup_days": self.warmup_days,
                "universe_mode": self.universe_mode,
                "universe_codes": self.universe_codes,
                "index_universe": self.index_universe,
                "universe_schedule_hash": self.universe_schedule_hash,
                "benchmark_index": self.benchmark_index,
                "init_cash": self.init_cash,
                "cost_config": dict(self.cost_config),
                "signal_price": self.signal_price,
                "corporate_action_mode": self.corporate_action_mode,
                "unknown_st_policy": self.unknown_st_policy,
                "max_stale_mark_sessions": self.max_stale_mark_sessions,
                "risk_free_rate": self.risk_free_rate,
                "trading_days_per_year": self.trading_days_per_year,
            }
        )

    def to_dict(self) -> dict[str, object]:
        return {**self.body_dict(), "package_hash": self.package_hash}


def _package_body(values: Mapping[str, object]) -> dict[str, object]:
    required = {
        "candidate_id",
        "candidate_freeze_hash",
        "protocol_hash",
        "snapshot_id",
        "window",
        "strategy_artifact",
        "strategy_parameters",
        "warmup_days",
        "universe_mode",
        "universe_codes",
        "index_universe",
        "universe_schedule_hash",
        "benchmark_index",
        "init_cash",
        "cost_config",
        "signal_price",
        "corporate_action_mode",
        "unknown_st_policy",
        "max_stale_mark_sessions",
        "risk_free_rate",
        "trading_days_per_year",
    }
    if set(values) != required:
        raise LockedStrategyAdapterError("locked strategy package create 参数必须精确完整")
    window = values["window"]
    artifact = values["strategy_artifact"]
    if not isinstance(window, DateWindow) or not isinstance(artifact, StrategyArtifact):
        raise LockedStrategyAdapterError("package window/artifact 类型无效")
    return {
        "schema_version": "quantfactory.locked-strategy-package.v1",
        "candidate_id": values["candidate_id"],
        "candidate_freeze_hash": values["candidate_freeze_hash"],
        "protocol_hash": values["protocol_hash"],
        "snapshot_id": values["snapshot_id"],
        "window": window.to_dict(),
        "strategy_artifact": artifact.to_dict(),
        "strategy_parameters": _plain(values["strategy_parameters"]),
        "warmup_days": values["warmup_days"],
        "universe_mode": values["universe_mode"],
        "universe_codes": list(values["universe_codes"]),  # type: ignore[arg-type]
        "index_universe": values["index_universe"],
        "universe_schedule_hash": values["universe_schedule_hash"],
        "benchmark_index": values["benchmark_index"],
        "init_cash": values["init_cash"],
        "cost_config": _plain(values["cost_config"]),
        "signal_price": values["signal_price"],
        "corporate_action_mode": values["corporate_action_mode"],
        "unknown_st_policy": values["unknown_st_policy"],
        "max_stale_mark_sessions": values["max_stale_mark_sessions"],
        "risk_free_rate": values["risk_free_rate"],
        "trading_days_per_year": values["trading_days_per_year"],
    }


def locked_decision_policy_from_dict(payload: Mapping[str, object]) -> LockedDecisionPolicy:
    required = {
        "schema_version",
        "combination",
        "undefined_metric",
        "research_blocker",
        "rules",
    }
    if not isinstance(payload, Mapping) or set(payload) != required:
        raise LockedStrategyAdapterError("locked decision policy 字段集非法")
    if (
        payload.get("schema_version") != "quantfactory.locked-decision-policy.v1"
        or payload.get("combination") != "ALL"
        or payload.get("undefined_metric") != "BLOCK"
        or payload.get("research_blocker") != "BLOCK"
        or not isinstance(payload.get("rules"), list)
    ):
        raise LockedStrategyAdapterError("locked decision policy 固定语义非法")
    rules: list[LockedMetricRule] = []
    for raw in payload["rules"]:  # type: ignore[index]
        if not isinstance(raw, Mapping) or set(raw) != {"metric", "operator", "threshold"}:
            raise LockedStrategyAdapterError("locked decision rule 字段集非法")
        rules.append(
            LockedMetricRule(
                metric=raw["metric"],  # type: ignore[arg-type]
                operator=raw["operator"],  # type: ignore[arg-type]
                threshold=raw["threshold"],  # type: ignore[arg-type]
            )
        )
    policy = LockedDecisionPolicy(tuple(rules))
    if dict(payload) != policy.to_dict():
        raise LockedStrategyAdapterError("locked decision policy 非规范")
    return policy


def locked_strategy_package_from_dict(payload: Mapping[str, object]) -> LockedStrategyPackage:
    body_keys = set(_package_body_keys())
    if not isinstance(payload, Mapping) or set(payload) != body_keys | {"package_hash"}:
        raise LockedStrategyAdapterError("locked strategy package 字段集非法")
    if payload.get("schema_version") != "quantfactory.locked-strategy-package.v1":
        raise LockedStrategyAdapterError("locked strategy package schema_version 非法")
    window = payload.get("window")
    artifact = payload.get("strategy_artifact")
    if not isinstance(window, Mapping) or set(window) != {"start", "end"}:
        raise LockedStrategyAdapterError("locked strategy package window 非法")
    if not isinstance(artifact, Mapping):
        raise LockedStrategyAdapterError("locked strategy package artifact 非法")
    package = LockedStrategyPackage(
        candidate_id=payload["candidate_id"],  # type: ignore[arg-type]
        candidate_freeze_hash=payload["candidate_freeze_hash"],  # type: ignore[arg-type]
        protocol_hash=payload["protocol_hash"],  # type: ignore[arg-type]
        snapshot_id=payload["snapshot_id"],  # type: ignore[arg-type]
        window=DateWindow(window["start"], window["end"]),
        strategy_artifact=strategy_artifact_from_dict(artifact),
        strategy_parameters=payload["strategy_parameters"],  # type: ignore[arg-type]
        warmup_days=payload["warmup_days"],  # type: ignore[arg-type]
        universe_mode=payload["universe_mode"],  # type: ignore[arg-type]
        universe_codes=tuple(payload["universe_codes"]),  # type: ignore[arg-type]
        index_universe=payload["index_universe"],  # type: ignore[arg-type]
        universe_schedule_hash=payload["universe_schedule_hash"],  # type: ignore[arg-type]
        benchmark_index=payload["benchmark_index"],  # type: ignore[arg-type]
        init_cash=payload["init_cash"],  # type: ignore[arg-type]
        cost_config=payload["cost_config"],  # type: ignore[arg-type]
        signal_price=payload["signal_price"],  # type: ignore[arg-type]
        corporate_action_mode=payload["corporate_action_mode"],  # type: ignore[arg-type]
        unknown_st_policy=payload["unknown_st_policy"],  # type: ignore[arg-type]
        max_stale_mark_sessions=payload["max_stale_mark_sessions"],  # type: ignore[arg-type]
        risk_free_rate=payload["risk_free_rate"],  # type: ignore[arg-type]
        trading_days_per_year=payload["trading_days_per_year"],  # type: ignore[arg-type]
        package_hash=payload["package_hash"],  # type: ignore[arg-type]
    )
    if dict(payload) != package.to_dict():
        raise LockedStrategyAdapterError("locked strategy package 非规范")
    return package


def _package_body_keys() -> tuple[str, ...]:
    return (
        "schema_version",
        "candidate_id",
        "candidate_freeze_hash",
        "protocol_hash",
        "snapshot_id",
        "window",
        "strategy_artifact",
        "strategy_parameters",
        "warmup_days",
        "universe_mode",
        "universe_codes",
        "index_universe",
        "universe_schedule_hash",
        "benchmark_index",
        "init_cash",
        "cost_config",
        "signal_price",
        "corporate_action_mode",
        "unknown_st_policy",
        "max_stale_mark_sessions",
        "risk_free_rate",
        "trading_days_per_year",
    )


def read_locked_strategy_package(path: str | Path) -> LockedStrategyPackage:
    return locked_strategy_package_from_dict(_read_strict_json(path, "locked strategy package"))


def read_locked_decision_policy(path: str | Path) -> LockedDecisionPolicy:
    return locked_decision_policy_from_dict(_read_strict_json(path, "locked decision policy"))


class LockedStrategyBacktestEvaluator:
    """Trusted callback that runs one frozen package and returns aggregate evidence only."""

    def __init__(
        self,
        *,
        package: LockedStrategyPackage,
        decision_policy: LockedDecisionPolicy,
        audit: AuditLedger,
    ) -> None:
        if not isinstance(package, LockedStrategyPackage):
            raise TypeError("package 必须是 LockedStrategyPackage")
        if not isinstance(decision_policy, LockedDecisionPolicy):
            raise TypeError("decision_policy 必须是 LockedDecisionPolicy")
        if not isinstance(audit, AuditLedger):
            raise TypeError("audit 必须是 evaluator AuditLedger")
        self._package = package
        self._policy = decision_policy
        self._audit = audit

    def __call__(
        self,
        dataset: LockedEvaluationDataset,
        request: LockedEvaluationRequest,
    ) -> LockedEvaluationOutcome:
        self._validate_request(request)
        session, embedded_manifest = _open_evaluator_session(
            dataset=dataset,
            request=request,
            package=self._package,
            audit=self._audit,
        )
        strategy = instantiate_strategy_artifact(
            self._package.strategy_artifact,
            parameters=self._package.strategy_parameters,
        )
        quality = assess_sealed_snapshot_quality(session)
        detailed_blockers: dict[str, object] = {
            "data_quality": list(quality.research_blockers),
        }
        blockers: set[str] = set()
        if not quality.research_ready or quality.research_blockers:
            blockers.add("data_quality_not_research_ready")

        codes, point_in_time_universe = self._resolve_universe(session, blockers, detailed_blockers)
        benchmark = self._resolve_benchmark(session, blockers, detailed_blockers)
        history_start = self._package.window.start - timedelta(days=self._package.warmup_days)
        exchange = FileFeatureExchange(
            codes=list(codes),
            start_time=self._package.window.start.isoformat(),
            end_time=self._package.window.end.isoformat(),
            history_start_time=history_start.isoformat(),
            data_session=session,
            deal_price=("$open", "$open"),
            unknown_st_policy=self._package.unknown_st_policy,  # type: ignore[arg-type]
        )
        _assert_strategy_warmup(exchange.quote_df, self._package)
        factor_diagnostics = dict(getattr(exchange, "factor_diagnostics", {}))
        rule_diagnostics = dict(getattr(exchange, "rule_diagnostics", {}))
        detailed_blockers["factor_diagnostics"] = factor_diagnostics
        detailed_blockers["rule_diagnostics"] = rule_diagnostics
        if factor_diagnostics.get("missing_factor_rows", 0):
            blockers.add("factor_data_incomplete")
        if rule_diagnostics.get("market_state_unknown_rows", 0):
            blockers.add("market_state_incomplete")
        if rule_diagnostics.get("limit_rule_unknown_rows", 0):
            blockers.add("price_limit_rules_incomplete")
        if rule_diagnostics.get("suspension_source") != "tushare.suspend_d":
            blockers.add("suspension_history_not_certified")
        if self._package.unknown_st_policy == "assume_non_st":
            blockers.add("unknown_st_assumption_enabled")
        if self._package.corporate_action_mode == "none":
            blockers.add("corporate_actions_not_modeled")
        elif self._package.corporate_action_mode == "factor_receivable":
            blockers.add("corporate_actions_are_approximate")

        runner = DailyBacktestRunner(
            exchange=exchange,
            strategy=strategy,
            init_cash=self._package.init_cash,
            cost_cfg=CostConfig(**dict(self._package.cost_config)),
            start_date=self._package.window.start.isoformat(),
            end_date=self._package.window.end.isoformat(),
            use_adjusted_signal_prices=self._package.signal_price == "adjusted",
            corporate_action_mode=self._package.corporate_action_mode,  # type: ignore[arg-type]
            max_stale_mark_sessions=self._package.max_stale_mark_sessions,
            point_in_time_universe=point_in_time_universe,
        )
        result = runner.run()
        benchmark_levels = None
        if benchmark is not None:
            benchmark_levels = benchmark.close_series().loc[
                pd.Timestamp(self._package.window.start) : pd.Timestamp(self._package.window.end)
            ]
        metrics = _aggregate_metrics(
            result,
            benchmark_levels=benchmark_levels,
            package=self._package,
        )
        policy_failures = _policy_failures(self._policy, metrics)
        if policy_failures:
            blockers.add("decision_policy_not_satisfied")
        detailed_blockers["policy_failures"] = policy_failures
        detailed_blockers["blockers"] = sorted(blockers)

        evidence = {
            "backtest_ledger": _sha256(result.ledger_hash, "ledger_hash"),
            "data_quality_report": _sha256(quality.report_hash, "quality.report_hash"),
            "decision_policy": self._policy.policy_hash,
            "diagnostics": _hash(detailed_blockers),
            "embedded_snapshot_manifest": embedded_manifest.manifest_hash,
            "locked_strategy_package": self._package.package_hash,
            "metrics": _hash(metrics),
            "universe_schedule": self._package.universe_schedule_hash,
        }
        if benchmark is not None:
            evidence["benchmark_series"] = benchmark.series_hash
        status = (
            LockedEvaluationOutcomeStatus.PASSED
            if not blockers
            else LockedEvaluationOutcomeStatus.BLOCKED
        )
        return LockedEvaluationOutcome(
            status=status,
            metrics=metrics,
            evidence_hashes=evidence,
            blockers=tuple(sorted(blockers)),
        )

    def _validate_request(self, request: LockedEvaluationRequest) -> None:
        if not isinstance(request, LockedEvaluationRequest):
            raise LockedStrategyAdapterError("request 必须是 LockedEvaluationRequest")
        expected = {
            "candidate_id": self._package.candidate_id,
            "protocol_hash": self._package.protocol_hash,
            "snapshot_id": self._package.snapshot_id,
            "window": self._package.window,
            "candidate_package_hash": self._package.package_hash,
            "decision_policy_hash": self._policy.policy_hash,
        }
        for field, value in expected.items():
            if getattr(request, field) != value:
                raise LockedStrategyAdapterError(f"request.{field} 与冻结执行包不一致")

    def validate_campaign_request(
        self, request: LockedEvaluationRequest, exposure: LockedExposureRequest
    ) -> None:
        """Validate all frozen inputs and the full read window without opening data."""
        self._validate_request(request)
        if not isinstance(exposure, LockedExposureRequest):
            raise LockedStrategyAdapterError("exposure 必须是 LockedExposureRequest")
        physical_window = DateWindow(
            self._package.window.start - timedelta(days=self._package.warmup_days),
            self._package.window.end,
        )
        if exposure.window != physical_window:
            raise LockedStrategyAdapterError("campaign exposure 必须精确覆盖 warm-up 与评分窗口")
        if exposure.artifact_hash != self._package.strategy_artifact.artifact_hash:
            raise LockedStrategyAdapterError("campaign exposure 与冻结 strategy artifact 不一致")

    def _resolve_universe(self, session, blockers, detailed):
        package = self._package
        if package.universe_mode == "point_in_time_index_weight":
            universe = load_point_in_time_index_universe(session, package.index_universe)
            if universe.schedule_hash != package.universe_schedule_hash:
                raise LockedStrategyAdapterError("运行期 index schedule 与冻结 hash 不一致")
            codes = sorted(universe.members_between(package.window.start, package.window.end))
            diagnostics = universe.diagnostics()
            detailed["universe"] = diagnostics
            if diagnostics.get("historical_availability") != "VERIFIED":
                blockers.add("index_constituent_availability_unverified")
            return codes, universe
        detailed["universe"] = {
            "mode": package.universe_mode,
            "schedule_hash": package.universe_schedule_hash,
            "count": len(package.universe_codes),
        }
        blockers.add("fixed_universe_historical_availability_unverified")
        return package.universe_codes, None

    def _resolve_benchmark(self, session, blockers, detailed):
        if self._package.benchmark_index is None:
            blockers.add("benchmark_not_provided")
            detailed["benchmark"] = None
            return None
        benchmark = load_sealed_benchmark_series(session, self._package.benchmark_index)
        detailed["benchmark"] = benchmark.diagnostics()
        if not benchmark.research_ready or benchmark.research_blockers:
            blockers.add("benchmark_not_research_ready")
        return benchmark


def _open_evaluator_session(
    *,
    dataset: LockedEvaluationDataset,
    request: LockedEvaluationRequest,
    package: LockedStrategyPackage,
    audit: AuditLedger,
) -> tuple[DevDataSession, DevSnapshotManifest]:
    """Create an evaluator-internal session over an exact sealed snapshot tree."""
    if not isinstance(dataset, LockedEvaluationDataset):
        raise LockedStrategyAdapterError("dataset 必须是 LockedEvaluationDataset")
    dataset.verify_all()
    # This private handle never leaves the fixed evaluator adapter.  Python object
    # privacy is not the trust boundary; the dedicated OS account and deployed
    # callback set are.  Strategy code receives only a history DataFrame.
    root = dataset._root
    try:
        published = _attest_read_only_snapshot_tree(
            root,
            expected_snapshot_id=request.snapshot_id,
        )
    except (OSError, SnapshotIntegrityError) as exc:
        raise LockedStrategyAdapterError(f"locked snapshot tree 无法复验: {exc}") from None
    manifest = published.manifest
    if manifest.snapshot_id != request.snapshot_id:
        raise LockedStrategyAdapterError("embedded snapshot_id 与 request 不一致")
    physical_window = DateWindow(
        package.window.start - timedelta(days=package.warmup_days),
        package.window.end,
    )
    if not manifest.coverage.contains(physical_window):
        raise LockedStrategyAdapterError("embedded snapshot coverage 不含评分窗口与 warm-up")
    expected_entries = {SNAPSHOT_MANIFEST_NAME}
    for entry in manifest.entries:
        relative = f"objects/{entry.root_id}/{entry.relative_path}"
        expected_entries.add(relative)
        locked_entry = dataset._entries.get(relative)
        if (
            locked_entry is None
            or locked_entry.content_hash != entry.content_hash
            or locked_entry.size_bytes != entry.size_bytes
        ):
            raise LockedStrategyAdapterError("embedded snapshot object 与 locked manifest 不一致")
    if set(dataset.entry_names) != expected_entries:
        raise LockedStrategyAdapterError("locked vault 必须精确包含一个 sealed snapshot tree")
    roots = dict(published.roots)
    if set(roots) != {"raw", "qlib"}:
        raise LockedStrategyAdapterError("locked snapshot 必须精确包含 raw/qlib roots")
    context = RunDataContext(
        run_id=f"locked-{request.request_hash[:24]}",
        actor="locked-evaluator.strategy-adapter",
        protocol_hash=request.protocol_hash,
        snapshot_id=request.snapshot_id,
        plane=DataPlane.DEV,
        purpose=AccessPurpose.DEMO,
    )
    gateway = DevDataGateway(
        roots=roots,
        snapshots={published.snapshot.snapshot_id: published.snapshot},
        attestations={published.snapshot.snapshot_id: published.attestation},
        locked_oos_start=None,
        audit=audit,
    )
    raw_permit = gateway.authorize_read(
        context=context,
        window=physical_window,
        root_id="raw",
    )
    qlib_permit = gateway.authorize_read(
        context=context,
        window=physical_window,
        root_id="qlib",
    )
    return (
        DevDataSession(
            gateway=gateway,
            context=context,
            window=physical_window,
            raw_permit=raw_permit,
            qlib_permit=qlib_permit,
            _sealed_raw_entries=MappingProxyType(
                {entry.relative_path: entry for entry in manifest.entries if entry.root_id == "raw"}
            ),
        ),
        manifest,
    )


def _aggregate_metrics(result, *, benchmark_levels, package) -> dict[str, float]:
    if result.daily.empty or "nav" not in result.daily:
        return {
            "final_value": float(result.final_value),
            "n_days": float(result.n_days),
            "n_trades": float(result.n_trades),
        }
    nav = pd.to_numeric(result.daily["nav"], errors="raise").astype("float64")
    report = compute_metrics(
        nav,
        trades=result.trades,
        benchmark=benchmark_levels,
        risk_free_rate=package.risk_free_rate,
        trading_days_per_year=package.trading_days_per_year,
    )
    raw = {name: value for name, value in report.to_dict().items()}
    raw.update(
        {
            "final_value": result.final_value,
            "n_days": result.n_days,
            "n_trades": result.n_trades,
            "total_cost_rate": (
                result.total_commission
                + result.total_stamp_tax
                + result.total_transfer_fee
                + result.total_impact_cost
            )
            / package.init_cash,
        }
    )
    if benchmark_levels is not None and len(benchmark_levels) >= 2:
        raw["active_total_return"] = report.total_return - float(
            benchmark_levels.iloc[-1] / benchmark_levels.iloc[0] - 1
        )
    return {
        name: float(value)
        for name, value in sorted(raw.items())
        if name in _ALLOWED_METRICS
        and not isinstance(value, bool)
        and isinstance(value, (int, float, np.integer, np.floating))
        and math.isfinite(float(value))
    }


def _policy_failures(
    policy: LockedDecisionPolicy,
    metrics: Mapping[str, float],
) -> list[dict[str, object]]:
    failures: list[dict[str, object]] = []
    for rule in policy.rules:
        value = metrics.get(rule.metric)
        if value is None or not rule.evaluate(value):
            failures.append(
                {
                    "metric": rule.metric,
                    "operator": rule.operator,
                    "threshold": rule.threshold,
                    "observed": value,
                }
            )
    return failures


def _assert_strategy_warmup(frame: pd.DataFrame, package: LockedStrategyPackage) -> None:
    if not isinstance(frame.index, pd.MultiIndex) or "datetime" not in frame.index.names:
        raise LockedStrategyAdapterError("exchange quote_df 缺少 datetime MultiIndex")
    dates = pd.DatetimeIndex(frame.index.get_level_values("datetime")).normalize().unique()
    observed = int((dates < pd.Timestamp(package.window.start)).sum())
    required = package.strategy_artifact.contract.max_signal_lookback_sessions
    if observed < required:
        raise LockedStrategyAdapterError(
            f"warm-up 实际只有 {observed} 个交易日，少于策略声明的 {required}"
        )


def _fixed_universe_hash(codes: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(codes).encode("utf-8")).hexdigest()


def fixed_universe_schedule_hash(codes: Sequence[str]) -> str:
    """Return the exact hash required by a fixed-universe package."""
    normalized = tuple(sorted(set(codes)))
    if not normalized or any(_STOCK_RE.fullmatch(code) is None for code in normalized):
        raise LockedStrategyAdapterError("固定股票池代码非规范")
    return _fixed_universe_hash(normalized)


def _read_strict_json(path: str | Path, label: str) -> dict[str, object]:
    target = Path(path).expanduser().absolute()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(target, flags)
    except OSError as exc:
        raise LockedStrategyAdapterError(f"{label} 无法打开") from exc
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_size > _MAX_PACKAGE_BYTES
        ):
            raise LockedStrategyAdapterError(f"{label} 必须是受限大小的单链接普通文件")
        payload = bytearray()
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            payload.extend(chunk)
        after = os.fstat(descriptor)
        identity = lambda item: (
            item.st_dev,
            item.st_ino,
            item.st_size,
            item.st_mtime_ns,
            item.st_ctime_ns,
        )
        if identity(before) != identity(after) or len(payload) != after.st_size:
            raise LockedStrategyAdapterError(f"{label} 读取期间变化")
    finally:
        os.close(descriptor)

    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in items:
            if key in result:
                raise LockedStrategyAdapterError(f"{label} 含重复 JSON key")
            result[key] = value
        return result

    try:
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=pairs,
            parse_constant=lambda constant: (_raise_nonfinite(label, constant)),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LockedStrategyAdapterError(f"{label} 不是规范 JSON") from exc
    if not isinstance(value, dict):
        raise LockedStrategyAdapterError(f"{label} 顶层必须是 object")
    return value


def _raise_nonfinite(label: str, value: str) -> object:
    raise LockedStrategyAdapterError(f"{label} 禁止非有限 JSON 数: {value}")


__all__ = [
    "LockedDecisionPolicy",
    "LockedMetricRule",
    "LockedStrategyAdapterError",
    "LockedStrategyBacktestEvaluator",
    "LockedStrategyPackage",
    "fixed_universe_schedule_hash",
    "locked_decision_policy_from_dict",
    "locked_strategy_package_from_dict",
    "read_locked_decision_policy",
    "read_locked_strategy_package",
]
