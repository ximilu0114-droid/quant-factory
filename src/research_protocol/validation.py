"""Structural validation and fail-closed M0 research gates."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from itertools import pairwise
from numbers import Integral, Real
from typing import Any

from .decisions import find_undecided, is_tbd
from .hash import compute_content_hash
from .paths import protocol_path
from .types import ResearchProtocol

_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ValidationIssue:
    """A single protocol validation failure."""

    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


class ProtocolValidationError(ValueError):
    """Raised when a protocol cannot be used for the requested run mode."""

    def __init__(self, issues: list[ValidationIssue]) -> None:
        self.issues = tuple(issues)
        detail = "\n".join(f"- {issue}" for issue in issues)
        super().__init__(f"ResearchProtocol 校验失败：\n{detail}")


def validate_protocol(
    protocol: ResearchProtocol,
    *,
    require_decided: bool = False,
    require_sealed: bool = False,
    require_author: bool = False,
) -> list[ValidationIssue]:
    """Return all structural and M0 readiness failures without mutating ``protocol``."""
    issues: list[ValidationIssue] = []

    def add(path: str, message: str) -> None:
        issues.append(ValidationIssue(path, message))

    try:
        protocol_path(protocol.name)
    except (TypeError, ValueError):
        add("name", "只允许小写字母、数字、下划线和连字符，最长 64 字符")
    if not _SEMVER_RE.fullmatch(protocol.version):
        add("version", "必须是 major.minor.patch")
    elif protocol.content_hash and protocol.version == "0.0.0":
        add("version", "已封存协议不得使用 0.0.0")
    elif not protocol.content_hash and protocol.version != "0.0.0":
        add("version", "未封存草案必须使用 0.0.0")
    expected_hash = compute_content_hash(protocol)
    if protocol.content_hash and protocol.content_hash != expected_hash:
        add("content_hash", "与协议内容不匹配")
    if protocol.content_hash and not re.fullmatch(r"[0-9a-f]{64}", protocol.content_hash):
        add("content_hash", "必须是完整 64 字符 SHA-256")
    if protocol.parent_content_hash and not re.fullmatch(
        r"[0-9a-f]{64}", protocol.parent_content_hash
    ):
        add("parent_content_hash", "必须是完整 64 字符 SHA-256")
    if require_sealed and not protocol.content_hash:
        add("content_hash", "RESEARCH 运行必须使用已封存协议")
    if require_author and not protocol.author.strip():
        add("author", "已封存协议必须记录审计确认人（不等同于密码学签名）")
    if require_sealed:
        _validate_created_at(add, protocol.created_at)

    if require_decided:
        for path in find_undecided(protocol):
            add(path, "仍为 TBD-USER")

    _validate_choice(add, "backtest_kernel", protocol.backtest_kernel, {"self_built"})
    _validate_text(add, "asset_scope", protocol.asset_scope)
    _validate_text(add, "default_universe", protocol.default_universe)
    _validate_text(add, "benchmark.code", protocol.benchmark.code)
    _validate_text(add, "benchmark.risk_free_code", protocol.benchmark.risk_free_code)
    if not is_tbd(protocol.benchmark.total_return) and not isinstance(
        protocol.benchmark.total_return, bool
    ):
        add("benchmark.total_return", "必须是 bool")
    _validate_choice(
        add,
        "capital_policy.initial_capital_source",
        protocol.capital_policy.initial_capital_source,
        {"per_run_explicit"},
    )
    if protocol.capital_policy.capacity_sweep_required is not True:
        add("capital_policy.capacity_sweep_required", "容量研究要求该值为 true")
    _validate_fraction(add, "gross_exposure_cap", protocol.gross_exposure_cap)
    _validate_fraction(add, "single_name_weight_cap", protocol.single_name_weight_cap)
    _validate_fraction(
        add, "turnover_cap.daily_max", protocol.turnover_cap.daily_max, allow_zero=True
    )
    _validate_positive(
        add, "turnover_cap.annual_max", protocol.turnover_cap.annual_max, allow_zero=True
    )
    _validate_positive(
        add,
        "liquidity_floor.min_avg_daily_amount",
        protocol.liquidity_floor.min_avg_daily_amount,
    )
    _validate_fraction(
        add,
        "liquidity_floor.max_participation_rate",
        protocol.liquidity_floor.max_participation_rate,
    )
    _validate_choice(
        add,
        "web_deployment_scope",
        protocol.web_deployment_scope,
        {"local_only"},
    )

    if not isinstance(protocol.tushare_credit_limit, Integral) or isinstance(
        protocol.tushare_credit_limit, bool
    ):
        add("tushare_credit_limit", "必须是整数")
    elif not 0 < int(protocol.tushare_credit_limit) <= 2100:
        add("tushare_credit_limit", "必须在 1..2100")
    for path, value in (
        ("no_short", protocol.no_short),
        ("no_leverage", protocol.no_leverage),
        ("ai_locked_oos_blocked", protocol.ai_locked_oos_blocked),
        ("shadow_no_real_orders", protocol.shadow_no_real_orders),
    ):
        if value is not True:
            add(path, "项目边界要求该值为 true")

    _validate_dates(add, protocol)
    _validate_costs(add, protocol)
    _validate_execution(add, protocol)
    _validate_positive_int(add, "trial_budget.max_candidates", protocol.trial_budget.max_candidates)
    _validate_positive_int(
        add,
        "trial_budget.max_wallclock_seconds",
        protocol.trial_budget.max_wallclock_seconds,
    )
    _validate_positive_int(
        add, "trial_budget.max_family_size", protocol.trial_budget.max_family_size
    )
    _validate_promotion_gate(add, protocol)
    _validate_human_approval(add, protocol)
    return issues


def assert_valid_protocol(protocol: ResearchProtocol) -> None:
    """Reject a structurally invalid protocol while permitting explicit TBD fields."""
    issues = validate_protocol(protocol)
    if issues:
        raise ProtocolValidationError(issues)


def assert_research_ready(protocol: ResearchProtocol) -> None:
    """Fail closed unless all M0 decisions are acknowledged and the record is sealed.

    ``author`` is provenance metadata, not an authentication or approval
    signature. Runtime promotion remains independently gated.
    """
    issues = validate_protocol(
        protocol,
        require_decided=True,
        require_sealed=True,
        require_author=True,
    )
    if issues:
        raise ProtocolValidationError(issues)


def _validate_text(add, path: str, value: Any) -> None:
    if is_tbd(value):
        return
    if not isinstance(value, str) or not value.strip():
        add(path, "必须是非空字符串")


def _validate_choice(add, path: str, value: Any, choices: set[str]) -> None:
    if is_tbd(value):
        return
    if not isinstance(value, str) or value not in choices:
        add(path, f"必须是 {sorted(choices)} 之一")


def _validate_positive(add, path: str, value: Any, *, allow_zero: bool = False) -> None:
    if is_tbd(value):
        return
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        add(path, "必须是有限数")
        return
    if float(value) < 0 or (not allow_zero and float(value) == 0):
        add(path, "必须为正数" if not allow_zero else "不得为负数")


def _validate_fraction(add, path: str, value: Any, *, allow_zero: bool = False) -> None:
    if is_tbd(value):
        return
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        add(path, "必须是有限数")
        return
    lower_ok = float(value) >= 0 if allow_zero else float(value) > 0
    if not lower_ok or float(value) > 1:
        add(path, "必须在 [0, 1]" if allow_zero else "必须在 (0, 1]")


def _validate_positive_int(add, path: str, value: Any) -> None:
    if is_tbd(value):
        return
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) <= 0:
        add(path, "必须是正整数")


def _validate_created_at(add, value: Any) -> None:
    if not isinstance(value, str) or not value:
        add("created_at", "已封存协议必须有带时区时间")
        return
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        add("created_at", "必须是 ISO-8601 时间")
        return
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        add("created_at", "必须包含时区")


def _validate_dates(add, protocol: ResearchProtocol) -> None:
    window = protocol.locked_oos_window
    values: dict[str, date] = {}
    for field in (
        "train_start",
        "train_end",
        "valid_end",
        "locked_oos_start",
        "locked_oos_end",
    ):
        raw = getattr(window, field)
        if is_tbd(raw):
            continue
        try:
            values[field] = date.fromisoformat(raw)
        except (TypeError, ValueError):
            add(f"locked_oos_window.{field}", "必须是 YYYY-MM-DD")
    order = ("train_start", "train_end", "valid_end", "locked_oos_start", "locked_oos_end")
    if all(name in values for name in order):
        ordered = [values[name] for name in order]
        if not all(left < right for left, right in pairwise(ordered)):
            add(
                "locked_oos_window",
                "必须满足 train_start < train_end < valid_end < locked_oos_start < locked_oos_end",
            )
    _validate_positive_int(add, "locked_oos_window.min_effective_n", window.min_effective_n)


def _validate_costs(add, protocol: ResearchProtocol) -> None:
    cost = protocol.cost
    for field in (
        "commission_bps",
        "commission_min",
        "stamp_tax_bps",
        "transfer_fee_bps",
        "slippage_bps",
    ):
        _validate_positive(add, f"cost.{field}", getattr(cost, field), allow_zero=True)
    _validate_positive(add, "cost.stress_multiplier", cost.stress_multiplier)
    if not is_tbd(cost.impact_enabled) and not isinstance(cost.impact_enabled, bool):
        add("cost.impact_enabled", "必须是 bool")


def _validate_execution(add, protocol: ResearchProtocol) -> None:
    execution = protocol.execution
    _validate_choice(
        add,
        "execution.signal_decision_time",
        execution.signal_decision_time,
        {"close", "open_next"},
    )
    _validate_choice(
        add,
        "execution.execution_time",
        execution.execution_time,
        {"close", "open_next", "vwap_next"},
    )
    _validate_choice(
        add,
        "execution.strategy_timing_source",
        execution.strategy_timing_source,
        {"strategy_artifact"},
    )
    if execution.signal_decision_time == "close" and execution.execution_time == "close":
        add("execution", "收盘信号不得在同一收盘价成交")


def _validate_promotion_gate(add, protocol: ResearchProtocol) -> None:
    gate = protocol.promotion_gate
    _validate_fraction(
        add, "promotion_gate.min_wf_robustness", gate.min_wf_robustness, allow_zero=True
    )
    _validate_finite(add, "promotion_gate.min_cpcv_ci_low", gate.min_cpcv_ci_low)
    _validate_fraction(
        add,
        "promotion_gate.max_holm_p_adjusted",
        gate.max_holm_p_adjusted,
        allow_zero=True,
    )
    _validate_fraction(
        add, "promotion_gate.min_param_plateau", gate.min_param_plateau, allow_zero=True
    )
    _validate_positive_int(
        add,
        "promotion_gate.min_locked_oos_effective_n",
        gate.min_locked_oos_effective_n,
    )
    _validate_fraction(
        add,
        "promotion_gate.significance_alpha",
        gate.significance_alpha,
    )
    _validate_fraction(
        add,
        "promotion_gate.min_statistical_power",
        gate.min_statistical_power,
    )


def _validate_human_approval(add, protocol: ResearchProtocol) -> None:
    approval = protocol.human_approval
    for field in ("freeze_requires_signature", "export_requires_signature"):
        if getattr(approval, field) is not True:
            add(f"human_approval.{field}", "项目边界要求该值为 true")
    if approval.internal_forward_observation_required is not False:
        add(
            "human_approval.internal_forward_observation_required",
            "前向观察已改为可选诊断，不得作为 QuantFactory 导出门禁",
        )
    if approval.external_fidelity_validation_required is not False:
        add(
            "human_approval.external_fidelity_validation_required",
            "实盘/外部忠实度验证不属于 QuantFactory 项目门禁",
        )


def _validate_finite(add, path: str, value: Any) -> None:
    if is_tbd(value):
        return
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        add(path, "必须是有限数")
