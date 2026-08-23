"""Independent reconstruction of a sealed backtest evidence result."""

from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.costs import CostConfig
from src.backtest.runner import (
    CorporateActionRecord,
    OrderRecord,
    TradeRecord,
    canonicalize_backtest_ledger_value,
    hash_backtest_ledger_payload,
)
from src.backtest.settlement import A_SHARE_EQUITY_T1_MODEL_ID
from src.evaluation.evidence import (
    EvidenceIntegrityError,
    read_verified_evidence_artifact,
    verify_evidence_bundle,
)
from src.evaluation.metrics import compute_metrics


class EvidenceReconstructionError(EvidenceIntegrityError):
    """Evidence bytes are intact but do not reconstruct their claimed result."""


@dataclass(frozen=True, slots=True)
class BacktestEvidenceReconstruction:
    """Independent accounting, metric, and ledger reconstruction result."""

    evidence_manifest_hash: str
    evidence_replay_hash: str
    ledger_hash: str
    session_count: int
    trade_count: int
    order_count: int
    accounting_max_abs_residual: float
    metrics: dict[str, float | None]
    reconstruction_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.backtest-reconstruction.v1",
            "status": "RECONSTRUCTED",
            "evidence_manifest_hash": self.evidence_manifest_hash,
            "evidence_replay_hash": self.evidence_replay_hash,
            "ledger_hash": self.ledger_hash,
            "session_count": self.session_count,
            "trade_count": self.trade_count,
            "order_count": self.order_count,
            "accounting_max_abs_residual": self.accounting_max_abs_residual,
            "metrics": dict(self.metrics),
            "reconstruction_hash": self.reconstruction_hash,
        }


def _reject_constant(value: str) -> None:
    raise EvidenceReconstructionError(f"summary JSON 禁止非有限常量: {value}")


def _reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceReconstructionError(f"summary JSON 重复键: {key}")
        result[key] = value
    return result


def _strict_json(payload: bytes, *, label: str) -> dict[str, object]:
    try:
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_reject_duplicates,
            parse_constant=_reject_constant,
        )
    except EvidenceReconstructionError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvidenceReconstructionError(f"{label} 不是严格 JSON") from exc
    if not isinstance(value, dict):
        raise EvidenceReconstructionError(f"{label} 根必须是 object")
    return value


def _artifact_names(bundle) -> set[str]:
    return {item.relative_path for item in bundle.artifacts}


def _read_csv(bundle, name: str, columns: tuple[str, ...]) -> pd.DataFrame:
    if name not in _artifact_names(bundle):
        return pd.DataFrame(columns=columns)
    payload = read_verified_evidence_artifact(bundle, name)
    try:
        frame = pd.read_csv(io.BytesIO(payload), keep_default_na=False)
    except Exception as exc:
        raise EvidenceReconstructionError(f"无法解析 {name}") from exc
    if tuple(frame.columns) != columns:
        raise EvidenceReconstructionError(f"{name} schema 必须精确为 {list(columns)}")
    return frame


def _finite_float(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise EvidenceReconstructionError(f"{label} 必须是有限数")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise EvidenceReconstructionError(f"{label} 必须是有限数") from exc
    if not math.isfinite(result):
        raise EvidenceReconstructionError(f"{label} 必须是有限数")
    return result


def _finite_or_nan(value: object, label: str) -> float:
    """Round-trip optional market observations written as blank CSV cells."""
    if value == "":
        return float("nan")
    return _finite_float(value, label)


def _finite_number(value: object, label: str) -> int | float:
    """Preserve JSON integer identity because it is part of the ledger hash."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceReconstructionError(f"{label} 必须是有限数")
    if not math.isfinite(float(value)):
        raise EvidenceReconstructionError(f"{label} 必须是有限数")
    return value


def _integer(value: object, label: str, *, nonnegative: bool = True) -> int:
    number = _finite_float(value, label)
    if not number.is_integer() or (nonnegative and number < 0):
        raise EvidenceReconstructionError(f"{label} 必须是非负整数")
    return int(number)


def _timestamp(value: object, label: str) -> pd.Timestamp:
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise EvidenceReconstructionError(f"{label} 日期无效") from exc
    if pd.isna(result) or result.tzinfo is not None:
        raise EvidenceReconstructionError(f"{label} 日期无效或带时区")
    return result


def _ieee_equal(left: float, right: float) -> bool:
    scale = max(abs(left), abs(right), 1.0)
    return abs(left - right) <= 16.0 * math.ulp(scale)


def _ledger_semantic_equal(left: object, right: object) -> bool:
    """Compare exported ledger sections with only IEEE serialization allowance."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return (
            math.isfinite(float(left))
            and math.isfinite(float(right))
            and _ieee_equal(float(left), float(right))
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(
            _ledger_semantic_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _ledger_semantic_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return type(left) is type(right) and left == right


def _require_equal(actual: float, claimed: object, label: str) -> None:
    expected = _finite_float(claimed, label)
    if not _ieee_equal(actual, expected):
        raise EvidenceReconstructionError(
            f"{label} 重建不一致: reconstructed={actual}, claimed={expected}"
        )


_TRADE_COLUMNS = (
    "date",
    "code",
    "side",
    "shares",
    "price",
    "amount",
    "commission",
    "stamp_tax",
    "transfer_fee",
    "total_cost",
    "reason",
    "impact_cost",
)
_ORDER_COLUMNS = (
    "date",
    "code",
    "side",
    "desired_shares",
    "dealt_shares",
    "price",
    "status",
    "reason",
    "submitted_date",
)
_ACTION_COLUMNS = (
    "date",
    "code",
    "shares",
    "previous_factor",
    "current_factor",
    "cash_adjustment",
    "mode",
    "previous_close",
    "current_pre_close",
    "derivation",
    "receivable_adjustment",
    "action_id",
    "event_type",
    "source_hash",
    "stock_receivable_adjustment",
    "stock_delivery_adjustment",
)


def _trades(bundle) -> list[TradeRecord]:
    frame = _read_csv(bundle, "trades.csv", _TRADE_COLUMNS)
    result: list[TradeRecord] = []
    for index, row in frame.iterrows():
        prefix = f"trades[{index}]"
        side = str(row["side"])
        if side not in {"buy", "sell"}:
            raise EvidenceReconstructionError(f"{prefix}.side 无效")
        shares = _integer(row["shares"], f"{prefix}.shares")
        price = _finite_float(row["price"], f"{prefix}.price")
        amount = _finite_float(row["amount"], f"{prefix}.amount")
        commission = _finite_float(row["commission"], f"{prefix}.commission")
        stamp_tax = _finite_float(row["stamp_tax"], f"{prefix}.stamp_tax")
        transfer_fee = _finite_float(row["transfer_fee"], f"{prefix}.transfer_fee")
        impact_cost = _finite_float(row["impact_cost"], f"{prefix}.impact_cost")
        total_cost = _finite_float(row["total_cost"], f"{prefix}.total_cost")
        if not _ieee_equal(amount, price * shares):
            raise EvidenceReconstructionError(f"{prefix}.amount != price * shares")
        if not _ieee_equal(
            total_cost,
            math.fsum((commission, stamp_tax, transfer_fee, impact_cost)),
        ):
            raise EvidenceReconstructionError(f"{prefix}.total_cost 与费用分项不一致")
        result.append(
            TradeRecord(
                date=_timestamp(row["date"], f"{prefix}.date"),
                code=str(row["code"]),
                side=side,
                shares=shares,
                price=price,
                amount=amount,
                commission=commission,
                stamp_tax=stamp_tax,
                transfer_fee=transfer_fee,
                total_cost=total_cost,
                reason=str(row["reason"]),
                impact_cost=impact_cost,
            )
        )
    return result


def _orders(bundle) -> list[OrderRecord]:
    frame = _read_csv(bundle, "orders.csv", _ORDER_COLUMNS)
    result: list[OrderRecord] = []
    for index, row in frame.iterrows():
        prefix = f"orders[{index}]"
        side = str(row["side"])
        status = str(row["status"])
        if side not in {"buy", "sell"} or status not in {"filled", "partial", "rejected"}:
            raise EvidenceReconstructionError(f"{prefix}.side/status 无效")
        submitted = str(row["submitted_date"])
        result.append(
            OrderRecord(
                date=_timestamp(row["date"], f"{prefix}.date"),
                code=str(row["code"]),
                side=side,
                desired_shares=_integer(row["desired_shares"], f"{prefix}.desired_shares"),
                dealt_shares=_integer(row["dealt_shares"], f"{prefix}.dealt_shares"),
                price=_finite_float(row["price"], f"{prefix}.price"),
                status=status,
                reason=str(row["reason"]),
                submitted_date=(
                    _timestamp(submitted, f"{prefix}.submitted_date") if submitted else None
                ),
            )
        )
    return result


def _actions(bundle) -> list[CorporateActionRecord]:
    frame = _read_csv(bundle, "corporate_actions.csv", _ACTION_COLUMNS)
    result: list[CorporateActionRecord] = []
    for index, row in frame.iterrows():
        prefix = f"corporate_actions[{index}]"
        result.append(
            CorporateActionRecord(
                date=_timestamp(row["date"], f"{prefix}.date"),
                code=str(row["code"]),
                shares=_finite_float(row["shares"], f"{prefix}.shares"),
                previous_factor=_finite_or_nan(row["previous_factor"], f"{prefix}.previous_factor"),
                current_factor=_finite_or_nan(row["current_factor"], f"{prefix}.current_factor"),
                cash_adjustment=_finite_float(row["cash_adjustment"], f"{prefix}.cash_adjustment"),
                mode=str(row["mode"]),
                previous_close=_finite_or_nan(row["previous_close"], f"{prefix}.previous_close"),
                current_pre_close=_finite_or_nan(
                    row["current_pre_close"], f"{prefix}.current_pre_close"
                ),
                derivation=str(row["derivation"]),
                receivable_adjustment=_finite_float(
                    row["receivable_adjustment"], f"{prefix}.receivable_adjustment"
                ),
                action_id=str(row["action_id"]),
                event_type=str(row["event_type"]),
                source_hash=str(row["source_hash"]),
                stock_receivable_adjustment=_finite_float(
                    row["stock_receivable_adjustment"],
                    f"{prefix}.stock_receivable_adjustment",
                ),
                stock_delivery_adjustment=_finite_float(
                    row["stock_delivery_adjustment"],
                    f"{prefix}.stock_delivery_adjustment",
                ),
            )
        )
    return result


def _holdings(bundle) -> list[dict[str, object]]:
    name = "holdings.csv"
    if name not in _artifact_names(bundle):
        return []
    payload = read_verified_evidence_artifact(bundle, name)
    try:
        frame = pd.read_csv(io.BytesIO(payload), keep_default_na=False)
    except Exception as exc:
        raise EvidenceReconstructionError("无法解析 holdings.csv") from exc
    required = {"date", "cash", "corporate_action_receivable", "nav"}
    if not required.issubset(frame.columns):
        raise EvidenceReconstructionError("holdings.csv 缺少账户字段")
    optional_account_fields = {"corporate_action_stock_receivable_value"}
    extras = set(frame.columns) - required - optional_account_fields
    codes = {column[len("shares_") :] for column in extras if column.startswith("shares_")}
    legacy_extras = {f"{prefix}_{code}" for code in codes for prefix in ("shares", "value")}
    settlement_extras = {
        f"{prefix}_{code}" for code in codes for prefix in ("shares", "value", "sellable", "frozen")
    }
    if extras == legacy_extras:
        has_settlement = False
    elif extras == settlement_extras:
        has_settlement = True
    else:
        raise EvidenceReconstructionError(
            "holdings.csv shares/value 与 sellable/frozen 字段结构无效"
        )
    result: list[dict[str, object]] = []
    for index, row in frame.iterrows():
        prefix = f"holdings[{index}]"
        item: dict[str, object] = {
            "date": _timestamp(row["date"], f"{prefix}.date"),
            "cash": _finite_float(row["cash"], f"{prefix}.cash"),
            "corporate_action_receivable": _finite_float(
                row["corporate_action_receivable"],
                f"{prefix}.corporate_action_receivable",
            ),
            "nav": _finite_float(row["nav"], f"{prefix}.nav"),
        }
        if "corporate_action_stock_receivable_value" in frame.columns:
            item["corporate_action_stock_receivable_value"] = _finite_float(
                row["corporate_action_stock_receivable_value"],
                f"{prefix}.corporate_action_stock_receivable_value",
            )
        for code in sorted(codes):
            raw_shares = row[f"shares_{code}"]
            raw_value = row[f"value_{code}"]
            if raw_shares == "" and raw_value == "":
                continue
            if raw_shares == "" or raw_value == "":
                raise EvidenceReconstructionError(f"{prefix}.{code} shares/value 不完整")
            shares_value = _finite_float(raw_shares, f"{prefix}.shares_{code}")
            value = _finite_float(raw_value, f"{prefix}.value_{code}")
            if shares_value <= 0 or value < 0:
                raise EvidenceReconstructionError(f"{prefix}.{code} shares/value 越界")
            shares: int | float = int(shares_value) if shares_value.is_integer() else shares_value
            item[f"shares_{code}"] = shares
            item[f"value_{code}"] = value
            if has_settlement:
                raw_sellable = row[f"sellable_{code}"]
                raw_frozen = row[f"frozen_{code}"]
                if raw_sellable == "" or raw_frozen == "":
                    raise EvidenceReconstructionError(f"{prefix}.{code} sellable/frozen 不完整")
                sellable = _finite_float(raw_sellable, f"{prefix}.sellable_{code}")
                frozen = _finite_float(raw_frozen, f"{prefix}.frozen_{code}")
                if sellable < 0 or frozen < 0:
                    raise EvidenceReconstructionError(f"{prefix}.{code} sellable/frozen 越界")
                item[f"sellable_{code}"] = sellable
                item[f"frozen_{code}"] = frozen
        result.append(item)
    return result


def _daily(bundle) -> pd.DataFrame:
    payload = read_verified_evidence_artifact(bundle, "daily.parquet")
    try:
        frame = pd.read_parquet(io.BytesIO(payload))
    except Exception as exc:
        raise EvidenceReconstructionError("无法解析 daily.parquet") from exc
    required = {
        "cash",
        "nav",
        "position_value",
        "other_assets",
        "liabilities",
        "accounting_expected_nav",
        "accounting_residual",
        "accounting_tolerance",
        "accounting_invariant_passed",
        "corporate_action_receivable",
    }
    if not required.issubset(frame.columns):
        raise EvidenceReconstructionError(
            "daily.parquet 缺少账户恒等式字段: " + ", ".join(sorted(required - set(frame.columns)))
        )
    dates = pd.DatetimeIndex(pd.to_datetime(frame.index, errors="raise"))
    if dates.tz is not None or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise EvidenceReconstructionError("daily.parquet 日期必须无时区、唯一且递增")
    if dates.normalize().equals(dates) is False:
        raise EvidenceReconstructionError("daily.parquet 日期必须是日频零点")
    frame = frame.copy()
    frame.index = dates
    frame.index.name = "date"
    numeric = required - {"accounting_invariant_passed"}
    for column in numeric:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise EvidenceReconstructionError(f"daily.{column} 含非有限值")
        frame[column] = values
    if (frame["nav"] <= 0).any():
        raise EvidenceReconstructionError("daily.nav 必须为正")
    if (
        not frame["accounting_invariant_passed"]
        .map(lambda value: isinstance(value, (bool, np.bool_)))
        .all()
    ):
        raise EvidenceReconstructionError("daily.accounting_invariant_passed 必须是 bool")
    settlement_columns = {
        "total_position_shares",
        "sellable_shares",
        "frozen_shares",
        "settlement_invariant_passed",
    }
    present_settlement = settlement_columns & set(frame.columns)
    if present_settlement and present_settlement != settlement_columns:
        raise EvidenceReconstructionError("daily.parquet T+1 结算字段不完整")
    if present_settlement:
        for column in settlement_columns - {"settlement_invariant_passed"}:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 0).any():
                raise EvidenceReconstructionError(f"daily.{column} 含非法股数")
            frame[column] = values
        if (
            not frame["settlement_invariant_passed"]
            .map(lambda value: isinstance(value, (bool, np.bool_)))
            .all()
        ):
            raise EvidenceReconstructionError("daily.settlement_invariant_passed 必须是 bool")
    return frame


def _verify_accounting(daily: pd.DataFrame) -> float:
    max_abs = 0.0
    for timestamp, row in daily.iterrows():
        expected = math.fsum(
            (
                float(row["cash"]),
                float(row["position_value"]),
                float(row["corporate_action_receivable"]),
                float(row["other_assets"]),
                -float(row["liabilities"]),
            )
        )
        nav = float(row["nav"])
        residual = nav - expected
        tolerance = 16.0 * math.ulp(max(abs(nav), abs(expected), 1.0))
        if not _ieee_equal(expected, float(row["accounting_expected_nav"])):
            raise EvidenceReconstructionError(f"{timestamp.date()} accounting_expected_nav 不一致")
        if not _ieee_equal(residual, float(row["accounting_residual"])):
            raise EvidenceReconstructionError(f"{timestamp.date()} accounting_residual 不一致")
        if tolerance != float(row["accounting_tolerance"]):
            raise EvidenceReconstructionError(f"{timestamp.date()} accounting_tolerance 不一致")
        passed = math.isfinite(residual) and abs(residual) <= tolerance
        if bool(row["accounting_invariant_passed"]) is not passed or not passed:
            raise EvidenceReconstructionError(f"{timestamp.date()} 账户恒等式失败")
        max_abs = max(max_abs, abs(residual))
    return max_abs


def _verify_holdings(daily: pd.DataFrame, holdings: list[dict[str, object]]) -> None:
    if len(holdings) != len(daily):
        raise EvidenceReconstructionError("holdings 行数必须与 daily 一致")
    for (timestamp, daily_row), holding in zip(daily.iterrows(), holdings, strict=True):
        if holding["date"] != timestamp:
            raise EvidenceReconstructionError("holdings 日期必须与 daily 一致")
        _require_equal(float(daily_row["cash"]), holding["cash"], "holdings.cash")
        _require_equal(float(daily_row["nav"]), holding["nav"], "holdings.nav")
        _require_equal(
            float(daily_row["corporate_action_receivable"]),
            holding["corporate_action_receivable"],
            "holdings.corporate_action_receivable",
        )
        holding_stock_receivable_value = float(
            holding.get("corporate_action_stock_receivable_value", 0.0)
        )
        _require_equal(
            float(daily_row["other_assets"]),
            holding_stock_receivable_value,
            "holdings.corporate_action_stock_receivable_value",
        )
        position_value = math.fsum(
            float(value)
            for key, value in holding.items()
            if isinstance(key, str) and key.startswith("value_")
        )
        _require_equal(
            float(daily_row["position_value"]),
            position_value,
            "holdings.position_value",
        )
        has_settlement = "settlement_invariant_passed" in daily.columns
        settlement_keys = [
            key
            for key in holding
            if isinstance(key, str) and key.startswith(("sellable_", "frozen_"))
        ]
        total_shares = math.fsum(
            float(value)
            for key, value in holding.items()
            if isinstance(key, str) and key.startswith("shares_")
        )
        if not has_settlement and settlement_keys:
            raise EvidenceReconstructionError("daily/holdings T+1 结算证据不一致")
        if not has_settlement:
            continue
        if total_shares > 0 and not settlement_keys:
            raise EvidenceReconstructionError("holdings 缺少持仓 T+1 结算证据")
        sellable_shares = math.fsum(
            float(value)
            for key, value in holding.items()
            if isinstance(key, str) and key.startswith("sellable_")
        )
        frozen_shares = math.fsum(
            float(value)
            for key, value in holding.items()
            if isinstance(key, str) and key.startswith("frozen_")
        )
        _require_equal(
            total_shares,
            float(daily_row["total_position_shares"]),
            "daily.total_position_shares",
        )
        _require_equal(
            sellable_shares,
            float(daily_row["sellable_shares"]),
            "daily.sellable_shares",
        )
        _require_equal(
            frozen_shares,
            float(daily_row["frozen_shares"]),
            "daily.frozen_shares",
        )
        if not _ieee_equal(total_shares, sellable_shares + frozen_shares):
            raise EvidenceReconstructionError("T+1 结算恒等式失败")
        if bool(daily_row["settlement_invariant_passed"]) is not True:
            raise EvidenceReconstructionError("daily.settlement_invariant_passed 必须为 true")


def reconstruct_backtest_evidence(root: str | Path) -> BacktestEvidenceReconstruction:
    """Recompute a sealed backtest's accounting, metrics, fees, counts, and ledger hash."""
    bundle = verify_evidence_bundle(Path(root))
    names = _artifact_names(bundle)
    required = {"daily.parquet", "holdings.csv", "ledger.json", "summary.json"}
    if not required.issubset(names):
        raise EvidenceReconstructionError(
            "backtest evidence 缺少重建产物: " + ", ".join(sorted(required - names))
        )
    summary = _strict_json(
        read_verified_evidence_artifact(bundle, "summary.json"),
        label="summary.json",
    )
    ledger_payload = _strict_json(
        read_verified_evidence_artifact(bundle, "ledger.json"),
        label="ledger.json",
    )
    daily = _daily(bundle)
    holdings = _holdings(bundle)
    trades = _trades(bundle)
    orders = _orders(bundle)
    actions = _actions(bundle)
    _verify_holdings(daily, holdings)
    max_abs_residual = _verify_accounting(daily)

    run_config = summary.get("run_config")
    if not isinstance(run_config, dict):
        raise EvidenceReconstructionError("summary.run_config 缺失")
    raw_cost = run_config.get("cost_config")
    if not isinstance(raw_cost, dict):
        raise EvidenceReconstructionError("summary.run_config.cost_config 缺失")
    try:
        cost_config = CostConfig(**raw_cost)
    except (TypeError, ValueError) as exc:
        raise EvidenceReconstructionError("summary cost_config 无法重建") from exc
    start_date = _timestamp(summary.get("start_date"), "summary.start_date")
    end_date = _timestamp(summary.get("end_date"), "summary.end_date")
    if start_date != daily.index[0] or end_date != daily.index[-1]:
        raise EvidenceReconstructionError("summary 起止日与 daily 不一致")
    init_cash = _finite_number(summary.get("init_cash"), "summary.init_cash")
    if isinstance(init_cash, int):
        first_trade_date = min((item.date for item in trades), default=None)
        for holding in holdings:
            holding_date = holding["date"]
            if first_trade_date is not None and holding_date >= first_trade_date:
                continue
            if _ieee_equal(float(holding["cash"]), float(init_cash)):
                # ``self.cash`` retains the caller's integer identity until the
                # first arithmetic mutation; CSV necessarily widened the column.
                holding["cash"] = init_cash
    corporate_action_mode = str(summary.get("corporate_action_mode", ""))
    normalized_action_mode = (
        "factor_receivable" if corporate_action_mode == "factor_cash" else corporate_action_mode
    )
    if normalized_action_mode not in {"factor_receivable", "explicit", "strict", "none"}:
        raise EvidenceReconstructionError("summary.corporate_action_mode 无效")
    signal_price = str(summary.get("signal_price", ""))
    if signal_price not in {"adjusted", "raw"}:
        raise EvidenceReconstructionError("summary.signal_price 无效")

    expected_ledger_keys_v1 = {
        "schema_version",
        "init_cash",
        "start_date",
        "end_date",
        "cost_config",
        "corporate_action_mode",
        "use_adjusted_signal_prices",
        "daily",
        "holdings",
        "trades",
        "orders",
        "corporate_actions",
    }
    expected_ledger_keys_v2 = expected_ledger_keys_v1 | {"settlement_model"}
    expected_ledger_keys_v3 = expected_ledger_keys_v2 | {"corporate_action_schedule_hash"}
    schema_version = ledger_payload.get("schema_version")
    if schema_version == 1 and set(ledger_payload) == expected_ledger_keys_v1:
        settlement_model = None
    elif (
        schema_version == 2
        and set(ledger_payload) == expected_ledger_keys_v2
        and ledger_payload.get("settlement_model") == A_SHARE_EQUITY_T1_MODEL_ID
    ) or (
        schema_version == 3
        and set(ledger_payload) == expected_ledger_keys_v3
        and ledger_payload.get("settlement_model") == A_SHARE_EQUITY_T1_MODEL_ID
        and normalized_action_mode == "explicit"
        and isinstance(ledger_payload.get("corporate_action_schedule_hash"), str)
        and len(ledger_payload["corporate_action_schedule_hash"]) == 64
    ):
        settlement_model = A_SHARE_EQUITY_T1_MODEL_ID
    else:
        raise EvidenceReconstructionError("ledger.json schema 无效")
    if settlement_model is not None and "settlement_invariant_passed" not in daily.columns:
        raise EvidenceReconstructionError("ledger v2 缺少 T+1 结算日证据")
    if settlement_model is not None:
        if summary.get("settlement_model") != settlement_model:
            raise EvidenceReconstructionError("summary.settlement_model 与 ledger 不一致")
        if summary.get("settlement_invariant_passed") is not True:
            raise EvidenceReconstructionError("summary.settlement_invariant_passed 必须为 true")
    if schema_version == 3 and summary.get("corporate_action_schedule_hash") != ledger_payload.get(
        "corporate_action_schedule_hash"
    ):
        raise EvidenceReconstructionError("公司行动日程哈希与 summary 不一致")
    expected_sections = {
        "init_cash": init_cash,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "cost_config": asdict(cost_config),
        "corporate_action_mode": normalized_action_mode,
        "use_adjusted_signal_prices": signal_price == "adjusted",
        "daily": canonicalize_backtest_ledger_value(daily.reset_index().to_dict("records")),
        "holdings": canonicalize_backtest_ledger_value(holdings),
        "trades": canonicalize_backtest_ledger_value([asdict(item) for item in trades]),
        "orders": canonicalize_backtest_ledger_value([asdict(item) for item in orders]),
        "corporate_actions": canonicalize_backtest_ledger_value([asdict(item) for item in actions]),
    }
    if settlement_model is not None:
        expected_sections["settlement_model"] = settlement_model
    if schema_version == 3:
        expected_sections["corporate_action_schedule_hash"] = ledger_payload[
            "corporate_action_schedule_hash"
        ]
    for name, expected in expected_sections.items():
        if not _ledger_semantic_equal(ledger_payload.get(name), expected):
            raise EvidenceReconstructionError(f"ledger.json {name} 与独立产物不一致")
    ledger_hash = hash_backtest_ledger_payload(ledger_payload)
    if ledger_hash != summary.get("ledger_hash"):
        raise EvidenceReconstructionError("ledger_hash 重建不一致")

    metrics_report = compute_metrics(daily["nav"], trades=trades)
    selected_metric_names = (
        "total_return",
        "annual_return",
        "max_drawdown",
        "sharpe",
    )
    metrics: dict[str, float | None] = {}
    raw_metrics = metrics_report.to_dict()
    for name in selected_metric_names:
        actual = float(raw_metrics[name])
        claimed = summary.get(name)
        if math.isfinite(actual):
            _require_equal(actual, claimed, f"summary.{name}")
            metrics[name] = actual
        else:
            if claimed is not None:
                raise EvidenceReconstructionError(f"summary.{name} 应为未定义")
            metrics[name] = None
    _require_equal(float(daily["nav"].iloc[-1]), summary.get("final_value"), "summary.final_value")
    _require_equal(
        sum(item.commission for item in trades),
        summary.get("total_commission"),
        "summary.total_commission",
    )
    _require_equal(
        sum(item.stamp_tax for item in trades),
        summary.get("total_stamp_tax"),
        "summary.total_stamp_tax",
    )
    _require_equal(
        sum(item.transfer_fee for item in trades),
        summary.get("total_transfer_fee"),
        "summary.total_transfer_fee",
    )
    _require_equal(
        sum(item.impact_cost for item in trades),
        summary.get("total_impact_cost"),
        "summary.total_impact_cost",
    )
    _require_equal(
        sum(item.cash_adjustment for item in actions),
        summary.get("total_corporate_action_cash"),
        "summary.total_corporate_action_cash",
    )
    _require_equal(
        sum(item.receivable_adjustment for item in actions),
        summary.get("total_corporate_action_receivable"),
        "summary.total_corporate_action_receivable",
    )
    integer_claims = {
        "n_days": len(daily),
        "n_trades": len(trades),
        "n_buy": sum(item.side == "buy" for item in trades),
        "n_sell": sum(item.side == "sell" for item in trades),
    }
    for name, actual in integer_claims.items():
        if _integer(summary.get(name), f"summary.{name}") != actual:
            raise EvidenceReconstructionError(f"summary.{name} 重建不一致")
    if summary.get("accounting_invariant_passed") is not True:
        raise EvidenceReconstructionError("summary.accounting_invariant_passed 必须为 true")
    _require_equal(
        max_abs_residual,
        summary.get("max_abs_accounting_residual"),
        "summary.max_abs_accounting_residual",
    )
    manifest_metrics = bundle.manifest.get("metrics")
    if not isinstance(manifest_metrics, dict):
        raise EvidenceReconstructionError("evidence manifest metrics 缺失")
    for name in ("init_cash", "final_value", *selected_metric_names):
        entry = manifest_metrics.get(name)
        if not isinstance(entry, dict) or set(entry) != {"status", "value"}:
            raise EvidenceReconstructionError(f"evidence metric {name} 结构无效")
        claimed = summary.get(name)
        if claimed is None:
            if entry != {"status": "UNDEFINED", "value": None}:
                raise EvidenceReconstructionError(f"evidence metric {name} 未定义状态不一致")
        else:
            if entry.get("status") != "DEFINED":
                raise EvidenceReconstructionError(f"evidence metric {name} 定义状态不一致")
            _require_equal(float(claimed), entry.get("value"), f"evidence metric {name}")

    body = {
        "schema_version": "quantfactory.backtest-reconstruction.v1",
        "evidence_manifest_hash": bundle.manifest_hash,
        "evidence_replay_hash": bundle.replay_hash,
        "ledger_hash": ledger_hash,
        "session_count": len(daily),
        "trade_count": len(trades),
        "order_count": len(orders),
        "accounting_max_abs_residual": max_abs_residual,
        "metrics": metrics,
    }
    reconstruction_hash = hashlib.sha256(
        json.dumps(
            body,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return BacktestEvidenceReconstruction(
        evidence_manifest_hash=bundle.manifest_hash,
        evidence_replay_hash=bundle.replay_hash,
        ledger_hash=ledger_hash,
        session_count=len(daily),
        trade_count=len(trades),
        order_count=len(orders),
        accounting_max_abs_residual=max_abs_residual,
        metrics=metrics,
        reconstruction_hash=reconstruction_hash,
    )


__all__ = [
    "BacktestEvidenceReconstruction",
    "EvidenceReconstructionError",
    "reconstruct_backtest_evidence",
]
