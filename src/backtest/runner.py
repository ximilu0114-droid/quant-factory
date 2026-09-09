"""自定义日频回测 Runner。

完全绕开 Qlib 的 DataHandlerLP / DatasetH / qrun。

设计：
- 给定一个 FileFeatureExchange + 初始资金
- 每日循环：调策略 → 生成目标持仓 → 调仓（处理 T+1）
- 处理 T+1 信号、T+1 卖出限制、涨跌停停牌、100 手、佣金印花税等
- 输出：交易流水、每日持仓、每日现金、净值曲线、未成交订单

策略接口：
    class Strategy:
        def generate_target(self, trade_date, current_holdings, history) -> dict[code, weight]:
            ...

        weights 之和 ≤ 1.0 (剩余为现金)
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from numbers import Real
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from loguru import logger

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.backtest.a_share_rules import MarketDataState, get_board
from src.backtest.corporate_action_events import (
    ExplicitCorporateActionInstruction,
    FreshAccountCorporateActionInitialization,
    hash_explicit_corporate_action_schedule,
)
from src.backtest.costs import (
    CostConfig,
    adjust_to_lot,
    apply_slippage,
    compute_buy_cost,
    compute_sell_cost,
    get_stamp_tax,
    get_transfer_fee,
    volume_capped_quantity,
)
from src.backtest.factor_revisions import (
    FactorRevisionError,
    FactorRevisionInstruction,
    _matches_quote,
    hash_factor_revision_schedule,
    verify_factor_revision_quotes,
)
from src.backtest.settlement import (
    A_SHARE_EQUITY_T1_MODEL_ID,
    AShareEquityT1SettlementModel,
)
from src.backtest.suspended_action_references import (
    DevSuspendedActionReference,
    SuspendedActionReferenceError,
    hash_suspended_action_reference_schedule,
)
from src.data_layer.index_universe import (
    IndexConstituentSnapshot,
    PointInTimeIndexUniverse,
)

# ============= 策略接口 =============


class Strategy:
    """策略基类。子类实现 generate_target。"""

    def generate_target(
        self,
        trade_date: pd.Timestamp,
        current_holdings: dict[str, float],  # {code: shares}
        history: pd.DataFrame,  # 历史 OHLCV, MultiIndex (datetime, instrument)
        cash: float,
    ) -> dict[str, float] | None:
        """生成目标权重；``None`` 明确表示策略今日不调仓。

        默认平均权重示例（空实现，子类应覆盖）。
        """
        raise NotImplementedError


# ============= 数据记录 =============


@dataclass
class TradeRecord:
    """单笔成交记录。"""

    date: pd.Timestamp
    code: str
    side: str  # "buy" / "sell"
    shares: int
    price: float
    amount: float
    commission: float
    stamp_tax: float
    transfer_fee: float
    total_cost: float
    reason: str = ""  # 备注
    impact_cost: float = 0.0


@dataclass
class OrderRecord:
    """单笔订单记录（含未成交）。"""

    date: pd.Timestamp
    code: str
    side: str
    desired_shares: int
    dealt_shares: int
    price: float
    status: str  # "filled" / "partial" / "rejected"
    reason: str = ""
    submitted_date: pd.Timestamp | None = None


@dataclass
class PendingOrder:
    """信号日创建、下一交易日开盘执行的订单。"""

    submitted_date: pd.Timestamp
    execution_date: pd.Timestamp
    code: str
    side: str
    desired_shares: int


@dataclass(frozen=True)
class FrozenTheoreticalOrder:
    """One next-session order created without reading that session's quotes."""

    code: str
    side: str
    desired_shares: int

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "side": self.side,
            "desired_shares": self.desired_shares,
        }


@dataclass(frozen=True)
class FrozenCloseDecision:
    """Signal-day close output from the production runner's own state machine."""

    signal_session: pd.Timestamp
    execution_session: pd.Timestamp
    strategy_artifact_hash: str
    strategy_action: str
    target_weights: tuple[tuple[str, float], ...]
    theoretical_orders: tuple[FrozenTheoreticalOrder, ...]
    predecision_ledger_hash: str
    snapshot_id: str | None
    manifest_hash: str | None
    authorized_window_start: str | None
    authorized_window_end: str | None
    sealed_data_bound: bool
    decision_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.runner-close-decision.v1",
            "signal_session": self.signal_session.date().isoformat(),
            "execution_session": self.execution_session.date().isoformat(),
            "strategy_artifact_hash": self.strategy_artifact_hash,
            "strategy_action": self.strategy_action,
            "target_weights": dict(self.target_weights),
            "theoretical_orders": [item.to_dict() for item in self.theoretical_orders],
            "predecision_ledger_hash": self.predecision_ledger_hash,
            "data_snapshot": {
                "snapshot_id": self.snapshot_id,
                "manifest_hash": self.manifest_hash,
                "authorized_window": {
                    "start": self.authorized_window_start,
                    "end": self.authorized_window_end,
                },
                "sealed_data_bound": self.sealed_data_bound,
            },
            "decision_hash": self.decision_hash,
        }

    def to_forward_payload(self) -> dict[str, object]:
        """Return the three fields accepted by the forward-observation ledger."""
        return {
            "signals": {
                "representation": "RUNNER_CLOSE_DECISION_V1",
                "runner_close_decision": self.to_dict(),
            },
            "target_weights": dict(self.target_weights),
            "theoretical_orders": [item.to_dict() for item in self.theoretical_orders],
        }


@dataclass(frozen=True)
class RunnerForwardReplay:
    """A full Runner replay that reproduces and executes one frozen decision."""

    runner_close_decision_hash: str
    signal_session: pd.Timestamp
    execution_session: pd.Timestamp
    predecision_ledger_hash: str
    data_snapshot: Mapping[str, object]
    m2_ledger: Mapping[str, object]
    replay_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.runner-forward-replay.v1",
            "runner_close_decision_hash": self.runner_close_decision_hash,
            "signal_session": self.signal_session.date().isoformat(),
            "execution_session": self.execution_session.date().isoformat(),
            "predecision_ledger_hash": self.predecision_ledger_hash,
            "data_snapshot": dict(self.data_snapshot),
            "m2_ledger": dict(self.m2_ledger),
            "replay_hash": self.replay_hash,
        }


def frozen_close_decision_from_dict(payload: Mapping[str, object]) -> FrozenCloseDecision:
    """Strictly reconstruct a Runner close decision from its canonical proof."""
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
    if not isinstance(payload, Mapping) or set(payload) != expected:
        raise ValueError("Runner close decision 字段集非法")
    if payload.get("schema_version") != "quantfactory.runner-close-decision.v1":
        raise ValueError("Runner close decision schema_version 不支持")
    signal = _strict_daily_timestamp(payload.get("signal_session"), "signal_session")
    execution = _strict_daily_timestamp(payload.get("execution_session"), "execution_session")
    if execution <= signal:
        raise ValueError("execution_session 必须晚于 signal_session")
    strategy_hash = _strict_sha256(
        payload.get("strategy_artifact_hash"),
        "strategy_artifact_hash",
    )
    action = payload.get("strategy_action")
    if action not in {"REBALANCE", "NO_REBALANCE"}:
        raise ValueError("strategy_action 必须是 REBALANCE/NO_REBALANCE")
    raw_weights = payload.get("target_weights")
    if not isinstance(raw_weights, Mapping):
        raise TypeError("target_weights 必须是 object")
    weights: list[tuple[str, float]] = []
    for raw_code, raw_weight in raw_weights.items():
        code = _strict_security_code(raw_code, "target_weights code")
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise TypeError(f"target_weights.{code} 必须是有限 [0,1] 数值")
        weight = float(raw_weight)
        if not math.isfinite(weight) or weight < 0 or weight > 1:
            raise ValueError(f"target_weights.{code} 必须是有限 [0,1] 数值")
        weights.append((code, weight))
    weights.sort()
    if math.fsum(weight for _, weight in weights) > 1.0 + 1e-8:
        raise ValueError("target_weights 权重和超过 1")

    raw_orders = payload.get("theoretical_orders")
    if not isinstance(raw_orders, Sequence) or isinstance(raw_orders, (str, bytes, bytearray)):
        raise TypeError("theoretical_orders 必须是 array")
    orders: list[FrozenTheoreticalOrder] = []
    order_keys: set[tuple[str, str]] = set()
    for raw_order in raw_orders:
        if not isinstance(raw_order, Mapping) or set(raw_order) != {
            "code",
            "side",
            "desired_shares",
        }:
            raise ValueError("theoretical_order 字段集非法")
        code = _strict_security_code(raw_order.get("code"), "theoretical_order.code")
        side = raw_order.get("side")
        shares = raw_order.get("desired_shares")
        if side not in {"buy", "sell"}:
            raise ValueError("theoretical_order.side 必须是 buy/sell")
        if isinstance(shares, bool) or not isinstance(shares, int) or shares <= 0:
            raise ValueError("theoretical_order.desired_shares 必须是正整数")
        key = (code, str(side))
        if key in order_keys:
            raise ValueError("theoretical_orders 禁止重复 code/side")
        order_keys.add(key)
        orders.append(FrozenTheoreticalOrder(code=code, side=str(side), desired_shares=shares))
    orders.sort(key=lambda item: (item.code, item.side))
    if action == "NO_REBALANCE" and (weights or orders):
        raise ValueError("NO_REBALANCE 不得携带权重或订单")

    predecision_hash = _strict_sha256(
        payload.get("predecision_ledger_hash"),
        "predecision_ledger_hash",
    )
    raw_snapshot = payload.get("data_snapshot")
    if not isinstance(raw_snapshot, Mapping) or set(raw_snapshot) != {
        "snapshot_id",
        "manifest_hash",
        "authorized_window",
        "sealed_data_bound",
    }:
        raise ValueError("data_snapshot 字段集非法")
    raw_window = raw_snapshot.get("authorized_window")
    if not isinstance(raw_window, Mapping) or set(raw_window) != {"start", "end"}:
        raise ValueError("data_snapshot.authorized_window 字段集非法")
    snapshot_id = raw_snapshot.get("snapshot_id")
    if not isinstance(snapshot_id, str) or not snapshot_id:
        raise ValueError("data_snapshot.snapshot_id 不得为空")
    manifest_hash = _strict_sha256(raw_snapshot.get("manifest_hash"), "manifest_hash")
    window_start = _strict_daily_timestamp(raw_window.get("start"), "authorized_window.start")
    window_end = _strict_daily_timestamp(raw_window.get("end"), "authorized_window.end")
    if window_start > signal or window_end != signal:
        raise ValueError("close decision 授权窗口必须覆盖并精确结束于 signal_session")
    if raw_snapshot.get("sealed_data_bound") is not True:
        raise ValueError("Runner close decision 必须绑定 sealed snapshot")

    decision_hash = _strict_sha256(payload.get("decision_hash"), "decision_hash")
    body = {key: payload[key] for key in payload if key != "decision_hash"}
    if _hash_canonical_json(body) != decision_hash:
        raise ValueError("Runner close decision_hash 与内容不一致")
    decision = FrozenCloseDecision(
        signal_session=signal,
        execution_session=execution,
        strategy_artifact_hash=strategy_hash,
        strategy_action=str(action),
        target_weights=tuple(weights),
        theoretical_orders=tuple(orders),
        predecision_ledger_hash=predecision_hash,
        snapshot_id=snapshot_id,
        manifest_hash=manifest_hash,
        authorized_window_start=window_start.date().isoformat(),
        authorized_window_end=window_end.date().isoformat(),
        sealed_data_bound=True,
        decision_hash=decision_hash,
    )
    if decision.to_dict() != dict(payload):
        raise ValueError("Runner close decision 不是规范表示")
    return decision


def _strict_daily_timestamp(value: object, field: str) -> pd.Timestamp:
    if not isinstance(value, str):
        raise TypeError(f"{field} 必须是 ISO 日期")
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} 必须是 ISO 日期") from exc
    if result.tz is not None or result != result.normalize() or result.date().isoformat() != value:
        raise ValueError(f"{field} 必须是规范、无时区 ISO 日期")
    return result


def _strict_sha256(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} 必须是小写 SHA-256")
    return value


def _strict_security_code(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 9
        or not value[:6].isdigit()
        or value[6:] not in {".SH", ".SZ", ".BJ"}
    ):
        raise ValueError(f"{field} 必须是规范 A 股代码")
    return value


def _hash_canonical_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


@dataclass
class CorporateActionRecord:
    """公司行动账务流水；既支持近似，也支持显式事件。"""

    date: pd.Timestamp
    code: str
    shares: float
    previous_factor: float
    current_factor: float
    cash_adjustment: float
    mode: str
    previous_close: float = np.nan
    current_pre_close: float = np.nan
    derivation: str = ""
    # 无逐事件 pay_date 时只计应收权益，不计可交易现金。
    receivable_adjustment: float = 0.0
    action_id: str = ""
    event_type: str = "factor_receivable_estimate"
    source_hash: str = ""
    stock_receivable_adjustment: float = 0.0
    stock_delivery_adjustment: float = 0.0


@dataclass
class BacktestResult:
    """回测结果汇总。"""

    init_cash: float
    final_value: float
    total_return: float
    annual_return: float
    max_drawdown: float
    sharpe: float
    n_trades: int
    n_buy: int
    n_sell: int
    total_commission: float
    total_stamp_tax: float
    total_transfer_fee: float
    n_days: int
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    # 详细记录
    daily: pd.DataFrame = field(default_factory=pd.DataFrame)  # 每日净值/现金/持仓
    holdings: list[dict] = field(default_factory=list)  # 每日持仓
    trades: list[TradeRecord] = field(default_factory=list)
    orders: list[OrderRecord] = field(default_factory=list)
    total_impact_cost: float = 0.0
    total_corporate_action_cash: float = 0.0
    total_corporate_action_receivable: float = 0.0
    corporate_actions: list[CorporateActionRecord] = field(default_factory=list)
    corporate_action_schedule_hash: str = ""
    universe_diagnostics: dict[str, object] = field(default_factory=dict)
    ledger_hash: str = ""
    ledger_payload: dict[str, object] = field(default_factory=dict)


def _canonical_ledger_value(value):
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        return _canonical_ledger_value(value.item())
    if isinstance(value, float):
        if math.isnan(value):
            return {"nonfinite": "NaN"}
        if math.isinf(value):
            return {"nonfinite": "Infinity" if value > 0 else "-Infinity"}
        return value
    if isinstance(value, dict):
        return {
            str(key): _canonical_ledger_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_ledger_value(item) for item in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"流水哈希不支持的类型: {type(value).__name__}")


def _ledger_record(value: object) -> dict[str, object]:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, dict):
        return dict(value)
    raise TypeError(f"流水记录必须是 dataclass 或 dict: {type(value).__name__}")


def compute_backtest_ledger_hash(
    *,
    daily: pd.DataFrame,
    init_cash: float,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    cost_config: CostConfig,
    corporate_action_mode: str,
    use_adjusted_signal_prices: bool,
    holdings: list[dict],
    trades: list[object],
    orders: list[object],
    corporate_actions: list[object],
    corporate_action_schedule_hash: str = "",
) -> str:
    """Hash a complete backtest ledger from explicit records."""
    canonical = build_backtest_ledger_payload(
        daily=daily,
        init_cash=init_cash,
        start_date=start_date,
        end_date=end_date,
        cost_config=cost_config,
        corporate_action_mode=corporate_action_mode,
        use_adjusted_signal_prices=use_adjusted_signal_prices,
        holdings=holdings,
        trades=trades,
        orders=orders,
        corporate_actions=corporate_actions,
        corporate_action_schedule_hash=corporate_action_schedule_hash,
    )
    return hash_backtest_ledger_payload(canonical)


def build_backtest_ledger_payload(
    *,
    daily: pd.DataFrame,
    init_cash: float,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    cost_config: CostConfig,
    corporate_action_mode: str,
    use_adjusted_signal_prices: bool,
    holdings: list[dict],
    trades: list[object],
    orders: list[object],
    corporate_actions: list[object],
    corporate_action_schedule_hash: str = "",
) -> dict[str, object]:
    """Build the strict JSON ledger payload retained by an evidence bundle."""
    settlement_columns = {
        "total_position_shares",
        "sellable_shares",
        "frozen_shares",
        "settlement_invariant_passed",
    }
    if not daily.empty and not settlement_columns.issubset(daily.columns):
        missing = sorted(settlement_columns - set(daily.columns))
        raise ValueError("ledger v2 缺少 T+1 结算日证据: " + ", ".join(missing))
    if not daily.empty and not daily["settlement_invariant_passed"].map(bool).all():
        raise ValueError("ledger v2 T+1 结算恒等式未全部通过")
    daily_rows = (
        daily.reset_index().rename(columns={daily.index.name or "index": "date"}).to_dict("records")
        if not daily.empty
        else []
    )
    if corporate_action_schedule_hash and (
        len(corporate_action_schedule_hash) != 64
        or any(ch not in "0123456789abcdef" for ch in corporate_action_schedule_hash)
    ):
        raise ValueError("corporate_action_schedule_hash 必须是小写 SHA-256")
    if corporate_action_mode == "explicit" and not corporate_action_schedule_hash:
        raise ValueError("explicit 模式必须绑定 corporate_action_schedule_hash")
    if corporate_action_mode != "explicit" and corporate_action_schedule_hash:
        raise ValueError("非 explicit 模式不得绑定显式公司行动日程")
    payload = {
        "schema_version": 3 if corporate_action_schedule_hash else 2,
        "init_cash": init_cash,
        "start_date": start_date,
        "end_date": end_date,
        "cost_config": asdict(cost_config),
        "corporate_action_mode": corporate_action_mode,
        "use_adjusted_signal_prices": use_adjusted_signal_prices,
        "settlement_model": A_SHARE_EQUITY_T1_MODEL_ID,
        "daily": daily_rows,
        "holdings": holdings,
        "trades": [_ledger_record(item) for item in trades],
        "orders": [_ledger_record(item) for item in orders],
        "corporate_actions": [_ledger_record(item) for item in corporate_actions],
    }
    if corporate_action_schedule_hash:
        payload["corporate_action_schedule_hash"] = corporate_action_schedule_hash
    canonical = _canonical_ledger_value(payload)
    if not isinstance(canonical, dict):
        raise TypeError("规范账本载荷必须是 dict")
    return canonical


def hash_backtest_ledger_payload(payload: dict[str, object]) -> str:
    """Hash a canonical ledger payload exactly as the runner does."""
    canonical = _canonical_ledger_value(payload)
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def canonicalize_backtest_ledger_value(value: object) -> object:
    """Expose ledger canonicalization for evidence reconstruction checks."""
    return _canonical_ledger_value(value)


# ============= Runner =============


class DailyBacktestRunner:
    """自定义日频回测 Runner。

    Args:
        exchange: FileFeatureExchange 实例
        strategy: Strategy 实例
        init_cash: 初始资金
        cost_cfg: 交易成本配置
        start_date: 回测开始（信号开始日期）
        end_date: 回测结束
    """

    def __init__(
        self,
        exchange,
        strategy: Strategy,
        init_cash: float = 1_000_000,
        cost_cfg: CostConfig | None = None,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        use_adjusted_signal_prices: bool = True,
        corporate_action_mode: Literal[
            "factor_receivable",
            "factor_cash",
            "explicit",
            "strict",
            "none",
        ] = "strict",
        explicit_corporate_actions: tuple[ExplicitCorporateActionInstruction, ...] = (),
        explicit_account_initialization: FreshAccountCorporateActionInitialization | None = None,
        strict_target_validation: bool = True,
        max_stale_mark_sessions: int | None = 20,
        point_in_time_universe: PointInTimeIndexUniverse | None = None,
        dev_factor_revisions: tuple[FactorRevisionInstruction, ...] = (),
        dev_suspended_action_references: tuple[DevSuspendedActionReference, ...] = (),
    ) -> None:
        if (
            isinstance(init_cash, bool)
            or not np.isfinite(float(init_cash))
            or float(init_cash) <= 0
        ):
            raise ValueError("init_cash 必须是有限正数")
        normalized_init_cash = float(init_cash)
        self.exchange = exchange
        self.strategy = strategy
        self.init_cash = normalized_init_cash
        self.cost_cfg = cost_cfg or CostConfig()
        self.start_date = pd.Timestamp(start_date) if start_date else exchange.start_time
        self.end_date = pd.Timestamp(end_date) if end_date else exchange.end_time
        self.use_adjusted_signal_prices = use_adjusted_signal_prices
        # factor_cash 是旧配置名；因缺少 pay_date，现统一采用不可交易应收语义。
        self.corporate_action_mode = (
            "factor_receivable" if corporate_action_mode == "factor_cash" else corporate_action_mode
        )
        self.strict_target_validation = strict_target_validation
        self.max_stale_mark_sessions = max_stale_mark_sessions
        from src.data_layer.market_universe import PointInTimeMarketUniverse

        if point_in_time_universe is not None and not isinstance(
            point_in_time_universe,
            (PointInTimeIndexUniverse, PointInTimeMarketUniverse),
        ):
            raise TypeError("point_in_time_universe 必须是已验证的历史指数或全市场股票池")
        self.point_in_time_universe = point_in_time_universe
        self._requires_execution_membership = isinstance(
            point_in_time_universe, PointInTimeMarketUniverse
        )
        if corporate_action_mode not in (
            "factor_receivable",
            "factor_cash",
            "explicit",
            "strict",
            "none",
        ):
            raise ValueError(f"未知 corporate_action_mode: {corporate_action_mode}")
        if not isinstance(explicit_corporate_actions, tuple) or not all(
            isinstance(item, ExplicitCorporateActionInstruction)
            for item in explicit_corporate_actions
        ):
            raise TypeError(
                "explicit_corporate_actions 必须是 " "ExplicitCorporateActionInstruction 的 tuple"
            )
        if explicit_corporate_actions and self.corporate_action_mode != "explicit":
            raise ValueError("显式公司行动仅能在 corporate_action_mode='explicit' 执行")
        action_ids = [item.action_id for item in explicit_corporate_actions]
        if len(action_ids) != len(set(action_ids)):
            raise ValueError("explicit_corporate_actions.action_id 必须唯一")
        action_keys = [
            (item.code, item.record_date, item.ex_date) for item in explicit_corporate_actions
        ]
        if len(action_keys) != len(set(action_keys)):
            raise ValueError("同一证券/登记日/除权日只能有一条已消歧的指令")
        self.explicit_corporate_actions = explicit_corporate_actions
        self.dev_suspended_action_references = dev_suspended_action_references
        self.dev_suspended_action_reference_schedule_hash = (
            hash_suspended_action_reference_schedule(dev_suspended_action_references)
        )
        if dev_suspended_action_references and self.corporate_action_mode != "explicit":
            raise SuspendedActionReferenceError("DEV suspended references require explicit mode")
        self._dev_suspended_references_by_id = {
            item.action_id: item for item in dev_suspended_action_references
        }
        if any(
            not any(reference.matches_action(action) for action in explicit_corporate_actions)
            for reference in dev_suspended_action_references
        ):
            raise SuspendedActionReferenceError("DEV suspended reference differs from exact action")
        self._dev_suspended_marks_applied: set[str] = set()
        self.dev_factor_revisions = dev_factor_revisions
        self.dev_factor_revision_schedule_hash = hash_factor_revision_schedule(dev_factor_revisions)
        if dev_factor_revisions and self.corporate_action_mode != "explicit":
            raise FactorRevisionError("DEV factor revisions require explicit corporate-action mode")
        self._dev_factor_revisions_by_key = {
            (item.code, item.session): item for item in dev_factor_revisions
        }
        if any(
            (item.code, item.ex_date) in self._dev_factor_revisions_by_key
            for item in explicit_corporate_actions
        ):
            raise FactorRevisionError(
                "a source revision cannot replace a same-day economic corporate action"
            )
        self.corporate_action_schedule_hash = (
            hash_explicit_corporate_action_schedule(explicit_corporate_actions)
            if self.corporate_action_mode == "explicit"
            else ""
        )
        if explicit_account_initialization is not None and (
            type(explicit_account_initialization) is not FreshAccountCorporateActionInitialization
            or self.corporate_action_mode != "explicit"
            or explicit_account_initialization.account_start != self.start_date
            or explicit_account_initialization.initial_cash != normalized_init_cash
            or explicit_account_initialization.corporate_action_schedule_hash
            != self.corporate_action_schedule_hash
        ):
            raise ValueError("显式新账户初始化与起始日/现金/完整公司行动日程不一致")
        self.explicit_account_initialization = explicit_account_initialization
        history_codes = set(self.exchange.quote_df.index.get_level_values("instrument").astype(str))
        missing_action_codes = sorted(
            {item.code for item in explicit_corporate_actions} - history_codes
        )
        if missing_action_codes:
            raise ValueError("显式公司行动包含行情池之外的证券: " + ", ".join(missing_action_codes))
        if self.cost_cfg.volume_reference not in ("previous_day", "open_auction", "none"):
            raise ValueError(f"未知 volume_reference: {self.cost_cfg.volume_reference}")
        if self.cost_cfg.impact_rate > 0 and self.cost_cfg.volume_reference == "none":
            raise ValueError("启用冲击成本时 volume_reference 不能为 none")
        if self.cost_cfg.stamp_tax_mode not in ("historical", "fixed"):
            raise ValueError(f"未知 stamp_tax_mode: {self.cost_cfg.stamp_tax_mode}")
        if self.cost_cfg.transfer_fee_mode not in ("historical", "fixed"):
            raise ValueError(f"未知 transfer_fee_mode: {self.cost_cfg.transfer_fee_mode}")
        if self.start_date > self.end_date:
            raise ValueError("start_date 不能晚于 end_date")
        if max_stale_mark_sessions is not None and max_stale_mark_sessions < 0:
            raise ValueError("max_stale_mark_sessions 必须为非负整数或 None")

        # 状态
        self.cash = normalized_init_cash
        self.holdings: dict[str, float] = {}  # {code: shares}
        self.cost_basis: dict[str, float] = {}  # {code: 持仓成本（含佣金）}，用于计算浮盈
        self.corporate_action_receivable = 0.0
        self.corporate_action_stock_receivable: dict[str, float] = {}
        self._explicit_action_entitlements: dict[str, float] = {}
        self._explicit_cash_receivables: dict[str, float] = {}
        self._explicit_stock_receivables: dict[str, float] = {}
        self._settlement = AShareEquityT1SettlementModel()

        # 历史记录
        self.daily_records: list[dict] = []
        self.holdings_records: list[dict] = []
        self.trades: list[TradeRecord] = []
        self.orders: list[OrderRecord] = []
        self.corporate_actions: list[CorporateActionRecord] = []
        self._pending_orders: dict[pd.Timestamp, list[PendingOrder]] = defaultdict(list)

        # 历史行情缓存
        self._history: pd.DataFrame | None = None
        self._strategy_history: pd.DataFrame | None = None
        self._last_valid_close: dict[str, float] = {}
        self._last_valid_close_date: dict[str, pd.Timestamp] = {}
        self._trading_days_cache: list[pd.Timestamp] | None = None
        self._day_positions: dict[pd.Timestamp, int] = {}
        self._universe_cache: dict[pd.Timestamp, IndexConstituentSnapshot] = {}
        self._has_run = False
        self._frozen_close_decision: FrozenCloseDecision | None = None
        self._runner_forward_replay: RunnerForwardReplay | None = None

    def _get_history(self) -> pd.DataFrame:
        """获取历史行情（用 exchange.quote_df 切片）。"""
        if self._history is None:
            self._history = self.exchange.quote_df.copy()
        return self._history

    def _validate_factor_data(self) -> None:
        """需要复权/公司行动时，拒绝把缺失因子静默当作 1。"""
        if not (
            self.use_adjusted_signal_prices
            or self.corporate_action_mode in ("factor_receivable", "explicit", "strict")
        ):
            return
        history = self._get_history()
        if (
            "factor_source_available" not in history.columns
            and "factor_data_available" not in history.columns
        ):
            return
        active_quote = pd.to_numeric(history.get("$open"), errors="coerce").gt(0) | pd.to_numeric(
            history.get("$close"), errors="coerce"
        ).gt(0)
        factor = pd.to_numeric(history.get("$factor"), errors="coerce")
        source_available = history.get("factor_source_available")
        if source_available is None:
            source_available = history["factor_data_available"]
        source_available = source_available.fillna(False).astype(bool)
        observed = (
            history.get(
                "factor_observed",
                source_available,
            )
            .fillna(False)
            .astype(bool)
        )
        missing = active_quote & (~source_available | ~observed | factor.isna() | factor.le(0))
        if missing.any():
            codes = sorted(
                set(history.index.get_level_values("instrument")[missing.to_numpy()].astype(str))
            )
            preview = ", ".join(codes[:5])
            suffix = "…" if len(codes) > 5 else ""
            raise ValueError(
                f"{int(missing.sum())} 个有效行情行缺少复权因子"
                f"（{preview}{suffix}）；adjusted 信号/公司行动模式不能把缺失因子"
                "静默当作 1。请拉取并转换 adj_factor，或显式改用 raw + none"
            )

    def _get_trading_days(self) -> list[pd.Timestamp]:
        """交易日列表。"""
        if self._trading_days_cache is None:
            qf = self._get_history()
            self._trading_days_cache = sorted(qf.index.get_level_values("datetime").unique())
            self._day_positions = {
                day: position for position, day in enumerate(self._trading_days_cache)
            }
        return self._trading_days_cache

    def _get_quote_at(self, code: str, day: pd.Timestamp) -> dict:
        """读某只股票某日行情。"""
        qf = self._get_history()
        try:
            row = qf.loc[(day, code)]
            return row.to_dict()
        except KeyError:
            return {}

    def _universe_snapshot(self, day: pd.Timestamp) -> IndexConstituentSnapshot | None:
        if self.point_in_time_universe is None:
            return None
        normalized = pd.Timestamp(day).normalize()
        if normalized not in self._universe_cache:
            self._universe_cache[normalized] = self.point_in_time_universe.snapshot_on(normalized)
        return self._universe_cache[normalized]

    def _validate_universe_coverage(self) -> None:
        if self.point_in_time_universe is None:
            return
        required = self.point_in_time_universe.members_between(self.start_date, self.end_date)
        known = set(self._get_history().index.get_level_values("instrument").astype(str))
        missing = sorted(required - known)
        if missing:
            preview = ", ".join(missing[:5])
            suffix = "…" if len(missing) > 5 else ""
            raise ValueError("指数历史成分未完整纳入 exchange 行情: " f"{preview}{suffix}")

    def _previous_trading_day(self, day: pd.Timestamp) -> pd.Timestamp | None:
        days = self._get_trading_days()
        idx = self._day_positions.get(day)
        if idx is None:
            return None
        return days[idx - 1] if idx > 0 else None

    @staticmethod
    def _valid_number(value) -> bool:
        if value is None:
            return False
        try:
            return bool(np.isfinite(float(value))) and float(value) > 0
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _opening_market_state_rejection_reason(quote: dict) -> str | None:
        """把开盘时已知的市场状态转为稳定的未成交原因。

        ``INVALID_NO_CLOSE`` 只能在收盘后确认，不能倒灌到 09:30 取消
        一个有合法开盘价的订单；该状态改由收盘估值阶段 fail-closed。
        """
        try:
            state = DailyBacktestRunner._market_data_state(quote)
        except ValueError:
            return "invalid_market_state"
        if state is None:
            return None
        return {
            MarketDataState.ACTIVE: None,
            MarketDataState.NOT_LISTED: "not_listed",
            MarketDataState.DELISTED: "delisted",
            MarketDataState.UNKNOWN_NO_QUOTE: "unknown_no_quote",
            MarketDataState.UNKNOWN_NO_OPEN: "missing_open",
            MarketDataState.INVALID_NO_CLOSE: None,
            MarketDataState.SUSPENDED: "suspended",
        }[state]

    @staticmethod
    def _market_data_state(quote: dict) -> MarketDataState | None:
        raw_state = quote.get("market_state_code")
        if raw_state is None or pd.isna(raw_state):
            return None
        try:
            return MarketDataState(int(raw_state))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"非法 market_state_code: {raw_state!r}") from exc

    def _has_marked_exposure(self, code: str) -> bool:
        """Return whether a quote backs holdings or a recognized stock receivable."""
        return (
            self.holdings.get(code, 0.0) > 0
            or self.corporate_action_stock_receivable.get(code, 0.0) > 0
        )

    def _mark_price(self, code: str, day: pd.Timestamp) -> float:
        """返回收盘估值；临时停牌时沿用上一有效收盘价。"""
        row = self._get_quote_at(code, day)
        try:
            market_state = self._market_data_state(row)
        except ValueError as exc:
            if self._has_marked_exposure(code):
                raise RuntimeError(f"{day.date()} {code} 持仓/应收的市场状态非法") from exc
            market_state = None
        if self._has_marked_exposure(code) and market_state in {
            MarketDataState.NOT_LISTED,
            MarketDataState.DELISTED,
        }:
            label = "未上市" if market_state is MarketDataState.NOT_LISTED else "已退市"
            raise RuntimeError(
                f"{day.date()} {code} 持仓/应收状态为{label}；"
                "缺少终止上市/转板/清算处置事件，禁止沿用旧价估值"
            )
        close = row.get("$close", np.nan)
        if self._valid_number(close):
            value = float(close)
            self._last_valid_close[code] = value
            self._last_valid_close_date[code] = day
            return value
        if self._has_marked_exposure(code) and market_state is MarketDataState.INVALID_NO_CLOSE:
            raise RuntimeError(
                f"{day.date()} {code} 持仓/应收当天有有效开盘价但缺少有效收盘价；"
                "禁止用开盘价、0 或历史旧价替代收盘估值"
            )
        last_day = self._last_valid_close_date.get(code)
        if (
            last_day is not None
            and self.max_stale_mark_sessions is not None
            and day in self._day_positions
            and last_day in self._day_positions
        ):
            stale_sessions = self._day_positions[day] - self._day_positions[last_day]
            if stale_sessions > self.max_stale_mark_sessions:
                raise RuntimeError(
                    f"{code} 已连续 {stale_sessions} 个交易日没有有效收盘价；"
                    "无法继续按旧价格估值，请接入退市/停牌估值事件，或显式调高 "
                    "max_stale_mark_sessions"
                )
        value = self._last_valid_close.get(code, 0.0)
        deductions = [
            float(item.reference_cash_per_share)
            for item in self.dev_suspended_action_references
            if item.code == code
            and item.action_id in self._dev_suspended_marks_applied
            and item.last_trade_session == last_day
            and item.ex_date <= day
        ]
        if deductions:
            value -= math.fsum(deductions)
            if not self._valid_number(value):
                raise SuspendedActionReferenceError("suspended reference implies invalid mark")
        return value

    def _adjust_buy_quantity(self, code: str, quantity: float) -> int:
        """按证券板块约束买入申报数量。"""
        value = max(int(quantity), 0)
        board = get_board(code)
        if self.cost_cfg.enforce_board_lot_rules and board in ("STAR", "BSE"):
            minimum = 200 if board == "STAR" else 100
            return value if value >= minimum else 0
        return adjust_to_lot(value, self.cost_cfg)

    def _adjust_sell_quantity(
        self,
        code: str,
        quantity: float,
        current_shares: float,
    ) -> int:
        """按证券板块约束卖出数量，并允许一次性卖出全部零股。"""
        desired = min(max(int(quantity), 0), int(current_shares))
        if desired >= int(current_shares):
            return int(current_shares)
        board = get_board(code)
        if self.cost_cfg.enforce_board_lot_rules and board in ("STAR", "BSE"):
            minimum = 200 if board == "STAR" else 100
            return desired if desired >= minimum else 0
        rounded = adjust_to_lot(desired, self.cost_cfg)
        lot = self.cost_cfg.trade_unit
        odd_remainder = int(current_shares) % lot
        if odd_remainder and desired >= odd_remainder:
            # 沪深股票可把持仓中的全部零股单独卖出，或与若干整手合并申报。
            with_remainder = ((desired - odd_remainder) // lot) * lot + odd_remainder
            rounded = max(rounded, with_remainder)
        return rounded

    def _buy_quantity_decrement(self, code: str) -> int:
        """现金试算回退步长；科创板和北交所均允许最低数量后逐股递增。"""
        if self.cost_cfg.enforce_board_lot_rules and get_board(code) in ("STAR", "BSE"):
            return 1
        return max(self.cost_cfg.trade_unit, 1)

    def _stamp_tax(self, day: pd.Timestamp) -> tuple[float, str]:
        if self.cost_cfg.stamp_tax_mode == "fixed":
            return (
                float(self.cost_cfg.stamp_tax_rate),
                str(self.cost_cfg.stamp_tax_side),
            )
        return get_stamp_tax(day.date())

    def _transfer_fee(self, day: pd.Timestamp) -> tuple[float, str]:
        if self.cost_cfg.transfer_fee_mode == "fixed":
            return (
                float(self.cost_cfg.transfer_fee_rate),
                str(self.cost_cfg.transfer_fee_side),
            )
        return get_transfer_fee(day.date())

    def _nav(self, day: pd.Timestamp | None = None) -> float:
        """当前净值 = 现金 + 按真实价格计量的持仓市值。"""
        day = day or self._current_day
        total = self.cash + self.corporate_action_receivable
        for code, shares in self.holdings.items():
            if shares > 0:
                total += shares * self._mark_price(code, day)
        total += self._stock_receivable_value(day)
        return total

    def _position_value(self, day: pd.Timestamp) -> float:
        """Independently aggregate marked holdings for the accounting identity."""
        components = [
            float(shares) * self._mark_price(code, day)
            for code, shares in self.holdings.items()
            if shares > 0
        ]
        return float(math.fsum(components))

    def _stock_receivable_value(self, day: pd.Timestamp) -> float:
        """Mark explicitly recognized, not-yet-sellable stock entitlements."""
        components = [
            float(shares) * self._mark_price(code, day)
            for code, shares in self.corporate_action_stock_receivable.items()
            if shares > 0
        ]
        return float(math.fsum(components))

    def _reference_volume(self, code: str, day: pd.Timestamp) -> float | None:
        """取得开盘时可知的成交量参考，单位统一为股。"""
        mode = self.cost_cfg.volume_reference
        needs_volume = self.cost_cfg.volume_participation > 0 or self.cost_cfg.impact_rate > 0
        if not needs_volume or mode == "none":
            return None

        quote = self._get_quote_at(code, day)
        if mode == "open_auction":
            open_volume = quote.get("$open_volume", np.nan)
            if self._valid_number(open_volume):
                return float(open_volume) * self.cost_cfg.volume_unit_multiplier
            return 0.0
        if mode != "previous_day":
            raise ValueError(f"未知 volume_reference: {mode}")

        days = self._get_trading_days()
        position = self._day_positions.get(day)
        if position is None or position <= 0:
            return 0.0
        lookback = max(int(self.cost_cfg.volume_lookback_sessions), 1)
        for previous_day in reversed(days[max(0, position - lookback) : position]):
            previous_quote = self._get_quote_at(code, previous_day)
            volume = previous_quote.get("$volume", np.nan)
            if self._valid_number(volume):
                return float(volume) * self.cost_cfg.volume_unit_multiplier
        return 0.0

    def _append_order_result(
        self,
        order: PendingOrder,
        *,
        dealt_shares: int,
        price: float,
        status: str,
        reason: str = "",
    ) -> None:
        self.orders.append(
            OrderRecord(
                submitted_date=order.submitted_date,
                date=order.execution_date,
                code=order.code,
                side=order.side,
                desired_shares=order.desired_shares,
                dealt_shares=dealt_shares,
                price=price,
                status=status,
                reason=reason,
            )
        )

    def _execute_buy(
        self,
        order: PendingOrder,
        cash_budget: float | None = None,
    ) -> None:
        # index_weight has a trade_date but no verified intraday known_at.  An
        # order submitted after the prior close may therefore use only the
        # membership known on its signal/submission day.  The execution-day
        # schedule is observed below for diagnostics and never decides whether
        # the opening buy is eligible.
        decision_universe = self._universe_snapshot(order.submitted_date)
        if decision_universe is not None and order.code not in decision_universe.members:
            self._append_order_result(
                order,
                dealt_shares=0,
                price=np.nan,
                status="rejected",
                reason="outside_index_universe",
            )
            return
        execution_universe = self._universe_snapshot(order.execution_date)
        execution_day_outside_universe = (
            execution_universe is not None and order.code not in execution_universe.members
        )
        if self._requires_execution_membership and execution_day_outside_universe:
            self._append_order_result(
                order,
                dealt_shares=0,
                price=np.nan,
                status="rejected",
                reason="not_listed_on_execution_day",
            )
            return
        quote = self._get_quote_at(order.code, order.execution_date)
        market_state_reason = self._opening_market_state_rejection_reason(quote)
        if market_state_reason is not None:
            self._append_order_result(
                order,
                dealt_shares=0,
                price=np.nan,
                status="rejected",
                reason=market_state_reason,
            )
            return
        open_price = quote.get("$open", np.nan)
        if not self._valid_number(open_price):
            self._append_order_result(
                order,
                dealt_shares=0,
                price=np.nan,
                status="rejected",
                reason="missing_open",
            )
            return
        if quote.get("open_suspended", False):
            self._append_order_result(
                order,
                dealt_shares=0,
                price=float(open_price),
                status="rejected",
                reason="suspended",
            )
            return
        if quote.get("limit_buy", False):
            self._append_order_result(
                order,
                dealt_shares=0,
                price=float(open_price),
                status="rejected",
                reason="open_limit_up",
            )
            return

        exec_price = apply_slippage(float(open_price), "buy", self.cost_cfg)
        limit_up_price = quote.get("limit_up_price", np.nan)
        if self._valid_number(limit_up_price):
            exec_price = min(exec_price, float(limit_up_price))
        stamp_rate, stamp_side = self._stamp_tax(order.execution_date)
        transfer_rate, transfer_side = self._transfer_fee(order.execution_date)
        reference_volume = self._reference_volume(order.code, order.execution_date)
        if reference_volume == 0:
            self._append_order_result(
                order,
                dealt_shares=0,
                price=exec_price,
                status="rejected",
                reason="missing_causal_volume",
            )
            return

        actual = self._adjust_buy_quantity(order.code, order.desired_shares)
        reasons: list[str] = []
        if execution_day_outside_universe:
            reasons.append("execution_day_outside_index_universe")
        if reference_volume is not None:
            capped = volume_capped_quantity(actual, reference_volume, self.cost_cfg)
            actual = self._adjust_buy_quantity(order.code, capped)
            if actual < order.desired_shares:
                reasons.append("volume_capped")

        available_cash = (
            self.cash if cash_budget is None else min(self.cash, max(float(cash_budget), 0.0))
        )
        max_qty = self._adjust_buy_quantity(
            order.code,
            int(available_cash / exec_price),
        )
        if max_qty < actual:
            actual = max_qty
            reasons.append("cash_pro_rata" if cash_budget is not None else "cash_capped")

        cost: dict = {}
        while actual > 0:
            participation = (
                actual / reference_volume
                if reference_volume is not None and reference_volume > 0
                else 0.0
            )
            cost = compute_buy_cost(
                exec_price,
                actual,
                self.cost_cfg,
                stamp_rate,
                stamp_side,
                participation,
                transfer_rate,
                transfer_side,
            )
            if cost["amount"] + cost["total"] <= available_cash + 1e-6:
                break
            decrement = self._buy_quantity_decrement(order.code)
            actual = self._adjust_buy_quantity(
                order.code,
                actual - decrement,
            )
            cash_reason = "cash_pro_rata" if cash_budget is not None else "cash_capped"
            if cash_reason not in reasons:
                reasons.append(cash_reason)

        if actual <= 0:
            self._append_order_result(
                order,
                dealt_shares=0,
                price=exec_price,
                status="rejected",
                reason="insufficient_cash_or_lot",
            )
            return

        self._settlement.record_buy(
            order.code,
            actual,
            session=order.execution_date,
        )
        self.cash -= cost["amount"] + cost["total"]
        self.holdings[order.code] = self.holdings.get(order.code, 0) + actual
        self._settlement.snapshot(self.holdings)
        reason = ",".join(reasons)
        self.trades.append(
            TradeRecord(
                date=order.execution_date,
                code=order.code,
                side="buy",
                shares=actual,
                price=exec_price,
                amount=cost["amount"],
                commission=cost["commission"],
                stamp_tax=cost["stamp_tax"],
                transfer_fee=cost["transfer_fee"],
                impact_cost=cost["impact_cost"],
                total_cost=cost["total"],
                reason=reason,
            )
        )
        self._append_order_result(
            order,
            dealt_shares=actual,
            price=exec_price,
            status="filled" if actual == order.desired_shares else "partial",
            reason=reason,
        )

    def _execute_sell(self, order: PendingOrder) -> None:
        current = self.holdings.get(order.code, 0)
        if current <= 0:
            self._append_order_result(
                order,
                dealt_shares=0,
                price=np.nan,
                status="rejected",
                reason="no_position",
            )
            return

        sellable = self._settlement.sellable_shares(order.code)
        if sellable <= 0:
            self._append_order_result(
                order,
                dealt_shares=0,
                price=np.nan,
                status="rejected",
                reason="t_plus_one_frozen",
            )
            return

        quote = self._get_quote_at(order.code, order.execution_date)
        market_state_reason = self._opening_market_state_rejection_reason(quote)
        if market_state_reason is not None:
            self._append_order_result(
                order,
                dealt_shares=0,
                price=np.nan,
                status="rejected",
                reason=market_state_reason,
            )
            return
        open_price = quote.get("$open", np.nan)
        if not self._valid_number(open_price):
            self._append_order_result(
                order,
                dealt_shares=0,
                price=np.nan,
                status="rejected",
                reason="missing_open",
            )
            return
        if quote.get("open_suspended", False):
            self._append_order_result(
                order,
                dealt_shares=0,
                price=float(open_price),
                status="rejected",
                reason="suspended",
            )
            return
        if quote.get("limit_sell", False):
            self._append_order_result(
                order,
                dealt_shares=0,
                price=float(open_price),
                status="rejected",
                reason="open_limit_down",
            )
            return

        exec_price = apply_slippage(float(open_price), "sell", self.cost_cfg)
        limit_down_price = quote.get("limit_down_price", np.nan)
        if self._valid_number(limit_down_price):
            exec_price = max(exec_price, float(limit_down_price))
        reference_volume = self._reference_volume(order.code, order.execution_date)
        if reference_volume == 0:
            self._append_order_result(
                order,
                dealt_shares=0,
                price=exec_price,
                status="rejected",
                reason="missing_causal_volume",
            )
            return

        desired_before_settlement = min(order.desired_shares, int(current))
        desired = min(desired_before_settlement, int(sellable))
        actual = desired
        reasons: list[str] = []
        if desired < desired_before_settlement:
            reasons.append("t_plus_one_capped")
        if reference_volume is not None:
            actual = volume_capped_quantity(actual, reference_volume, self.cost_cfg)
            if actual < desired:
                reasons.append("volume_capped")

        actual = self._adjust_sell_quantity(order.code, actual, current)
        if actual <= 0:
            self._append_order_result(
                order,
                dealt_shares=0,
                price=exec_price,
                status="rejected",
                reason="below_trade_unit",
            )
            return

        stamp_rate, stamp_side = self._stamp_tax(order.execution_date)
        transfer_rate, transfer_side = self._transfer_fee(order.execution_date)
        participation = (
            actual / reference_volume
            if reference_volume is not None and reference_volume > 0
            else 0.0
        )
        cost = compute_sell_cost(
            exec_price,
            actual,
            self.cost_cfg,
            stamp_rate,
            stamp_side,
            participation,
            transfer_rate,
            transfer_side,
        )
        self._settlement.record_sell(
            order.code,
            actual,
            session=order.execution_date,
        )
        self.cash += cost["amount"] - cost["total"]
        self.holdings[order.code] = current - actual
        if self.holdings[order.code] < 1e-6:
            del self.holdings[order.code]
        self._settlement.snapshot(self.holdings)

        reason = ",".join(reasons)
        self.trades.append(
            TradeRecord(
                date=order.execution_date,
                code=order.code,
                side="sell",
                shares=actual,
                price=exec_price,
                amount=cost["amount"],
                commission=cost["commission"],
                stamp_tax=cost["stamp_tax"],
                transfer_fee=cost["transfer_fee"],
                impact_cost=cost["impact_cost"],
                total_cost=cost["total"],
                reason=reason,
            )
        )
        self._append_order_result(
            order,
            dealt_shares=actual,
            price=exec_price,
            status="filled" if actual == order.desired_shares else "partial",
            reason=reason,
        )

    def _estimate_buy_requirement(self, order: PendingOrder) -> float:
        """估算订单在不受现金约束时的最大所需现金，用于买单同比例分配。"""
        _, required_cash = self._preview_buy_spend(order, cash_budget=None)
        return required_cash

    def _preview_buy_spend(
        self,
        order: PendingOrder,
        cash_budget: float | None,
    ) -> tuple[int, float]:
        """在不改变账户状态的情况下，预估给定预算可成交的数量和总支出。"""
        universe = self._universe_snapshot(order.submitted_date)
        if universe is not None and order.code not in universe.members:
            return 0, 0.0
        if self._requires_execution_membership:
            execution_universe = self._universe_snapshot(order.execution_date)
            if order.code not in execution_universe.members:
                return 0, 0.0
        quote = self._get_quote_at(order.code, order.execution_date)
        open_price = quote.get("$open", np.nan)
        if (
            self._opening_market_state_rejection_reason(quote) is not None
            or not self._valid_number(open_price)
            or bool(quote.get("open_suspended", False))
            or bool(quote.get("limit_buy", False))
        ):
            return 0, 0.0

        exec_price = apply_slippage(float(open_price), "buy", self.cost_cfg)
        limit_up_price = quote.get("limit_up_price", np.nan)
        if self._valid_number(limit_up_price):
            exec_price = min(exec_price, float(limit_up_price))

        reference_volume = self._reference_volume(order.code, order.execution_date)
        if reference_volume == 0:
            return 0, 0.0
        quantity = self._adjust_buy_quantity(order.code, order.desired_shares)
        if reference_volume is not None:
            quantity = self._adjust_buy_quantity(
                order.code,
                volume_capped_quantity(quantity, reference_volume, self.cost_cfg),
            )
        if quantity <= 0:
            return 0, 0.0

        available_cash = np.inf if cash_budget is None else max(float(cash_budget), 0.0)
        if np.isfinite(available_cash):
            quantity = min(
                quantity,
                self._adjust_buy_quantity(
                    order.code,
                    int(available_cash / exec_price),
                ),
            )

        stamp_rate, stamp_side = self._stamp_tax(order.execution_date)
        transfer_rate, transfer_side = self._transfer_fee(order.execution_date)
        while quantity > 0:
            participation = (
                quantity / reference_volume
                if reference_volume is not None and reference_volume > 0
                else 0.0
            )
            cost = compute_buy_cost(
                exec_price,
                quantity,
                self.cost_cfg,
                stamp_rate,
                stamp_side,
                participation,
                transfer_rate,
                transfer_side,
            )
            total_spend = float(cost["amount"] + cost["total"])
            if total_spend <= available_cash + 1e-6:
                return quantity, total_spend
            decrement = self._buy_quantity_decrement(order.code)
            quantity = self._adjust_buy_quantity(order.code, quantity - decrement)
        return 0, 0.0

    def _allocate_buy_budgets(
        self,
        buys: list[PendingOrder],
    ) -> dict[int, float]:
        """按目标需求分配现金，并把整手取整后的闲置现金重新分配。"""
        requirements = {id(order): self._estimate_buy_requirement(order) for order in buys}
        total_requirement = sum(requirements.values())
        if total_requirement <= self.cash + 1e-6:
            return {}

        budgets = {
            id(order): self.cash * requirements[id(order)] / total_requirement
            for order in buys
            if requirements[id(order)] > 0
        }
        allocated: dict[int, float] = {}
        for order in buys:
            order_id = id(order)
            _, spend = self._preview_buy_spend(
                order,
                cash_budget=budgets.get(order_id, 0.0),
            )
            allocated[order_id] = spend

        # 连续比例预算经过整手/最低申报数量取整后会留下现金。优先补给当前
        # 完成比例最低的订单；证券代码仅作为稳定的最终并列规则，结果不再
        # 依赖策略 dict 的插入顺序。
        remaining = max(self.cash - sum(allocated.values()), 0.0)
        while remaining > 1e-6:
            candidates = sorted(
                (
                    order
                    for order in buys
                    if requirements[id(order)] > allocated.get(id(order), 0.0) + 1e-6
                ),
                key=lambda order: (
                    allocated.get(id(order), 0.0) / requirements[id(order)],
                    order.code,
                ),
            )
            progressed = False
            for order in candidates:
                order_id = id(order)
                current_spend = allocated.get(order_id, 0.0)
                _, expanded_spend = self._preview_buy_spend(
                    order,
                    cash_budget=current_spend + remaining,
                )
                if expanded_spend > current_spend + 1e-6:
                    allocated[order_id] = expanded_spend
                    remaining -= expanded_spend - current_spend
                    progressed = True
                    break
            if not progressed:
                break
        return allocated

    def _execute_pending_orders(self, day: pd.Timestamp) -> None:
        pending = self._pending_orders.pop(day, [])
        sells = sorted(
            (order for order in pending if order.side == "sell"),
            key=lambda order: order.code,
        )
        buys = sorted(
            (order for order in pending if order.side == "buy"),
            key=lambda order: order.code,
        )
        for order in sells:
            self._execute_sell(order)

        # 隔夜跳空后所有目标买单可能合计超过现金。同比例分配后还要重分配
        # 整手取整留下的余额，否则可能出现明明买得起一手却全部拒单。
        budgets = self._allocate_buy_budgets(buys)
        for order in buys:
            self._execute_buy(order, cash_budget=budgets.get(id(order)))

    @staticmethod
    def _integral_explicit_delivery(value: float, *, action_id: str) -> int:
        """Accept exact whole shares; never invent a fractional-share rounding rule."""
        nearest = round(value)
        tolerance = 16.0 * math.ulp(max(abs(value), 1.0))
        if not math.isfinite(value) or value < 0 or abs(value - nearest) > tolerance:
            raise RuntimeError(
                f"公司行动 {action_id} 产生了分数股 {value!r}；"
                "未提供经证实的零股处理结果，已阻断"
            )
        return int(nearest)

    def _capture_explicit_action_entitlements(self, day: pd.Timestamp) -> None:
        """Freeze record-date closing holdings after all opening orders and marking."""
        if self.corporate_action_mode != "explicit":
            return
        for instruction in self.explicit_corporate_actions:
            if instruction.record_date != day:
                continue
            if instruction.action_id in self._explicit_action_entitlements:
                raise RuntimeError(f"公司行动 {instruction.action_id} 重复登记权益")
            self._explicit_action_entitlements[instruction.action_id] = float(
                self.holdings.get(instruction.code, 0.0)
            )

    def _initialize_fresh_account_entitlements(self, first_session: pd.Timestamp) -> None:
        """Record zero historical ownership only for an explicitly new cash account."""
        initialization = self.explicit_account_initialization
        if initialization is None:
            return
        if first_session != initialization.account_start:
            raise RuntimeError("显式新账户起始日必须是实际首个执行会话")
        if (
            self.cash != initialization.initial_cash
            or self.holdings
            or self.cost_basis
            or self.corporate_action_receivable != 0
            or self.corporate_action_stock_receivable
            or self._explicit_action_entitlements
            or self._explicit_cash_receivables
            or self._explicit_stock_receivables
            or self._pending_orders
            or self.daily_records
            or self.trades
            or self.orders
            or self.corporate_actions
        ):
            raise RuntimeError("显式零权益初始化只允许未运行的新建空仓账户")
        for instruction in sorted(self.explicit_corporate_actions, key=lambda item: item.action_id):
            if instruction.record_date >= first_session:
                continue
            self._explicit_action_entitlements[instruction.action_id] = 0.0
            # Recognition happened before this new account existed. Retain
            # pending payment/delivery dates, but their owned quantity is zero.
            if instruction.ex_date < first_session:
                if (
                    instruction.cash_available_session is not None
                    and instruction.cash_available_session >= first_session
                ):
                    self._explicit_cash_receivables[instruction.action_id] = 0.0
                if (
                    instruction.stock_sellable_session is not None
                    and instruction.stock_sellable_session >= first_session
                ):
                    self._explicit_stock_receivables[instruction.action_id] = 0.0
            self._append_explicit_action_record(
                day=first_session,
                instruction=instruction,
                event_type="prestart_zero_entitlement",
                derivation=initialization.ledger_derivation,
            )

    def _validate_explicit_action_sessions(
        self,
        market_sessions: list[pd.Timestamp],
    ) -> None:
        """Reject event dates that are provably not sessions in the loaded calendar."""
        if self.corporate_action_mode != "explicit" or not self.explicit_corporate_actions:
            return
        if not market_sessions:
            raise RuntimeError("显式公司行动无可验证的交易日历")
        session_set = set(market_sessions)
        first, last = market_sessions[0], market_sessions[-1]
        for instruction in self.explicit_corporate_actions:
            dated_fields = {
                "record_date": instruction.record_date,
                "ex_date": instruction.ex_date,
                "cash_available_session": instruction.cash_available_session,
                "stock_sellable_session": instruction.stock_sellable_session,
            }
            for field_name, value in dated_fields.items():
                if value is not None and first <= value <= last and value not in session_set:
                    raise RuntimeError(
                        f"公司行动 {instruction.action_id} 的 {field_name}={value.date()} "
                        "不在已加载交易日历中"
                    )

    def _append_explicit_action_record(
        self,
        *,
        day: pd.Timestamp,
        instruction: ExplicitCorporateActionInstruction,
        event_type: str,
        cash_adjustment: float = 0.0,
        receivable_adjustment: float = 0.0,
        stock_receivable_adjustment: float = 0.0,
        stock_delivery_adjustment: float = 0.0,
        derivation: str = "explicit_instruction",
    ) -> None:
        self.corporate_actions.append(
            CorporateActionRecord(
                date=day,
                code=instruction.code,
                shares=self._explicit_action_entitlements[instruction.action_id],
                previous_factor=np.nan,
                current_factor=np.nan,
                cash_adjustment=float(cash_adjustment),
                mode="explicit",
                derivation=derivation,
                receivable_adjustment=float(receivable_adjustment),
                action_id=instruction.action_id,
                event_type=event_type,
                source_hash=instruction.source_hash,
                stock_receivable_adjustment=float(stock_receivable_adjustment),
                stock_delivery_adjustment=float(stock_delivery_adjustment),
            )
        )

    def _apply_explicit_corporate_actions(self, day: pd.Timestamp) -> None:
        """Apply only terms present in a validated explicit instruction."""
        if self.corporate_action_mode != "explicit":
            return
        for instruction in self.explicit_corporate_actions:
            if day not in {
                instruction.ex_date,
                instruction.cash_available_session,
                instruction.stock_sellable_session,
            }:
                continue
            if instruction.action_id not in self._explicit_action_entitlements:
                raise RuntimeError(
                    f"公司行动 {instruction.action_id} 在 {day.date()} 执行时缺少"
                    "record-date 收盘权益快照"
                )
            entitled = self._explicit_action_entitlements[instruction.action_id]

            if day == instruction.ex_date and (
                instruction.cash_available_session == day
                or instruction.stock_sellable_session == day
            ):
                # Recognition is intentionally processed first below; same-day
                # payment/delivery then consumes the just-created receivable.
                pass

            if day == instruction.ex_date:
                self._apply_dev_suspended_action_mark(day, instruction)
                cash_receivable = entitled * instruction.net_cash_per_share
                stock_receivable = entitled * instruction.stock_ratio_per_share
                if instruction.stock_ratio_per_share > 0:
                    stock_receivable = float(
                        self._integral_explicit_delivery(
                            stock_receivable,
                            action_id=instruction.action_id,
                        )
                    )
                    self.corporate_action_stock_receivable[instruction.code] = (
                        self.corporate_action_stock_receivable.get(instruction.code, 0.0)
                        + stock_receivable
                    )
                    self._explicit_stock_receivables[instruction.action_id] = stock_receivable
                if instruction.net_cash_per_share > 0:
                    self.corporate_action_receivable += cash_receivable
                    self._explicit_cash_receivables[instruction.action_id] = cash_receivable
                self._append_explicit_action_record(
                    day=day,
                    instruction=instruction,
                    event_type="entitlement_recognized",
                    receivable_adjustment=cash_receivable,
                    stock_receivable_adjustment=stock_receivable,
                )

            if day == instruction.cash_available_session:
                amount = self._explicit_cash_receivables.pop(instruction.action_id, None)
                if amount is None:
                    raise RuntimeError(f"公司行动 {instruction.action_id} 缺少可支付现金应收")
                self.corporate_action_receivable -= amount
                self.cash += amount
                self._append_explicit_action_record(
                    day=day,
                    instruction=instruction,
                    event_type="cash_paid",
                    cash_adjustment=amount,
                    receivable_adjustment=-amount,
                )

            if day == instruction.stock_sellable_session:
                quantity = self._explicit_stock_receivables.pop(instruction.action_id, None)
                if quantity is None:
                    raise RuntimeError(f"公司行动 {instruction.action_id} 缺少可上市股票应收")
                remaining = self.corporate_action_stock_receivable.get(instruction.code, 0.0)
                if quantity > remaining + 16.0 * math.ulp(max(remaining, 1.0)):
                    raise RuntimeError(f"公司行动 {instruction.action_id} 股票应收账户透支")
                new_remaining = max(remaining - quantity, 0.0)
                if new_remaining == 0:
                    self.corporate_action_stock_receivable.pop(instruction.code, None)
                else:
                    self.corporate_action_stock_receivable[instruction.code] = new_remaining
                if quantity > 0:
                    self.holdings[instruction.code] = (
                        self.holdings.get(instruction.code, 0.0) + quantity
                    )
                    self._settlement.record_sellable_delivery(
                        instruction.code,
                        quantity,
                        session=day,
                    )
                self._settlement.snapshot(self.holdings)
                self._append_explicit_action_record(
                    day=day,
                    instruction=instruction,
                    event_type="stock_became_sellable",
                    stock_receivable_adjustment=-quantity,
                    stock_delivery_adjustment=quantity,
                )

    def _validate_dev_suspended_action_references(self) -> None:
        if not self.dev_suspended_action_references:
            return
        if (
            hash_suspended_action_reference_schedule(self.dev_suspended_action_references)
            != self.dev_suspended_action_reference_schedule_hash
        ):
            raise SuspendedActionReferenceError("DEV suspended reference schedule changed")
        session = getattr(self.exchange, "data_session", None)
        if session is not None:
            from src.data_access import DevDataSession

            if (
                type(session) is not DevDataSession
                or session._verified_research_identity() is not None
            ):
                raise SuspendedActionReferenceError(
                    "DEV suspended references cannot authorize formal research execution"
                )
            identity = session.to_manifest_dict()
            if identity != getattr(self.exchange, "data_manifest", None):
                raise SuspendedActionReferenceError("DEV suspended exchange data identity changed")
        else:
            identity = getattr(self.exchange, "data_manifest", None)
        if not isinstance(identity, dict) or "research_data_certification" in identity:
            raise SuspendedActionReferenceError(
                "explicit unverified DEV snapshot identity required"
            )
        days = self._get_trading_days()
        for item in self.dev_suspended_action_references:
            if item.snapshot_id != identity.get(
                "snapshot_id"
            ) or item.manifest_hash != identity.get("manifest_hash"):
                raise SuspendedActionReferenceError("DEV suspended reference snapshot differs")
            if not self.start_date <= item.ex_date <= self.end_date:
                continue
            expected = tuple(day for day in days if item.last_trade_session < day <= item.ex_date)
            if (
                item.last_trade_session not in self._day_positions
                or item.ex_date not in self._day_positions
                or item.suspension_sessions != expected
            ):
                raise SuspendedActionReferenceError(
                    "source suspension must cover every market session"
                )
            previous = self._get_quote_at(item.code, item.last_trade_session)
            if (
                not _matches_quote(previous.get("$close"), item.previous_close)
                or self._market_data_state(previous) is not MarketDataState.ACTIVE
                or not self._valid_number(previous.get("$open"))
                or not self._valid_number(previous.get("$volume"))
            ):
                raise SuspendedActionReferenceError(
                    "last traded close differs from source reference"
                )
            for day in item.suspension_sessions:
                row = self._get_quote_at(item.code, day)
                if (
                    self._market_data_state(row) is not MarketDataState.SUSPENDED
                    or not isinstance(row.get("market_state_known"), (bool, np.bool_))
                    or not bool(row["market_state_known"])
                    or not isinstance(row.get("suspended"), (bool, np.bool_))
                    or not bool(row["suspended"])
                    or any(
                        self._valid_number(row.get(field))
                        for field in ("$open", "$close", "$high", "$low", "$volume")
                    )
                ):
                    raise SuspendedActionReferenceError(
                        "source full-day suspension contradicts actual market state or traded bar"
                    )

    def _apply_dev_suspended_action_mark(
        self, day: pd.Timestamp, instruction: ExplicitCorporateActionInstruction
    ) -> None:
        """Deduct an explicit reference from stale valuation without refreshing its age."""
        exposure = self._has_marked_exposure(instruction.code) or (
            self._explicit_action_entitlements[instruction.action_id] > 0
            and instruction.stock_ratio_per_share > 0
        )
        if not exposure or self._valid_number(
            self._get_quote_at(instruction.code, day).get("$close")
        ):
            return
        reference = self._dev_suspended_references_by_id.get(instruction.action_id)
        if reference is None:
            raise RuntimeError(
                f"{day.date()} {instruction.code} 持仓公司行动缺少当天收盘价；"
                "必须提供显式停牌除息参考估值，禁止现金入账后沿用未除息旧价"
            )
        if instruction.action_id in self._dev_suspended_marks_applied:
            return
        if not reference.matches_action(instruction):
            raise SuspendedActionReferenceError("suspended reference no longer matches action")
        if self._last_valid_close_date.get(instruction.code) != reference.last_trade_session:
            raise SuspendedActionReferenceError(
                "cached stale mark does not use declared last trade"
            )
        if not _matches_quote(
            self._last_valid_close.get(instruction.code), reference.previous_close
        ):
            raise SuspendedActionReferenceError("cached stale close differs from source reference")
        previous = self._mark_price(instruction.code, day)
        self._dev_suspended_marks_applied.add(instruction.action_id)
        current = self._mark_price(instruction.code, day)
        self.corporate_actions.append(
            CorporateActionRecord(
                date=day,
                code=instruction.code,
                shares=self.holdings.get(instruction.code, 0.0),
                previous_factor=np.nan,
                current_factor=np.nan,
                cash_adjustment=0.0,
                mode="explicit",
                previous_close=previous,
                current_pre_close=current,
                action_id=instruction.action_id,
                event_type="dev_suspended_ex_date_mark",
                source_hash=reference.source_hash,
                derivation="quantfactory.dev-suspended-action-reference-schedule.v1:"
                + self.dev_suspended_action_reference_schedule_hash,
            )
        )

    def _validate_dev_factor_revisions(self) -> None:
        if not self.dev_factor_revisions:
            return
        if (
            hash_factor_revision_schedule(self.dev_factor_revisions)
            != self.dev_factor_revision_schedule_hash
        ):
            raise FactorRevisionError("DEV factor revision schedule changed after initialization")
        data_session = getattr(self.exchange, "data_session", None)
        if data_session is not None:
            from src.data_access import DevDataSession

            if (
                type(data_session) is not DevDataSession
                or data_session._verified_research_identity() is not None
            ):
                raise FactorRevisionError(
                    "DEV factor revisions cannot authorize formal research execution"
                )
            identity = data_session.to_manifest_dict()
            if identity != getattr(self.exchange, "data_manifest", None):
                raise FactorRevisionError("DEV revision exchange data identity changed")
        else:
            identity = getattr(self.exchange, "data_manifest", None)
        if not isinstance(identity, dict) or "research_data_certification" in identity:
            raise FactorRevisionError(
                "DEV factor revisions require an explicit unverified snapshot identity"
            )
        for item in self.dev_factor_revisions:
            if item.snapshot_id != identity.get(
                "snapshot_id"
            ) or item.manifest_hash != identity.get("manifest_hash"):
                raise FactorRevisionError("DEV factor revision and actual exchange snapshot differ")
            if not self.start_date <= item.session <= self.end_date:
                continue
            verify_factor_revision_quotes(
                item,
                previous_session=self._previous_trading_day(item.session),
                previous_quote=self._get_quote_at(item.code, item.previous_session),
                current_quote=self._get_quote_at(item.code, item.session),
            )

    def _apply_corporate_actions(self, day: pd.Timestamp) -> None:
        """用前收盘与复权因子变化给隔夜持仓记现金等价调整。

        优先使用 ``上一有效收盘 - 当日除权口径前收``。该差额在开盘前已知，
        也能过滤 adj_factor 四位小数修订造成、但前收未变化的伪事件。旧数据若
        没有可靠前收，仅对显著因子变化使用因子比回退。

        该模式不能区分现金分红、送转和配股；接入逐事件权益分派数据后应替换
        为精确的现金/股数登记。
        """
        if self.corporate_action_mode == "none" or not self.holdings:
            return
        previous_day = self._previous_trading_day(day)
        if previous_day is None:
            return

        for code, shares in list(self.holdings.items()):
            if shares <= 0:
                continue
            previous_quote = self._get_quote_at(code, previous_day)
            current_quote = self._get_quote_at(code, day)
            previous_factor = previous_quote.get("$factor", np.nan)
            current_factor = current_quote.get("$factor", np.nan)
            if not self._valid_number(previous_factor) or not self._valid_number(current_factor):
                continue
            ratio = float(current_factor) / float(previous_factor)
            factor_change = ratio - 1.0
            revision = self._dev_factor_revisions_by_key.get((code, day))
            if self.corporate_action_mode == "explicit" and revision is not None:
                verify_factor_revision_quotes(
                    revision,
                    previous_session=previous_day,
                    previous_quote=previous_quote,
                    current_quote=current_quote,
                )
                self.corporate_actions.append(
                    CorporateActionRecord(
                        date=day,
                        code=code,
                        shares=float(shares),
                        previous_factor=float(previous_factor),
                        current_factor=float(current_factor),
                        cash_adjustment=0.0,
                        mode="explicit",
                        previous_close=float(previous_quote["$close"]),
                        current_pre_close=float(current_quote["$pre_close"]),
                        action_id="dev-factor-revision:" + revision.instruction_hash,
                        event_type="source_factor_revision",
                        source_hash=revision.source_hash,
                        derivation="quantfactory.dev-factor-revision-schedule.v1:"
                        + self.dev_factor_revision_schedule_hash,
                    )
                )
                continue
            if abs(factor_change) <= 1e-7:
                continue

            if self.corporate_action_mode == "explicit":
                matched = any(
                    instruction.code == code and instruction.ex_date == day
                    for instruction in self.explicit_corporate_actions
                )
                if not matched:
                    raise RuntimeError(
                        f"{day.strftime('%Y-%m-%d')} {code} 检测到复权因子变化，"
                        "但显式公司行动日程无对应事件"
                    )
                continue

            previous_close = previous_quote.get("$close", np.nan)
            if not self._valid_number(previous_close):
                previous_close = self._last_valid_close.get(code, np.nan)
            current_pre_close = current_quote.get("$pre_close", np.nan)

            derivation = ""
            cash_per_share = np.nan
            has_reliable_pre_close = self._valid_number(previous_close) and self._valid_number(
                current_pre_close
            )
            if self.corporate_action_mode == "strict":
                # A price reconstructed from the same factor cannot independently
                # prove that the factor change is merely a harmless revision.
                observed = current_quote.get("pre_close_observed", True)
                derived = current_quote.get("pre_close_derived", False)
                has_reliable_pre_close = (
                    has_reliable_pre_close
                    and not pd.isna(observed)
                    and bool(observed)
                    and not pd.isna(derived)
                    and not bool(derived)
                )
            if has_reliable_pre_close:
                implied_adjustment = float(previous_close) - float(current_pre_close)
                # 半个价格档位以上才视为真实的除权差异。
                if abs(implied_adjustment) >= 0.005 - 1e-12:
                    cash_per_share = implied_adjustment
                    derivation = "pre_close_adjustment"
                else:
                    # 官方前收明确没有除权价差时，因子变化只是数据修订，不能再
                    # 用因子比例伪造一笔现金流。
                    continue

            # Strict mode cannot reuse DEMO's small-change heuristic to call
            # an unobserved reference price a harmless factor revision.
            if self.corporate_action_mode == "strict":
                raise RuntimeError(
                    f"{day.strftime('%Y-%m-%d')} {code} 检测到公司行动，但当前只有复权因子，"
                    "无法区分现金分红、送转和配股；请接入逐事件权益分派数据，"
                    "或显式选择 factor_receivable 近似"
                )

            if not np.isfinite(cash_per_share):
                # 没有可靠前收时才使用低置信度回退；0.1% 以下的变化通常是
                # 四位小数 adj_factor 的数据修订，不应伪造现金流。
                if abs(factor_change) < 0.001:
                    continue
                if self._valid_number(current_pre_close):
                    cash_per_share = float(current_pre_close) * factor_change
                elif self._valid_number(previous_close):
                    cash_per_share = float(previous_close) * (1.0 - 1.0 / ratio)
                else:
                    continue
                derivation = "factor_ratio_fallback"

            cash_adjustment = float(shares) * float(cash_per_share)
            if not np.isfinite(cash_adjustment):
                continue
            # 缺少逐事件派息日时，不能假设除息日开盘前现金已经到账。将近似
            # 权益记为不可交易应收项，保留 NAV，但不让它为买单融资。
            self.corporate_action_receivable += cash_adjustment
            self.corporate_actions.append(
                CorporateActionRecord(
                    date=day,
                    code=code,
                    shares=float(shares),
                    previous_factor=float(previous_factor),
                    current_factor=float(current_factor),
                    cash_adjustment=0.0,
                    mode=self.corporate_action_mode,
                    previous_close=(
                        float(previous_close) if self._valid_number(previous_close) else np.nan
                    ),
                    current_pre_close=(
                        float(current_pre_close)
                        if self._valid_number(current_pre_close)
                        else np.nan
                    ),
                    derivation=derivation,
                    receivable_adjustment=cash_adjustment,
                )
            )

    def _day_record(self, day: pd.Timestamp) -> None:
        """在开盘订单处理完毕后记录当日收盘状态。"""
        settlement = self._settlement.snapshot(self.holdings)
        nav = self._nav(day)
        position_value = self._position_value(day)
        other_assets = self._stock_receivable_value(day)
        liabilities = 0.0
        expected_nav = math.fsum(
            (
                float(self.cash),
                position_value,
                float(self.corporate_action_receivable),
                other_assets,
                -liabilities,
            )
        )
        accounting_residual = float(nav - expected_nav)
        # This is an IEEE-754 rounding allowance, not a market/accounting
        # assumption.  Any economically meaningful discrepancy remains fatal.
        accounting_tolerance = 16.0 * math.ulp(max(abs(nav), abs(expected_nav), 1.0))
        accounting_invariant_passed = math.isfinite(accounting_residual) and (
            abs(accounting_residual) <= accounting_tolerance
        )
        if not accounting_invariant_passed:
            raise RuntimeError(
                "账户恒等式失败: NAV != cash + positions + receivables "
                f"- liabilities (date={day.date()}, residual={accounting_residual})"
            )
        corporate_action_cash = sum(
            event.cash_adjustment for event in self.corporate_actions if event.date == day
        )
        corporate_action_receivable_change = sum(
            event.receivable_adjustment for event in self.corporate_actions if event.date == day
        )
        corporate_action_stock_receivable_change = sum(
            event.stock_receivable_adjustment
            for event in self.corporate_actions
            if event.date == day
        )
        stale_mark_holdings = 0
        unknown_market_state_holdings = 0
        for code, shares in self.holdings.items():
            if shares <= 0:
                continue
            quote = self._get_quote_at(code, day)
            if not self._valid_number(quote.get("$close", np.nan)):
                stale_mark_holdings += 1
            try:
                state = self._market_data_state(quote)
            except ValueError:
                state = None
            state_known = quote.get("market_state_known")
            if state in {
                MarketDataState.UNKNOWN_NO_QUOTE,
                MarketDataState.UNKNOWN_NO_OPEN,
                MarketDataState.INVALID_NO_CLOSE,
            } or (state is not None and not bool(state_known)):
                unknown_market_state_holdings += 1

        record = {
            "date": day,
            "cash": self.cash,
            "nav": nav,
            "position_value": position_value,
            "other_assets": other_assets,
            "liabilities": liabilities,
            "accounting_expected_nav": expected_nav,
            "accounting_residual": accounting_residual,
            "accounting_tolerance": accounting_tolerance,
            "accounting_invariant_passed": accounting_invariant_passed,
            "n_holdings": len([s for s in self.holdings.values() if s > 0]),
            "n_stale_mark_holdings": stale_mark_holdings,
            "n_unknown_market_state_holdings": unknown_market_state_holdings,
            # Fix each row's numeric type at its own cutoff. Otherwise a later
            # dividend upcasts a pandas column and changes earlier ledger bytes.
            "corporate_action_cash": float(corporate_action_cash),
            "corporate_action_receivable_change": float(corporate_action_receivable_change),
            "corporate_action_receivable": self.corporate_action_receivable,
            "corporate_action_stock_receivable_change": float(
                corporate_action_stock_receivable_change
            ),
            "corporate_action_stock_receivable_shares": math.fsum(
                self.corporate_action_stock_receivable.values()
            ),
            "corporate_action_stock_receivable_value": other_assets,
            "total_position_shares": settlement.total_shares,
            "sellable_shares": settlement.sellable_shares,
            "frozen_shares": settlement.frozen_shares,
            "settlement_invariant_passed": True,
        }
        universe = self._universe_snapshot(day)
        if universe is not None:
            outside_holdings = sum(
                shares > 0 and code not in universe.members
                for code, shares in self.holdings.items()
            )
            record.update(
                {
                    "universe_effective_date": universe.effective_date,
                    "universe_size": len(universe.members),
                    "universe_snapshot_age_calendar_days": (
                        day.normalize() - universe.effective_date
                    ).days,
                    "n_holdings_outside_universe": int(outside_holdings),
                }
            )
        self.daily_records.append(record)
        # 持仓快照
        snap = {
            "date": day,
            "cash": self.cash,
            "corporate_action_receivable": self.corporate_action_receivable,
            "corporate_action_stock_receivable_value": other_assets,
            "nav": nav,
        }
        for code, shares in self.holdings.items():
            if shares <= 0:
                continue
            close = self._mark_price(code, day)
            snap[f"shares_{code}"] = shares
            snap[f"value_{code}"] = shares * close
            position = next(item for item in settlement.positions if item.code == code)
            snap[f"sellable_{code}"] = position.sellable_shares
            snap[f"frozen_{code}"] = position.frozen_shares
        self.holdings_records.append(snap)

    def _get_strategy_history(self) -> pd.DataFrame:
        if self._strategy_history is None:
            history = self._get_history().copy()
            if self.use_adjusted_signal_prices:
                for field in ("open", "high", "low", "close", "pre_close"):
                    adjusted = f"$adj_{field}"
                    raw = f"${field}"
                    if adjusted in history.columns and raw in history.columns:
                        history[f"$raw_{field}"] = history[raw]
                        history[raw] = history[adjusted]
            self._strategy_history = history
        return self._strategy_history

    def _build_history_slice(self, day: pd.Timestamp) -> pd.DataFrame:
        """构造到 day 为止的历史行情（用于策略）。"""
        qf = self._get_strategy_history()
        history = qf[qf.index.get_level_values("datetime") <= day]
        universe = self._universe_snapshot(day)
        if universe is not None:
            history = history[
                history.index.get_level_values("instrument").astype(str).isin(universe.members)
            ]
        return history

    def _validate_target_weights(self, target) -> dict[str, float]:
        if not isinstance(target, dict):
            raise TypeError(f"策略目标必须是 dict，实际为 {type(target).__name__}")
        validated: dict[str, float] = {}
        known_codes = set(self._get_history().index.get_level_values("instrument").astype(str))
        for code, weight in target.items():
            if not isinstance(code, str):
                raise TypeError(f"证券代码必须是 str，实际为 {type(code).__name__}")
            if code not in known_codes:
                raise ValueError(f"策略返回了行情池之外的证券代码: {code}")
            if not isinstance(weight, Real) or not np.isfinite(weight):
                raise ValueError(f"{code} 的权重不是有限数值: {weight!r}")
            value = float(weight)
            if value < 0 or value > 1:
                raise ValueError(f"{code} 的权重超出 [0, 1]: {value}")
            validated[code] = value
        total = sum(validated.values())
        if total > 1.0 + 1e-8:
            raise ValueError(f"目标权重之和超过 1.0: {total:.8f}")
        return validated

    def _assert_target_in_universe(self, target, signal_day: pd.Timestamp) -> None:
        universe = self._universe_snapshot(signal_day)
        if universe is None:
            return
        if not isinstance(target, dict):
            raise TypeError(f"策略目标必须是 dict，实际为 {type(target).__name__}")
        for code, weight in target.items():
            if not isinstance(code, str):
                raise TypeError(f"证券代码必须是 str，实际为 {type(code).__name__}")
            if not isinstance(weight, Real) or not np.isfinite(weight):
                raise ValueError(f"{code} 的权重不是有限数值: {weight!r}")
            if float(weight) > 0 and code not in universe.members:
                raise ValueError(
                    f"策略在 {signal_day.date()} 返回了指数当日成分之外的正权重: {code}"
                )

    def _queue_rebalance(
        self,
        signal_day: pd.Timestamp,
        execution_day: pd.Timestamp,
        target_w: dict[str, float],
    ) -> None:
        nav = self._nav(signal_day)
        desired: dict[str, int] = {}
        for code, weight in target_w.items():
            if weight <= 0:
                desired[code] = 0
                continue
            mark = self._mark_price(code, signal_day)
            if mark <= 0:
                continue
            target_value = nav * weight
            desired[code] = self._adjust_buy_quantity(
                code,
                int(target_value / mark),
            )

        for code, current_shares in list(self.holdings.items()):
            if current_shares <= 0:
                continue
            target_shares = desired.get(code, 0)
            if target_shares < current_shares:
                self._pending_orders[execution_day].append(
                    PendingOrder(
                        submitted_date=signal_day,
                        execution_date=execution_day,
                        code=code,
                        side="sell",
                        desired_shares=int(current_shares - target_shares),
                    )
                )

        for code, target_shares in desired.items():
            if target_shares <= 0:
                continue
            current_shares = self.holdings.get(code, 0)
            if target_shares > current_shares:
                self._pending_orders[execution_day].append(
                    PendingOrder(
                        submitted_date=signal_day,
                        execution_date=execution_day,
                        code=code,
                        side="buy",
                        desired_shares=int(target_shares - current_shares),
                    )
                )

    def run(self) -> BacktestResult:
        """运行完整回测；最后一日不生成无法执行的订单。"""
        return self._run(close_execution_session=None)

    def run_to_close(
        self,
        *,
        execution_session: str | pd.Timestamp,
        strategy_artifact_hash: str,
    ) -> tuple[BacktestResult, FrozenCloseDecision]:
        """Replay through ``end_date`` and freeze its next-session order intent.

        The exchange must not contain quote rows after ``end_date``.  The
        explicitly supplied execution session is only an order label here;
        no quote, limit, suspension, or volume field from that session is read.
        The forward ledger independently proves SSE adjacency when replaying it.
        """
        execution_day = pd.Timestamp(execution_session)
        if pd.isna(execution_day) or execution_day != execution_day.normalize():
            raise ValueError("execution_session 必须是无盘中时刻的日期")
        if (
            not isinstance(strategy_artifact_hash, str)
            or len(strategy_artifact_hash) != 64
            or any(character not in "0123456789abcdef" for character in strategy_artifact_hash)
        ):
            raise ValueError("strategy_artifact_hash 必须是小写 SHA-256")
        result = self._run(
            close_execution_session=execution_day,
            strategy_artifact_hash=strategy_artifact_hash,
        )
        if self._frozen_close_decision is None:
            raise RuntimeError("收盘决策未生成")
        return result, self._frozen_close_decision

    def run_forward_replay(
        self,
        frozen_decision: FrozenCloseDecision,
    ) -> tuple[BacktestResult, RunnerForwardReplay]:
        """Reproduce a frozen close decision and execute it in the same kernel.

        This is intentionally a full deterministic rerun from the original
        ``start_date``.  It proves the signal-day ledger hash and theoretical
        orders before observing the execution outcome.
        """
        if not isinstance(frozen_decision, FrozenCloseDecision):
            raise TypeError("frozen_decision 必须是 FrozenCloseDecision")
        result = self._run(
            close_execution_session=None,
            strategy_artifact_hash=frozen_decision.strategy_artifact_hash,
            expected_frozen_decision=frozen_decision,
        )
        if self._runner_forward_replay is None:
            raise RuntimeError("Runner forward replay 未生成")
        return result, self._runner_forward_replay

    def _run(
        self,
        *,
        close_execution_session: pd.Timestamp | None,
        strategy_artifact_hash: str | None = None,
        expected_frozen_decision: FrozenCloseDecision | None = None,
    ) -> BacktestResult:
        """运行共享内核，可选在末日收盘冻结下一日意图。"""
        if self._has_run:
            raise RuntimeError("同一个 DailyBacktestRunner 实例不能重复运行")
        self._has_run = True
        if close_execution_session is not None and expected_frozen_decision is not None:
            raise ValueError("收盘冻结与 forward replay 模式不能同时启用")
        if close_execution_session is not None:
            quote_days = pd.DatetimeIndex(self.exchange.quote_df.index.get_level_values("datetime"))
            if len(quote_days) and quote_days.max().normalize() > self.end_date.normalize():
                raise ValueError("收盘决策模式禁止 exchange 预先物化信号日之后的行情")
        if expected_frozen_decision is not None:
            self._validate_forward_replay_identity(expected_frozen_decision)
        self._validate_universe_coverage()
        self._validate_factor_data()
        self._validate_dev_factor_revisions()
        self._validate_dev_suspended_action_references()
        days = self._get_trading_days()
        self._validate_explicit_action_sessions(days)
        days = [d for d in days if self.start_date <= d <= self.end_date]
        logger.info(f"回测区间: {self.start_date} ~ {self.end_date}, 共 {len(days)} 个交易日")

        if not days:
            if close_execution_session is not None:
                raise ValueError("收盘决策模式缺少信号日行情")
            return self._make_result()
        self._initialize_fresh_account_entitlements(days[0])
        if (
            close_execution_session is not None
            and days[-1].normalize() != self.end_date.normalize()
        ):
            raise ValueError("收盘决策模式的 end_date 必须是有行情的信号交易日")
        if expected_frozen_decision is not None:
            signal_day = expected_frozen_decision.signal_session.normalize()
            execution_day = expected_frozen_decision.execution_session.normalize()
            try:
                signal_position = days.index(signal_day)
            except ValueError as exc:
                raise ValueError("forward replay 缺少冻结 signal_session") from exc
            if signal_position + 1 >= len(days) or days[signal_position + 1] != execution_day:
                raise ValueError("forward replay signal/execution 必须是相邻回测交易日")
            if execution_day != days[-1] or execution_day != self.end_date.normalize():
                raise ValueError("forward replay 必须精确结束于 execution_session")

        close_target: dict[str, float] | None = None
        close_action = "NO_REBALANCE"
        replay_prefix_verified = False

        for i, day in enumerate(days):
            self._current_day = day
            # 1. 上一交易日买入的 A 股在当日开盘前解冻为可卖。
            self._settlement.begin_session(day)
            self._settlement.snapshot(self.holdings)
            # 2. 显式权益的除权、到账、股份上市均在该日开盘前记账。
            self._apply_explicit_corporate_actions(day)
            # 3. 公司行为属于隔夜持仓，必须先于当日开盘新订单处理。
            self._apply_corporate_actions(day)
            # 4. 执行昨日收盘后产生的订单；此时只读取开盘可知信息。
            self._execute_pending_orders(day)
            # 5. 当日收盘估值。
            self._day_record(day)
            # 6. 权益登记以记录日收盘持仓为准，不可在开盘前拍快照。
            self._capture_explicit_action_entitlements(day)

            # 普通回测的最后一天没有 T+1 可成交，跳过订单提交。
            # 收盘决策模式只将订单冻结到显式日期，绝不读取该日行情。
            is_last_day = i == len(days) - 1
            if is_last_day and close_execution_session is None:
                continue
            execution_day = close_execution_session if is_last_day else days[i + 1]
            if execution_day is None or execution_day <= day:
                raise ValueError("execution_session 必须晚于信号日")

            # 7. 收盘后用截至当日的数据生成下一交易日订单。
            history = self._build_history_slice(day)
            target_w = self.strategy.generate_target(
                trade_date=day,
                current_holdings=dict(self.holdings),
                history=history,
                cash=self.cash,
            )
            if target_w is None:
                if is_last_day:
                    close_target = {}
                if (
                    expected_frozen_decision is not None
                    and day.normalize() == expected_frozen_decision.signal_session.normalize()
                ):
                    self._verify_forward_replay_prefix(
                        expected_frozen_decision,
                        strategy_action="NO_REBALANCE",
                        target_weights={},
                    )
                    replay_prefix_verified = True
                continue
            if self.strict_target_validation:
                target_w = self._validate_target_weights(target_w)
            self._assert_target_in_universe(target_w, day)
            self._queue_rebalance(day, execution_day, target_w)
            if is_last_day:
                close_target = dict(target_w)
                close_action = "REBALANCE"
            if (
                expected_frozen_decision is not None
                and day.normalize() == expected_frozen_decision.signal_session.normalize()
            ):
                self._verify_forward_replay_prefix(
                    expected_frozen_decision,
                    strategy_action="REBALANCE",
                    target_weights=target_w,
                )
                replay_prefix_verified = True

        result = self._make_result()
        if close_execution_session is not None:
            self._frozen_close_decision = self._build_frozen_close_decision(
                signal_session=days[-1],
                execution_session=close_execution_session,
                strategy_artifact_hash=strategy_artifact_hash,
                strategy_action=close_action,
                target_weights=close_target or {},
                predecision_ledger_hash=result.ledger_hash,
            )
        if expected_frozen_decision is not None:
            if not replay_prefix_verified:
                raise RuntimeError("forward replay 未经过冻结 signal_session")
            manifest = self.exchange.data_manifest
            replay_data_snapshot = {
                "snapshot_id": manifest["snapshot_id"],
                "manifest_hash": manifest["manifest_hash"],
                "authorized_window": dict(manifest["authorized_window"]),
                "sealed_data_bound": True,
            }
            replay_body = {
                "schema_version": "quantfactory.runner-forward-replay.v1",
                "runner_close_decision_hash": expected_frozen_decision.decision_hash,
                "signal_session": expected_frozen_decision.signal_session.date().isoformat(),
                "execution_session": expected_frozen_decision.execution_session.date().isoformat(),
                "predecision_ledger_hash": expected_frozen_decision.predecision_ledger_hash,
                "data_snapshot": replay_data_snapshot,
                "m2_ledger": result.ledger_payload,
            }
            self._runner_forward_replay = RunnerForwardReplay(
                runner_close_decision_hash=expected_frozen_decision.decision_hash,
                signal_session=expected_frozen_decision.signal_session,
                execution_session=expected_frozen_decision.execution_session,
                predecision_ledger_hash=expected_frozen_decision.predecision_ledger_hash,
                data_snapshot=replay_data_snapshot,
                m2_ledger=result.ledger_payload,
                replay_hash=_hash_canonical_json(replay_body),
            )
        return result

    def _validate_forward_replay_identity(self, decision: FrozenCloseDecision) -> None:
        if self.start_date.normalize() > decision.signal_session.normalize():
            raise ValueError("forward replay start_date 晚于冻结 signal_session")
        if self.end_date.normalize() != decision.execution_session.normalize():
            raise ValueError("forward replay end_date 必须等于冻结 execution_session")
        manifest = getattr(self.exchange, "data_manifest", None)
        if not isinstance(manifest, dict):
            raise TypeError("forward replay exchange 缺少 sealed data_manifest")
        window = manifest.get("authorized_window")
        if not isinstance(window, dict):
            raise TypeError("forward replay data_manifest 缺少 authorized_window")
        snapshot_id = manifest.get("snapshot_id")
        if not isinstance(snapshot_id, str) or not snapshot_id:
            raise ValueError("forward replay data_manifest.snapshot_id 无效")
        _strict_sha256(manifest.get("manifest_hash"), "forward replay manifest_hash")
        replay_start = _strict_daily_timestamp(window.get("start"), "replay authorized start")
        frozen_start = _strict_daily_timestamp(
            decision.authorized_window_start,
            "frozen authorized start",
        )
        if (
            replay_start > frozen_start
            or window.get("end") != decision.execution_session.date().isoformat()
        ):
            raise ValueError("forward replay 数据窗口未覆盖冻结输入或未结束于 execution_session")

    def _verify_forward_replay_prefix(
        self,
        decision: FrozenCloseDecision,
        *,
        strategy_action: str,
        target_weights: dict[str, float],
    ) -> None:
        if strategy_action != decision.strategy_action:
            raise ValueError("forward replay 策略动作与冻结决策不一致")
        normalized_target = tuple(
            sorted((code, float(weight)) for code, weight in target_weights.items())
        )
        if normalized_target != decision.target_weights:
            raise ValueError("forward replay 目标权重与冻结决策不一致")
        pending = tuple(
            FrozenTheoreticalOrder(
                code=item.code,
                side=item.side,
                desired_shares=item.desired_shares,
            )
            for item in sorted(
                self._pending_orders.get(decision.execution_session, ()),
                key=lambda item: (item.code, item.side),
            )
            if item.submitted_date.normalize() == decision.signal_session.normalize()
        )
        if pending != decision.theoretical_orders:
            raise ValueError("forward replay 理论订单与冻结决策不一致")
        prefix_payload = self._build_current_ledger_payload(
            end_date=decision.signal_session,
        )
        prefix_hash = hash_backtest_ledger_payload(prefix_payload)
        if prefix_hash != decision.predecision_ledger_hash:
            raise ValueError("forward replay 收盘前账本 hash 与冻结决策不一致")

    def _build_current_ledger_payload(self, *, end_date: pd.Timestamp) -> dict[str, object]:
        daily = (
            pd.DataFrame(self.daily_records).set_index("date")
            if self.daily_records
            else pd.DataFrame()
        )
        return build_backtest_ledger_payload(
            daily=daily,
            init_cash=self.init_cash,
            start_date=self.start_date,
            end_date=end_date,
            cost_config=self.cost_cfg,
            corporate_action_mode=self.corporate_action_mode,
            use_adjusted_signal_prices=self.use_adjusted_signal_prices,
            holdings=self.holdings_records,
            trades=self.trades,
            orders=self.orders,
            corporate_actions=self.corporate_actions,
            corporate_action_schedule_hash=self.corporate_action_schedule_hash,
        )

    def _build_frozen_close_decision(
        self,
        *,
        signal_session: pd.Timestamp,
        execution_session: pd.Timestamp,
        strategy_artifact_hash: str | None,
        strategy_action: str,
        target_weights: dict[str, float],
        predecision_ledger_hash: str,
    ) -> FrozenCloseDecision:
        if strategy_artifact_hash is None:
            raise RuntimeError("收盘决策缺少 strategy artifact 身份")
        pending = tuple(
            FrozenTheoreticalOrder(
                code=item.code,
                side=item.side,
                desired_shares=item.desired_shares,
            )
            for item in sorted(
                self._pending_orders.get(execution_session, ()),
                key=lambda item: (item.code, item.side),
            )
        )
        snapshot_id: str | None = None
        manifest_hash: str | None = None
        authorized_start: str | None = None
        authorized_end: str | None = None
        manifest = getattr(self.exchange, "data_manifest", None)
        if isinstance(manifest, dict):
            window = manifest.get("authorized_window")
            if isinstance(window, dict):
                snapshot_id = manifest.get("snapshot_id")
                manifest_hash = manifest.get("manifest_hash")
                authorized_start = window.get("start")
                authorized_end = window.get("end")
                if not isinstance(snapshot_id, str):
                    snapshot_id = None
                if not isinstance(manifest_hash, str):
                    manifest_hash = None
                if not isinstance(authorized_start, str):
                    authorized_start = None
                if not isinstance(authorized_end, str):
                    authorized_end = None
        sealed_data_bound = bool(
            snapshot_id
            and manifest_hash
            and len(manifest_hash) == 64
            and authorized_end == signal_session.date().isoformat()
        )
        body = {
            "schema_version": "quantfactory.runner-close-decision.v1",
            "signal_session": signal_session.date().isoformat(),
            "execution_session": execution_session.date().isoformat(),
            "strategy_artifact_hash": strategy_artifact_hash,
            "strategy_action": strategy_action,
            "target_weights": dict(sorted(target_weights.items())),
            "theoretical_orders": [item.to_dict() for item in pending],
            "predecision_ledger_hash": predecision_ledger_hash,
            "data_snapshot": {
                "snapshot_id": snapshot_id,
                "manifest_hash": manifest_hash,
                "authorized_window": {
                    "start": authorized_start,
                    "end": authorized_end,
                },
                "sealed_data_bound": sealed_data_bound,
            },
        }
        decision_hash = hashlib.sha256(
            json.dumps(
                body,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        return FrozenCloseDecision(
            signal_session=signal_session,
            execution_session=execution_session,
            strategy_artifact_hash=strategy_artifact_hash,
            strategy_action=strategy_action,
            target_weights=tuple(sorted(target_weights.items())),
            theoretical_orders=pending,
            predecision_ledger_hash=predecision_ledger_hash,
            snapshot_id=snapshot_id,
            manifest_hash=manifest_hash,
            authorized_window_start=authorized_start,
            authorized_window_end=authorized_end,
            sealed_data_bound=sealed_data_bound,
            decision_hash=decision_hash,
        )

    def _make_result(self) -> BacktestResult:
        """汇总结果。"""
        daily = (
            pd.DataFrame(self.daily_records).set_index("date")
            if self.daily_records
            else pd.DataFrame()
        )

        if daily.empty:
            ledger_payload = build_backtest_ledger_payload(
                daily=daily,
                init_cash=self.init_cash,
                start_date=self.start_date,
                end_date=self.end_date,
                cost_config=self.cost_cfg,
                corporate_action_mode=self.corporate_action_mode,
                use_adjusted_signal_prices=self.use_adjusted_signal_prices,
                holdings=self.holdings_records,
                trades=self.trades,
                orders=self.orders,
                corporate_actions=self.corporate_actions,
                corporate_action_schedule_hash=self.corporate_action_schedule_hash,
            )
            return BacktestResult(
                init_cash=self.init_cash,
                final_value=self.cash,
                total_return=0,
                annual_return=0,
                max_drawdown=0,
                sharpe=0,
                n_trades=0,
                n_buy=0,
                n_sell=0,
                total_commission=0,
                total_stamp_tax=0,
                total_transfer_fee=0,
                total_impact_cost=0,
                total_corporate_action_cash=0,
                total_corporate_action_receivable=0,
                corporate_action_schedule_hash=self.corporate_action_schedule_hash,
                n_days=0,
                start_date=self.start_date,
                end_date=self.end_date,
                universe_diagnostics=self._make_universe_diagnostics(daily),
                ledger_hash=hash_backtest_ledger_payload(ledger_payload),
                ledger_payload=ledger_payload,
            )

        nav_series = daily["nav"]
        # 与 HTML/评价层使用同一套年化、无风险利率和交易日口径。
        from src.evaluation.metrics import compute_metrics

        metrics = compute_metrics(nav_series, trades=self.trades)

        n_buy = sum(1 for t in self.trades if t.side == "buy")
        n_sell = sum(1 for t in self.trades if t.side == "sell")
        # holdings 还原成 list of dict，含 date 字段
        holdings_list = []
        for rec in self.holdings_records:
            d = rec.get("date")
            if hasattr(d, "strftime"):
                rec_copy = {**rec, "date": d.strftime("%Y-%m-%d")}
            else:
                rec_copy = rec
            holdings_list.append(rec_copy)
        ledger_payload = build_backtest_ledger_payload(
            daily=daily,
            init_cash=self.init_cash,
            start_date=self.start_date,
            end_date=self.end_date,
            cost_config=self.cost_cfg,
            corporate_action_mode=self.corporate_action_mode,
            use_adjusted_signal_prices=self.use_adjusted_signal_prices,
            holdings=self.holdings_records,
            trades=self.trades,
            orders=self.orders,
            corporate_actions=self.corporate_actions,
            corporate_action_schedule_hash=self.corporate_action_schedule_hash,
        )
        return BacktestResult(
            init_cash=self.init_cash,
            final_value=nav_series.iloc[-1],
            total_return=metrics.total_return,
            annual_return=metrics.annual_return,
            max_drawdown=metrics.max_drawdown,
            sharpe=metrics.sharpe,
            n_trades=len(self.trades),
            n_buy=n_buy,
            n_sell=n_sell,
            total_commission=sum(t.commission for t in self.trades),
            total_stamp_tax=sum(t.stamp_tax for t in self.trades),
            total_transfer_fee=sum(t.transfer_fee for t in self.trades),
            total_impact_cost=sum(t.impact_cost for t in self.trades),
            total_corporate_action_cash=sum(
                event.cash_adjustment for event in self.corporate_actions
            ),
            total_corporate_action_receivable=sum(
                event.receivable_adjustment for event in self.corporate_actions
            ),
            corporate_action_schedule_hash=self.corporate_action_schedule_hash,
            n_days=len(daily),
            start_date=nav_series.index[0],
            end_date=nav_series.index[-1],
            daily=daily,
            holdings=holdings_list,
            trades=self.trades,
            orders=self.orders,
            corporate_actions=self.corporate_actions,
            universe_diagnostics=self._make_universe_diagnostics(daily),
            ledger_hash=hash_backtest_ledger_payload(ledger_payload),
            ledger_payload=ledger_payload,
        )

    @staticmethod
    def _canonical_ledger_value(value):
        return _canonical_ledger_value(value)

    def _compute_ledger_hash(self, daily: pd.DataFrame) -> str:
        return compute_backtest_ledger_hash(
            daily=daily,
            init_cash=self.init_cash,
            start_date=self.start_date,
            end_date=self.end_date,
            cost_config=self.cost_cfg,
            corporate_action_mode=self.corporate_action_mode,
            use_adjusted_signal_prices=self.use_adjusted_signal_prices,
            holdings=self.holdings_records,
            trades=self.trades,
            orders=self.orders,
            corporate_actions=self.corporate_actions,
            corporate_action_schedule_hash=self.corporate_action_schedule_hash,
        )

    def _make_universe_diagnostics(self, daily: pd.DataFrame) -> dict[str, object]:
        if self.point_in_time_universe is None:
            return {"mode": "static_pool"}
        diagnostics = self.point_in_time_universe.diagnostics()
        diagnostics.update(
            {
                "execution_membership_rule": (
                    "listing lifecycle required on signal and execution dates"
                    if self._requires_execution_membership
                    else "opening buy eligibility uses latest index_weight.trade_date "
                    "<= order submitted/signal date"
                ),
                "outside_universe_buy_rejections": sum(
                    order.side == "buy" and order.reason == "outside_index_universe"
                    for order in self.orders
                ),
                "execution_day_membership_change_buys": sum(
                    order.side == "buy"
                    and "execution_day_outside_index_universe" in order.reason.split(",")
                    for order in self.orders
                ),
                "max_snapshot_age_calendar_days": (
                    int(daily["universe_snapshot_age_calendar_days"].max())
                    if not daily.empty and "universe_snapshot_age_calendar_days" in daily
                    else None
                ),
                "max_holdings_outside_universe": (
                    int(daily["n_holdings_outside_universe"].max())
                    if not daily.empty and "n_holdings_outside_universe" in daily
                    else 0
                ),
            }
        )
        return diagnostics
