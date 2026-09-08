"""FileFeatureExchange - 自定义 Qlib Exchange。

继承 qlib.backtest.exchange.Exchange，覆盖 get_quote_from_qlib()，
完全不走 D.features / joblib，直接从我们自己的 quote_provider 读数据。

继续复用 Qlib 的 Order / Account / Position / NumpyQuote / deal_order() / 成本 / 成交量限制。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

import pandas as pd
from loguru import logger

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from qlib.backtest.exchange import Exchange

from src.backtest.a_share_rules import (
    MarketDataState,
    _load_stock_basic,
    _load_trading_calendar,
    compute_limit_flags,
)
from src.backtest.quote_provider import FileQuoteProvider
from src.data_access import DataAccessDenied, DateWindow, DevDataSession
from src.data_layer.suspensions import load_sealed_suspension_schedule


def _authorized_raw_table_parts(
    data_session: DevDataSession,
    raw_root: Path,
    table: str,
) -> tuple[Path, ...]:
    """列出并逐个授权 legacy/all 或 snapshot/request Parquet 对象。"""
    if data_session.raw_root() != raw_root:
        raise DataAccessDenied(f"RAW table {table} 与 data session root 不一致")
    return data_session.raw_table_parts(table)


class FileFeatureExchange(Exchange):
    """完全绕开 D.features 的 Exchange。"""

    def __init__(
        self,
        codes: list[str],
        start_time: str | pd.Timestamp,
        end_time: str | pd.Timestamp,
        data_session: DevDataSession,
        deal_price: tuple[str, str] = ("$open", "$open"),
        limit_threshold: float = 0.095,  # 默认 9.5%（容忍四舍五入）
        volume_threshold: tuple | None = None,
        # ⚠ 以下 open_cost / close_cost / min_cost 是 Qlib Exchange 父类遗留参数，
        # 本项目的实际交易成本全部由 runner 的 CostConfig 独立计算（佣金/印花税/
        # 过户费/冲击成本）。这些值不会被 DailyBacktestRunner 使用，仅为满足父类
        # 构造器签名而保留。如需调整成本，请改 CostConfig 而非这里。
        open_cost: float = 0.0003,  # 未使用：Qlib Exchange 遗留
        close_cost: float = 0.0013,  # 未使用：Qlib Exchange 遗留
        min_cost: float = 5.0,  # 未使用：Qlib Exchange 遗留
        impact_cost: float = 0.0,
        trade_unit: int = 100,
        subscribe_fields: list | None = None,
        history_start_time: str | pd.Timestamp | None = None,
        unknown_st_policy: Literal["assume_non_st", "block", "raise"] = "block",
        **kwargs,
    ) -> None:
        if not isinstance(data_session, DevDataSession):
            raise DataAccessDenied("FileFeatureExchange 缺少 DEV data session")
        data_session.assert_strategy_execution_allowed()
        # Preserve the exact RAW/Qlib lineage for event-ledger reconciliation.
        # Consumers must compare this session identity instead of combining a
        # quote DataFrame with company actions from another snapshot.
        self.data_session = data_session
        self.data_manifest = data_session.to_manifest_dict()
        physical_start = pd.Timestamp(history_start_time or start_time)
        expected_window = DateWindow(
            physical_start.date(),
            pd.Timestamp(end_time).date(),
        )
        if not data_session.window.contains(expected_window):
            raise DataAccessDenied(
                "FileFeatureExchange 行情/预热窗口越出 DEV data session 授权范围"
            )
        raw_root = data_session.raw_root()
        stock_basic_parts = _authorized_raw_table_parts(
            data_session,
            raw_root,
            "stock_basic",
        )
        trade_cal_parts = _authorized_raw_table_parts(
            data_session,
            raw_root,
            "trade_cal",
        )
        qlib_calendar = data_session.qlib_resource(Path("calendars") / "day.txt")

        stock_basic = _load_stock_basic(stock_basic_parts)
        trading_calendar = _load_trading_calendar(trade_cal_parts, qlib_calendar)
        suspension_ambiguous_events = 0
        try:
            sealed_tables = data_session.sealed_raw_tables()
        except DataAccessDenied:
            sealed_tables = ()
        if "suspend_d" in sealed_tables:
            suspension_schedule = load_sealed_suspension_schedule(
                data_session,
                codes=codes,
            )
            suspension_ambiguous_events = len(suspension_schedule.ambiguous_event_dates)

        # 1. 构造 quote_df（在调用父类之前）
        provider = FileQuoteProvider(
            codes=codes,
            start_time=history_start_time or start_time,
            end_time=end_time,
            data_session=data_session,
            coverage_start_time=start_time,
        )
        self._quote_df_raw = provider.build_quote_df()
        self.coverage_diagnostics = provider.coverage_diagnostics
        # 计算 A 股涨跌停 flag
        self._quote_df_raw = compute_limit_flags(
            self._quote_df_raw,
            suspension_status=(
                suspension_schedule.status_for_index(self._quote_df_raw.index)
                if "suspend_d" in sealed_tables
                else None
            ),
            stock_basic=stock_basic,
            trading_calendar=trading_calendar,
            unknown_st_policy=unknown_st_policy,
        )
        self.unknown_st_policy = unknown_st_policy
        self.rule_diagnostics = {
            "rows": len(self._quote_df_raw),
            "st_status_unknown_rows": int(
                (~self._quote_df_raw["st_status_known"].astype(bool)).sum()
            ),
            "limit_rule_unknown_rows": int(
                (~self._quote_df_raw["limit_rule_known"].astype(bool)).sum()
            ),
            "market_state_unknown_rows": int(
                (~self._quote_df_raw["market_state_known"].astype(bool)).sum()
            ),
            "market_state_counts": {
                state.name: int(self._quote_df_raw["market_state_code"].eq(int(state)).sum())
                for state in MarketDataState
            },
            "suspension_source": ("tushare.suspend_d" if "suspend_d" in sealed_tables else None),
            "suspension_ambiguous_event_dates": suspension_ambiguous_events,
        }
        active_quote = pd.to_numeric(
            self._quote_df_raw["$open"],
            errors="coerce",
        ).gt(
            0
        ) | pd.to_numeric(self._quote_df_raw["$close"], errors="coerce",).gt(0)
        factor_available = self._quote_df_raw["factor_source_available"].astype(bool)
        factor_observed = self._quote_df_raw["factor_observed"].astype(bool)
        factor_value = pd.to_numeric(
            self._quote_df_raw["$factor"],
            errors="coerce",
        )
        missing_factor = active_quote & (
            ~factor_available | ~factor_observed | factor_value.isna() | factor_value.le(0)
        )
        self.factor_diagnostics = {
            "active_rows": int(active_quote.sum()),
            "missing_factor_rows": int(missing_factor.sum()),
            "missing_factor_codes": sorted(
                set(
                    self._quote_df_raw.index.get_level_values("instrument")[
                        missing_factor.to_numpy()
                    ].astype(str)
                )
            ),
        }
        if (
            unknown_st_policy == "assume_non_st"
            and self.rule_diagnostics["limit_rule_unknown_rows"] > 0
        ):
            logger.warning(
                "涨跌停规则有 "
                f"{self.rule_diagnostics['limit_rule_unknown_rows']}/"
                f"{self.rule_diagnostics['rows']} 行不完整；"
                "当前按非 ST 假设运行，结果会标记为低置信度。"
                "2100 积分下无已批准的历史 ST 数据源，未知状态保持显式标记"
            )

        # 默认订阅的额外字段（$前缀是 Qlib 约定）
        if subscribe_fields is None:
            subscribe_fields = [
                "$high",
                "$low",
                "$pre_close",
                "$amount",
                "$open_volume",
                "$turnover_rate",
                "$pe",
                "$pb",
                "$adj_open",
                "$adj_high",
                "$adj_low",
                "$adj_close",
                "$adj_pre_close",
                "factor_data_available",
                "factor_source_available",
                "factor_observed",
                "pre_close_source_available",
                "pre_close_observed",
                "pre_close_derived",
                "suspended",
                "open_suspended",
                "close_unavailable",
                "limit_up",
                "limit_down",
                "open_limit_up",
                "open_limit_down",
                "limit_up_price",
                "limit_down_price",
                "price_limit_rate",
                "st_status_known",
                "limit_rule_known",
                "official_limit_available",
                "market_state_code",
                "market_state_known",
                "suspension_status_known",
                "suspension_event_observed",
            ]

        # 2. 跳过父类的 get_quote_from_qlib 调用
        #    父类 __init__ 会调 get_quote_from_qlib，我们 override 即可
        super().__init__(
            freq="day",
            start_time=start_time,
            end_time=end_time,
            codes=codes,
            deal_price=deal_price,
            subscribe_fields=subscribe_fields,
            limit_threshold=limit_threshold,
            volume_threshold=volume_threshold,
            open_cost=open_cost,
            close_cost=close_cost,
            min_cost=min_cost,
            impact_cost=impact_cost,
            trade_unit=trade_unit,
            **kwargs,
        )

    def get_quote_from_qlib(self) -> None:
        """覆盖父类方法，从自己的 quote_df_raw 读取。

        父类逻辑：
            self.quote_df = D.features(...)
            self.quote_df.columns = self.all_fields
            ... 然后 _update_limit / extra_quote 等

        我们直接 set self.quote_df = self._quote_df_raw（已经包含所有必要字段）。
        """
        # 父类根据 all_fields 拼出列名，我们 quote_df 已经有 $ 前缀
        missing = set(self.all_fields) - set(self._quote_df_raw.columns)
        if missing:
            raise ValueError(
                f"quote_df 缺少父类期望的字段: {missing}\n"
                f"quote_df 列: {list(self._quote_df_raw.columns)}"
            )
        # 取列交集（避免不必要的列）
        cols = [c for c in self.all_fields if c in self._quote_df_raw.columns]
        self.quote_df = self._quote_df_raw[cols].copy()
        self.quote_df.columns = self.all_fields  # 父类期望严格匹配

        # 父类还会 _update_limit，但我们 A 股规则已经填了 limit_buy/limit_sell
        # 强制使用我们计算的值
        if "limit_buy" in self._quote_df_raw.columns:
            self.quote_df["limit_buy"] = self._quote_df_raw["limit_buy"]
        if "limit_sell" in self._quote_df_raw.columns:
            self.quote_df["limit_sell"] = self._quote_df_raw["limit_sell"]

        # 父类会检查 factor/trade_w_adj_price
        # 我们的 factor 已经是当前因子（不复权=1，前复权=当时因子）
        # 父类注释：如果 factor 都 NaN 就用 adj_price，否则用正常价格
        # 我们的 factor 不为 NaN，所以走正常价格分支
        self.trade_w_adj_price = False
