"""FileFeatureExchange - 自定义 Qlib Exchange。

继承 qlib.backtest.exchange.Exchange，覆盖 get_quote_from_qlib()，
完全不走 D.features / joblib，直接从我们自己的 quote_provider 读数据。

继续复用 Qlib 的 Order / Account / Position / NumpyQuote / deal_order() / 成本 / 成交量限制。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import pandas as pd
from loguru import logger

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from qlib.backtest.exchange import Exchange

from src.backtest.quote_provider import FileQuoteProvider
from src.backtest.a_share_rules import compute_limit_flags


class FileFeatureExchange(Exchange):
    """完全绕开 D.features 的 Exchange。"""

    def __init__(
        self,
        codes: list[str],
        start_time: str | pd.Timestamp,
        end_time: str | pd.Timestamp,
        provider_uri: str | Path = "data/qlib",
        deal_price: tuple[str, str] = ("$open", "$open"),
        limit_threshold: float = 0.095,  # 默认 9.5%（容忍四舍五入）
        volume_threshold: tuple | None = None,
        open_cost: float = 0.0003,  # 佣金 + 过户费 买入
        close_cost: float = 0.0013,  # 佣金 + 印花税 + 过户费 卖出
        min_cost: float = 5.0,
        impact_cost: float = 0.0,
        trade_unit: int = 100,
        subscribe_fields: list | None = None,
        **kwargs,
    ) -> None:
        # 1. 构造 quote_df（在调用父类之前）
        provider = FileQuoteProvider(
            codes=codes,
            start_time=start_time,
            end_time=end_time,
            provider_uri=provider_uri,
        )
        self._quote_df_raw = provider.build_quote_df()
        # 计算 A 股涨跌停 flag
        self._quote_df_raw = compute_limit_flags(self._quote_df_raw)

        # 默认订阅的额外字段（$前缀是 Qlib 约定）
        if subscribe_fields is None:
            subscribe_fields = [
                "$high", "$low", "$amount", "$turnover_rate", "$pe", "$pb",
                "suspended", "limit_up", "limit_down",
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
