"""Quote 数据源。

从我们自己的 FileFeatureStorage（Qlib bin 文件）读取原始行情，
构造一个符合 Qlib Exchange 期望格式的 quote_df：
    - MultiIndex: (datetime, instrument)
    - 列名带 $ 前缀：$open, $close, $change, $factor, $volume, ...

完全绕开 D.features / joblib。
"""
from __future__ import annotations

import sys
from pathlib import Path

# 让 `from src.xxx import ...` 能工作
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from typing import Iterable

import numpy as np
import pandas as pd
from loguru import logger

from src.utils.qlib_init import init_qlib


class FileQuoteProvider:
    """从 Qlib bin 读取 quote 数据，构造 quote_df。

    必备字段（Qlib Exchange 需要）：
        $open, $high, $low, $close, $volume, $amount,
        $change, $factor, $turnover_rate, $pe, $pb
    """

    # 必备字段（与 bin 文件名对应，去掉 $ 前缀）
    REQUIRED_FIELDS = (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "factor",  # 复权因子
        "turnover_rate",
        "pe",
        "pb",
    )

    def __init__(
        self,
        codes: list[str],
        start_time: str | pd.Timestamp,
        end_time: str | pd.Timestamp,
        provider_uri: str | Path = "data/qlib",
    ) -> None:
        init_qlib(provider_uri=provider_uri, region="cn")

        self.codes = list(codes)
        self.start_time = pd.Timestamp(start_time)
        self.end_time = pd.Timestamp(end_time)

        # 延迟 import：必须在 init_qlib 之后
        from qlib.data.storage.file_storage import FileFeatureStorage, FileCalendarStorage

        self._FileFeatureStorage = FileFeatureStorage
        self._FileCalendarStorage = FileCalendarStorage

    def _read_field(self, code: str, field: str) -> pd.Series:
        """读单只股票单字段的 pd.Series（index=datetime）。"""
        fs = self._FileFeatureStorage(instrument=code, field=field, freq="day")
        data = fs.data
        if data is None or len(data) == 0:
            return pd.Series(dtype="float64", name=code)
        return data

    def _build_calendar(self) -> pd.DatetimeIndex:
        cal = self._FileCalendarStorage(freq="day", future=False)
        # 全 calendar
        return pd.DatetimeIndex([pd.Timestamp(d) for d in cal.data])

    def build_quote_df(self) -> pd.DataFrame:
        """构造 Qlib 期望的 quote_df。"""
        full_cal = self._build_calendar()
        if len(full_cal) == 0:
            raise ValueError("Calendar 为空")

        # 1. 读每只股票每字段的数据
        records: dict[str, pd.DataFrame] = {}
        for code in self.codes:
            rows = {}
            for field in self.REQUIRED_FIELDS:
                series = self._read_field(code, field)
                if series.empty:
                    rows[f"${field}"] = pd.Series(np.nan, index=full_cal)
                    continue
                # series 的 index 是 RangeIndex(start_idx, ...)，从 bin 文件里读出的
                # 我们需要把 index 替换成 full_cal 的对应位置
                if not isinstance(series.index, pd.DatetimeIndex):
                    start_idx = int(series.index[0])
                    end_idx = start_idx + len(series)
                    if end_idx <= len(full_cal):
                        new_index = full_cal[start_idx:end_idx]
                    else:
                        # bin 范围超出 calendar，截断
                        usable_len = len(full_cal) - start_idx
                        if usable_len > 0:
                            new_index = full_cal[start_idx:]
                            series = series.iloc[:usable_len]
                        else:
                            new_index = full_cal[:0]
                    series.index = new_index
                # 重索引到全 calendar
                rows[f"${field}"] = series.reindex(full_cal)
            df = pd.DataFrame(rows)
            df["instrument"] = code
            records[code] = df

        # 2. 合并所有股票
        all_df = pd.concat(records.values(), axis=0)
        all_df.index.name = "datetime"
        all_df = all_df.reset_index().set_index(["datetime", "instrument"])
        all_df = all_df.sort_index()

        # 3. 计算 $change（涨跌幅）：(close - pre_close) / pre_close
        all_df = all_df.sort_index()
        pre_close = all_df["$close"].groupby(level="instrument").shift(1)
        all_df["$change"] = (all_df["$close"] - pre_close) / pre_close
        # 第一天 $change 设为 0
        all_df["$change"] = all_df["$change"].fillna(0.0)

        # 4. 缺 $factor 的填 1.0（不复权）
        if "$factor" in all_df.columns:
            all_df["$factor"] = all_df["$factor"].fillna(1.0)
        else:
            all_df["$factor"] = 1.0

        # 5. 标记停牌（$close 为 NaN）
        suspended = all_df["$close"].isna()
        all_df["suspended"] = suspended
        # 默认 limit_buy/limit_sell 由 a_share_rules 计算后填入
        all_df["limit_buy"] = False
        all_df["limit_sell"] = False
        all_df["limit_up"] = False
        all_df["limit_down"] = False

        # 6. 截取到目标时间范围
        all_df = all_df[
            (all_df.index.get_level_values("datetime") >= self.start_time)
            & (all_df.index.get_level_values("datetime") <= self.end_time)
        ]

        logger.info(
            f"quote_df 构建完成: {all_df.shape[0]} 行 × {all_df.shape[1]} 列, "
            f"{len(self.codes)} 只股票, 范围 "
            f"({self.start_time.strftime('%Y-%m-%d')} ~ {self.end_time.strftime('%Y-%m-%d')})"
        )
        return all_df
