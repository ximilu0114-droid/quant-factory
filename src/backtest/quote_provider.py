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
from typing import ClassVar

# 让 `from src.xxx import ...` 能工作
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


import numpy as np
import pandas as pd
from loguru import logger

from src.data_access import DataAccessDenied, DateWindow, DevDataSession
from src.utils.qlib_init import QLIB_STATE_LOCK, init_qlib

MAX_QUOTE_MATRIX_ROWS = 300_000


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
        "pre_close",
        "volume",
        "amount",
        "factor",  # 复权因子
        "turnover_rate",
        "pe",
        "pb",
    )
    OPTIONAL_FIELDS = ("open_volume", "up_limit", "down_limit")
    CRITICAL_FIELDS = ("open", "close", "volume")

    FIELD_ALIASES: ClassVar[dict[str, tuple[str, ...]]] = {
        # 旧版转换器把 Tushare 复权因子写成 adj_factor；读取时兼容旧数据，
        # 新版转换器会同时写入标准的 factor 字段。
        "factor": ("factor", "adj_factor"),
    }

    def __init__(
        self,
        codes: list[str],
        start_time: str | pd.Timestamp,
        end_time: str | pd.Timestamp,
        data_session: DevDataSession,
        coverage_start_time: str | pd.Timestamp | None = None,
    ) -> None:
        if not isinstance(data_session, DevDataSession):
            raise DataAccessDenied("FileQuoteProvider 缺少 DEV data session")
        data_session.assert_strategy_execution_allowed()
        requested_window = DateWindow(
            pd.Timestamp(start_time).date(),
            pd.Timestamp(end_time).date(),
        )
        if not data_session.window.contains(requested_window):
            raise DataAccessDenied("FileQuoteProvider 请求窗口越出 DEV data session 授权范围")
        self.data_session = data_session
        self.provider_uri = data_session.qlib_root()
        self.codes = list(codes)
        self.start_time = pd.Timestamp(start_time)
        self.end_time = pd.Timestamp(end_time)
        self.coverage_start_time = pd.Timestamp(
            coverage_start_time if coverage_start_time is not None else start_time
        )
        if self.coverage_start_time < self.start_time:
            raise ValueError("coverage_start_time 不能早于行情加载起点")
        if self.coverage_start_time > self.end_time:
            raise ValueError("coverage_start_time 不能晚于 end_time")

        # Qlib init and FileStorage may open several paths internally. Validate
        # every existing component the provider can reach before initialization.
        self._authorize_qlib_layout()
        with QLIB_STATE_LOCK:
            init_qlib(data_session=self.data_session, region="cn")

            # 延迟 import：必须在 init_qlib 之后
            from qlib.data.storage.file_storage import (
                FileCalendarStorage,
                FileFeatureStorage,
            )

            self._FileFeatureStorage = FileFeatureStorage
            self._FileCalendarStorage = FileCalendarStorage

    def _authorize_qlib_layout(self) -> None:
        """Reject path indirection before Qlib or a storage object can open it."""
        root = self.provider_uri
        required = ("calendars/day.txt",)
        for relative in required:
            self.data_session.qlib_resource(relative)

        optional_paths = ["instruments/all.txt"]
        fields = {*self.REQUIRED_FIELDS, *self.OPTIONAL_FIELDS}
        for aliases in self.FIELD_ALIASES.values():
            fields.update(aliases)
        for code in self.codes:
            instrument_dir = Path("features") / code.lower()
            candidate_dir = root / instrument_dir
            if candidate_dir.exists() or candidate_dir.is_symlink():
                self.data_session.qlib_resource(instrument_dir)
            for field in fields:
                relative = instrument_dir / f"{field.lower()}.day.bin"
                candidate = root / relative
                if candidate.exists() or candidate.is_symlink():
                    optional_paths.append(relative.as_posix())
        for relative in optional_paths:
            candidate = root / relative
            if candidate.exists() or candidate.is_symlink():
                self.data_session.qlib_resource(relative)

    def _read_field(self, code: str, field: str) -> pd.Series:
        """读单只股票单字段的 pd.Series（index=datetime）。"""
        candidates = self.FIELD_ALIASES.get(field, (field,))
        for candidate in candidates:
            try:
                fs = self._FileFeatureStorage(
                    instrument=code,
                    field=candidate,
                    freq="day",
                )
                data = fs.data
            except (FileNotFoundError, OSError, ValueError):
                continue
            if data is not None and len(data) > 0:
                return data
        return pd.Series(dtype="float64", name=code)

    def _build_calendar(self) -> pd.DatetimeIndex:
        cal = self._FileCalendarStorage(freq="day", future=False)
        # 全 calendar
        return pd.DatetimeIndex([pd.Timestamp(d) for d in cal.data])

    def build_quote_df(self) -> pd.DataFrame:
        """构造 Qlib 期望的 quote_df，并在整个读取期间锁定数据源。"""
        self.data_session.assert_strategy_execution_allowed()
        verified_root = self.data_session.qlib_root()
        if verified_root != self.provider_uri:
            raise DataAccessDenied("Qlib root 与已授权 session 不一致")
        with QLIB_STATE_LOCK:
            # Provider 的构造和读取可能被其他 Provider 穿插；实际读取前必须
            # 重新激活自己的目录，不能假定构造时的全局 Qlib 状态仍然有效。
            if getattr(self, "provider_uri", None) is not None:
                init_qlib(data_session=self.data_session, region="cn")
            return self._build_quote_df_locked()

    def _build_quote_df_locked(self) -> pd.DataFrame:
        """在 ``QLIB_STATE_LOCK`` 内构造 quote_df。"""
        if not self.codes:
            raise ValueError("股票列表为空，无法构造 quote_df")

        full_cal = self._build_calendar()
        if len(full_cal) == 0:
            raise ValueError("Calendar 为空")
        requested_cal = full_cal[(full_cal >= self.start_time) & (full_cal <= self.end_time)]
        if len(requested_cal) == 0:
            raise ValueError(
                "Qlib calendar 与请求区间没有交集："
                f"{self.start_time.date()} ~ {self.end_time.date()}"
            )
        requested_rows = len(requested_cal) * len(self.codes)
        if requested_rows > MAX_QUOTE_MATRIX_ROWS:
            raise ValueError(
                f"行情矩阵需要 {requested_rows} 行，超过轻量运行上限 "
                f"{MAX_QUOTE_MATRIX_ROWS}；请缩短日期或减少股票池"
            )
        first_position = int(full_cal.get_indexer(requested_cal[:1])[0])
        last_position = int(full_cal.get_indexer(requested_cal[-1:])[0])
        # 仅额外保留窗口前一个交易日，用于复权前收和
        # change 派生；该行在返回策略前会被裁掉。
        working_cal = full_cal[max(first_position - 1, 0) : last_position + 1]

        # 1. 读每只股票每字段的数据
        records: dict[str, pd.DataFrame] = {}
        source_availability: dict[str, dict[str, bool]] = {}
        for code in self.codes:
            rows = {}
            code_sources: dict[str, bool] = {}
            for field in (*self.REQUIRED_FIELDS, *self.OPTIONAL_FIELDS):
                series = self._read_field(code, field)
                code_sources[field] = not series.empty
                if series.empty:
                    rows[f"${field}"] = pd.Series(np.nan, index=working_cal)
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
                # 只展开请求窗口及一个前置交易日，避免长快照
                # 在小内存机器上构造与本次回测无关的全日历矩阵。
                rows[f"${field}"] = series.reindex(working_cal)
            df = pd.DataFrame(rows)
            df["instrument"] = code
            # 记录“该证券是否有因子数据源”，而不是在合并后窥看未来区间来判断。
            df["_factor_source_available"] = code_sources["factor"]
            # 前收可能在后面由复权因子反推。必须保留原始来源身份，
            # 否则公司行动对账会拿同一个因子同时生成证据和结论。
            df["_pre_close_source_available"] = code_sources["pre_close"]
            records[code] = df
            source_availability[code] = code_sources

        # 2. 合并所有股票
        all_df = pd.concat(records.values(), axis=0)
        all_df.index.name = "datetime"
        all_df = all_df.reset_index().set_index(["datetime", "instrument"])
        all_df = all_df.sort_index()

        # 3. 先整理复权因子。有效行情日必须有当天原始因子；只有停牌/无行情行
        # 可以沿用上一值。否则除权日的因子缺口会被旧值掩盖，既破坏复权价格，
        # 也会漏记公司行动。
        all_df = all_df.sort_index()
        raw_factor = pd.to_numeric(all_df["$factor"], errors="coerce")
        valid_raw_factor = raw_factor.where(np.isfinite(raw_factor) & raw_factor.gt(0))
        filled_factor = valid_raw_factor.groupby(level="instrument").ffill()
        active_quote = pd.to_numeric(all_df["$open"], errors="coerce").gt(0) | pd.to_numeric(
            all_df["$close"], errors="coerce"
        ).gt(0)
        # 整只证券都没有因子时才按“不复权”处理。若只是前段缺失，则保留 NaN，
        # 这样不会在首个可用因子日凭空制造一次公司行动。
        factor_source_available = all_df.pop("_factor_source_available").astype(bool)
        factor_observed = valid_raw_factor.notna()
        factor_value = filled_factor.where(~active_quote, valid_raw_factor)
        all_df["factor_source_available"] = factor_source_available
        all_df["factor_observed"] = factor_observed
        # 兼容旧调用方；新校验必须同时检查上面两个维度。
        all_df["factor_data_available"] = factor_source_available
        all_df["$factor"] = factor_value.where(
            factor_source_available,
            1.0,
        )

        # 4. 补前收并计算 $change（涨跌幅）。旧 Qlib 缓存可能没有 pre_close.bin；
        # 此时用上一有效真实收盘和相邻复权因子反推出除权口径前收：
        #     theoretical_pre_close = previous_close * previous_factor / current_factor
        # 这比直接 shift(close) 更能正确处理除权日和连续停牌。
        previous_valid_close = (
            pd.to_numeric(all_df["$close"], errors="coerce")
            .groupby(level="instrument")
            .transform(lambda values: values.ffill().shift(1))
        )
        previous_factor = all_df["$factor"].groupby(level="instrument").shift(1)
        derived_pre_close = previous_valid_close * previous_factor / all_df["$factor"]
        derived_pre_close = derived_pre_close.where(
            np.isfinite(derived_pre_close) & (derived_pre_close > 0)
        )
        pre_close_source_available = all_df.pop("_pre_close_source_available").astype(bool)
        official_pre_close = pd.to_numeric(all_df["$pre_close"], errors="coerce")
        pre_close_observed = np.isfinite(official_pre_close) & official_pre_close.gt(0)
        all_df["pre_close_source_available"] = pre_close_source_available
        all_df["pre_close_observed"] = pre_close_observed
        all_df["pre_close_derived"] = ~pre_close_observed & derived_pre_close.notna()
        if "$pre_close" not in all_df.columns:
            all_df["$pre_close"] = derived_pre_close
        else:
            all_df["$pre_close"] = all_df["$pre_close"].where(
                pre_close_observed,
                derived_pre_close,
            )
        pre_close = all_df["$pre_close"]
        all_df["$change"] = (all_df["$close"] - pre_close) / pre_close
        # 第一天 $change 设为 0
        all_df["$change"] = all_df["$change"].fillna(0.0)

        # 策略使用的连续价格。成交和账户估值仍使用真实未复权 OHLC。
        for field in ("open", "high", "low", "close", "pre_close"):
            all_df[f"$adj_{field}"] = all_df[f"${field}"] * all_df["$factor"]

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
        if all_df.empty:
            raise ValueError(
                "Qlib calendar 与请求区间没有交集："
                f"{self.start_time.date()} ~ {self.end_time.date()}"
            )

        # 7. 行情完整性。关键文件缺失或请求区间完全没有可用开收盘时，
        # 不能把证券当作“永久停牌”后静默缩小股票池。
        coverage_start = getattr(
            self,
            "coverage_start_time",
            self.start_time,
        )
        coverage_df = all_df[all_df.index.get_level_values("datetime") >= coverage_start]
        coverage: dict[str, dict[str, object]] = {}
        fatal_issues: list[str] = []
        for code in self.codes:
            try:
                code_df = coverage_df.xs(code, level="instrument")
            except KeyError:
                fatal_issues.append(f"{code}: 请求区间无任何记录")
                continue

            valid_open = pd.to_numeric(code_df["$open"], errors="coerce").gt(0)
            valid_close = pd.to_numeric(code_df["$close"], errors="coerce").gt(0)
            valid_volume = pd.to_numeric(code_df["$volume"], errors="coerce").notna()
            active = valid_open & valid_close
            market_activity = valid_open | valid_close
            missing_sources = [
                field for field in self.CRITICAL_FIELDS if not source_availability[code][field]
            ]
            missing_open_rows = int((valid_close & ~valid_open).sum())
            missing_close_rows = int((valid_open & ~valid_close).sum())
            missing_volume_rows = int((market_activity & ~valid_volume).sum())
            coverage[code] = {
                "rows": len(code_df),
                "active_rows": int(active.sum()),
                "missing_critical_sources": missing_sources,
                "close_without_open_rows": missing_open_rows,
                "open_without_close_rows": missing_close_rows,
                "active_without_volume_rows": missing_volume_rows,
                "source_fields": source_availability[code],
            }

            reasons: list[str] = []
            if missing_sources:
                reasons.append("缺文件 " + "/".join(missing_sources))
            if not active.any():
                reasons.append("区间内无有效 open+close")
            if missing_open_rows:
                reasons.append(f"{missing_open_rows} 行有 close 无 open")
            if missing_close_rows:
                reasons.append(f"{missing_close_rows} 行有 open 无 close")
            if missing_volume_rows:
                reasons.append(f"{missing_volume_rows} 个活跃行情行缺 volume")
            if reasons:
                fatal_issues.append(f"{code}: " + "；".join(reasons))

        self.coverage_diagnostics = coverage
        if fatal_issues:
            preview = "；".join(fatal_issues[:8])
            suffix = f"；另有 {len(fatal_issues) - 8} 只" if len(fatal_issues) > 8 else ""
            raise ValueError(
                "回测区间行情数据完整性校验失败，"
                "拒绝以缩小后的幸存子池继续回测："
                f"{preview}{suffix}"
            )

        logger.info(
            f"quote_df 构建完成: {all_df.shape[0]} 行 × {all_df.shape[1]} 列, "
            f"{len(self.codes)} 只股票, 范围 "
            f"({self.start_time.strftime('%Y-%m-%d')} ~ {self.end_time.strftime('%Y-%m-%d')})"
        )
        return all_df
