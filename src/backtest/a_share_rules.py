"""A 股交易规则（涨跌停、停牌、上市初期等）。

设计原则：所有规则配置化，按日期分阶段。
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Mapping
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ============= 板块判定 =============


def get_board(code: str) -> str:
    """根据代码前缀判断板块。

    返回值（用作 Board 常量）：
        MAIN      主板（沪 600/601/603, 深 000/001/002/003）
        GEM       创业板（300/301）
        STAR      科创板股票及存托凭证（688/689）
        BSE       北交所（8/9/4 开头）
    """
    # 去掉后缀
    c = code.split(".")[0]
    if c.startswith(("600", "601", "603", "000", "001", "002", "003")):
        return "MAIN"
    if c.startswith(("300", "301")):
        return "GEM"
    if c.startswith(("688", "689")):
        return "STAR"
    if c.startswith(("8", "9", "4")):
        # 简化：北交所代码是 8xxxxx, 9xxxxx 是优先股，4xxxxx 是退市整理
        return "BSE"
    return "MAIN"  # 默认


# 兼容此前可能引用内部名称的调用方；新代码统一使用公开名称。
_get_board = get_board


# ============= 涨跌停规则 =============

# 各板块的涨跌停阈值（按时间分段）
# 规则来源：交易所公告
LIMIT_RULES = {
    "MAIN": [
        # (start_date, threshold)  (None 表示该规则从该日期起一直生效)
        (date(1990, 1, 1), 0.10),
    ],
    "GEM": [
        # 创业板：2020-08-24 注册制后 ±20%
        (date(1990, 1, 1), 0.10),
        (date(2020, 8, 24), 0.20),
    ],
    "STAR": [
        # 科创板：2019-07-22 开市就 ±20%
        (date(2019, 7, 22), 0.20),
    ],
    "BSE": [
        # 北交所：2021-11-15 开市 ±30%
        (date(2021, 11, 15), 0.30),
    ],
}

# 风险警示股票并非全市场恒定 5%：
# - 创业板自 2020-08-24 起所有股票（含风险警示）均为 20%；
# - 科创板风险警示股票仍按 20%；
# - 主板风险警示股自 2026-07-06 起由 5% 调整为 10%。
ST_LIMIT = 0.05  # 保留旧公开常量，表示历史主板默认值。
MAIN_ST_LIMIT_CHANGE_DATE = date(2026, 7, 6)
GEM_REFORM_DATE = date(2020, 8, 24)

# A 股价格最小变动单位及价格比较容差。价格容差独立于价格最小变动单位，
# 默认取一个价格跳动单位的 1/10，用于吸收 float32 行情的读写误差；
# 合法报价至少相差一个完整 tick，因此不会把相邻档位当成涨跌停。
DEFAULT_PRICE_TICK = 0.01
DEFAULT_PRICE_TOLERANCE = 1e-3
DEFAULT_CHANGE_TOLERANCE = 1e-4


class MarketDataState(IntEnum):
    """日频行情与证券生命周期组合后的互斥状态。

    在没有已批准停复牌数据源时，全日无行情只能标为
    ``UNKNOWN_NO_QUOTE``，不得自行解释为停牌。
    """

    ACTIVE = 1
    NOT_LISTED = 2
    DELISTED = 3
    UNKNOWN_NO_QUOTE = 4
    UNKNOWN_NO_OPEN = 5
    INVALID_NO_CLOSE = 6
    SUSPENDED = 7


# 上市初期不设涨跌幅的交易日数。
NO_LIMIT_INITIAL_DAYS = {
    "STAR": 5,  # 自上市日起 5 个交易日
    "GEM": 5,
    "BSE": 1,  # 北交所仅上市首日
    "MAIN": 5,
}

# 首五日不限幅制度的生效边界。改革前上市的老股票不能倒套新规。
NO_LIMIT_INITIAL_START = {
    "STAR": date(2019, 7, 22),
    "GEM": GEM_REFORM_DATE,
    "BSE": date(2021, 11, 15),
    "MAIN": date(2023, 4, 10),
}

# 注册制前 IPO 首日的 44%/36% 全日有效申报范围。沪市相关机制在
# 2013-12-13 已明确，深市 2014-06-13 明确；更早首日机制不在当前模型内。
LEGACY_IPO_LIMIT_START = {
    "SH": date(2013, 12, 13),
    "SZ": date(2014, 6, 13),
}


def _market_suffix(code: str) -> str:
    parts = str(code).upper().split(".")
    return parts[-1] if len(parts) > 1 else ""


def _legacy_ipo_limit_applies(
    code: str,
    board: str,
    list_date: pd.Timestamp | date | None,
    listing_session: int | None,
) -> bool:
    if list_date is None or listing_session != 1 or board not in ("MAIN", "GEM"):
        return False
    listed = list_date.date() if isinstance(list_date, pd.Timestamp) else list_date
    market_start = LEGACY_IPO_LIMIT_START.get(_market_suffix(code))
    reform_start = NO_LIMIT_INITIAL_START[board]
    return market_start is not None and market_start <= listed < reform_start


def _unsupported_legacy_ipo_first_day(
    code: str,
    board: str,
    list_date: pd.Timestamp | date | None,
    listing_session: int | None,
) -> bool:
    if list_date is None or listing_session != 1 or board not in ("MAIN", "GEM"):
        return False
    listed = list_date.date() if isinstance(list_date, pd.Timestamp) else list_date
    market_start = LEGACY_IPO_LIMIT_START.get(_market_suffix(code))
    return market_start is None or listed < market_start


def _initial_no_limit_applies(
    board: str,
    list_date: pd.Timestamp | date | None,
) -> bool:
    if list_date is None or board not in NO_LIMIT_INITIAL_START:
        return False
    listed = list_date.date() if isinstance(list_date, pd.Timestamp) else list_date
    return listed >= NO_LIMIT_INITIAL_START[board]


def _st_limit(board: str, trade_date: pd.Timestamp | date) -> float:
    """返回各板块在指定日期的风险警示股票涨跌幅。"""
    td = trade_date.date() if isinstance(trade_date, pd.Timestamp) else trade_date
    if board == "GEM":
        return 0.20 if td >= GEM_REFORM_DATE else ST_LIMIT
    if board == "STAR":
        return 0.20
    if board == "BSE":
        return 0.30
    return 0.10 if td >= MAIN_ST_LIMIT_CHANGE_DATE else ST_LIMIT


def get_price_limit(
    code: str,
    trade_date: pd.Timestamp,
    list_date: pd.Timestamp | None = None,
    is_st: bool = False,
    *,
    listing_session: int | None = None,
    trading_calendar: Iterable[pd.Timestamp | date | str] | None = None,
) -> tuple[float, float]:
    """获取某股票在某交易日的涨跌停阈值。

    ``listing_session`` 从 1 开始（上市首个交易日为 1）。调用方若未提供，
    会尝试使用 ``trading_calendar`` 计算；不能确认交易日序号时不会把日历日
    冒充交易日。

    Returns:
        (limit_up, limit_down) 涨跌幅阈值，正数
        例如：(0.10, 0.10) 表示 ±10%
        上市初期的 (0, 0) 表示不设涨跌幅
    """
    board = get_board(code)

    # 上市初期检查
    if _initial_no_limit_applies(board, list_date):
        if listing_session is None and trading_calendar is not None:
            listing_session = get_listing_session(trade_date, list_date, trading_calendar)
        if listing_session is not None and 1 <= listing_session <= NO_LIMIT_INITIAL_DAYS[board]:
            return 0.0, 0.0  # 不设涨跌幅

    if _legacy_ipo_limit_applies(code, board, list_date, listing_session):
        return 0.44, 0.36

    if is_st:
        threshold = _st_limit(board, trade_date)
        return threshold, threshold

    # 按日期找适用规则
    rules = LIMIT_RULES.get(board, LIMIT_RULES["MAIN"])
    td = trade_date.date() if isinstance(trade_date, pd.Timestamp) else trade_date
    applicable = [t for s, t in rules if s <= td]
    if not applicable:
        return 0.10, 0.10  # 兜底
    threshold = applicable[-1]
    return threshold, threshold


def _normalize_date(value: pd.Timestamp | date | str | int) -> pd.Timestamp:
    """标准化常见日期值，并正确处理 YYYYMMDD 整数。"""
    if isinstance(value, (int, np.integer)):
        return pd.to_datetime(str(int(value)), format="%Y%m%d").normalize()
    return pd.Timestamp(value).normalize()


def _normalize_calendar(
    trading_calendar: Iterable[pd.Timestamp | date | str | int],
) -> pd.DatetimeIndex:
    """把可迭代日期标准化为有序、无重复的交易日索引。"""
    values = [_normalize_date(value) for value in trading_calendar]
    return pd.DatetimeIndex(values).dropna().unique().sort_values()


def _get_listing_session_from_index(
    trade_date: pd.Timestamp | date | str | int,
    list_date: pd.Timestamp | date | str | int,
    calendar: pd.DatetimeIndex,
) -> int | None:
    """在已标准化的日历上计算上市交易日序号。"""
    td = _normalize_date(trade_date)
    ld = _normalize_date(list_date)
    if pd.isna(td) or pd.isna(ld) or td < ld:
        return None

    if calendar.empty or calendar[0] > ld:
        return None
    trade_position = int(calendar.searchsorted(td))
    if trade_position >= len(calendar) or calendar[trade_position] != td:
        return None
    listing_position = int(calendar.searchsorted(ld))
    if listing_position > trade_position:
        return None
    return trade_position - listing_position + 1


def get_listing_session(
    trade_date: pd.Timestamp | date | str | int,
    list_date: pd.Timestamp | date | str | int,
    trading_calendar: Iterable[pd.Timestamp | date | str | int],
) -> int | None:
    """返回交易日是上市后的第几个交易日（首日为 1）。

    当日不在日历内、日期早于上市日，或日历起点晚于上市日时返回 ``None``，
    避免用截断日历错误地把回测首日当作上市首日。
    """
    return _get_listing_session_from_index(
        trade_date,
        list_date,
        _normalize_calendar(trading_calendar),
    )


def calculate_limit_prices(
    pre_close: float,
    up_threshold: float,
    down_threshold: float | None = None,
    *,
    price_tick: float = DEFAULT_PRICE_TICK,
) -> tuple[float, float]:
    """按最小价格单位、四舍五入计算涨停价和跌停价。"""
    if down_threshold is None:
        down_threshold = up_threshold
    if (
        not np.isfinite(pre_close)
        or pre_close <= 0
        or up_threshold <= 0
        or down_threshold <= 0
        or not np.isfinite(price_tick)
        or price_tick <= 0
    ):
        return np.nan, np.nan

    tick = Decimal(str(float(price_tick)))
    # Qlib bin 常以 float32 存价格，先把前收量化回合法价格档位，避免
    # 10.15 被表示成 10.149999… 后在涨跌停中点少算一分钱。
    price = (Decimal(str(float(pre_close))) / tick).quantize(
        Decimal(1), rounding=ROUND_HALF_UP
    ) * tick
    up = price * (Decimal(1) + Decimal(str(float(up_threshold)))) / tick
    down = price * (Decimal(1) - Decimal(str(float(down_threshold)))) / tick
    up_price = up.quantize(Decimal(1), rounding=ROUND_HALF_UP) * tick
    down_price = down.quantize(Decimal(1), rounding=ROUND_HALF_UP) * tick
    return float(up_price), float(down_price)


def is_price_limit_up(
    price: float,
    limit_price: float,
    *,
    tolerance: float = DEFAULT_PRICE_TOLERANCE,
) -> bool:
    """价格是否达到涨停价；``tolerance`` 只吸收浮点误差。"""
    if not np.isfinite(price) or not np.isfinite(limit_price):
        return False
    return bool(price >= limit_price - tolerance)


def is_price_limit_down(
    price: float,
    limit_price: float,
    *,
    tolerance: float = DEFAULT_PRICE_TOLERANCE,
) -> bool:
    """价格是否达到跌停价；``tolerance`` 只吸收浮点误差。"""
    if not np.isfinite(price) or not np.isfinite(limit_price):
        return False
    return bool(price <= limit_price + tolerance)


def is_limit_up(
    change: float,
    limit_threshold: float,
    tolerance: float = DEFAULT_CHANGE_TOLERANCE,
) -> bool:
    """是否涨停（涨幅 ≥ 阈值 - 一点容差）。"""
    if limit_threshold <= 0:
        return False
    return change >= limit_threshold - tolerance


def is_limit_down(
    change: float,
    limit_threshold: float,
    tolerance: float = DEFAULT_CHANGE_TOLERANCE,
) -> bool:
    """是否跌停。"""
    if limit_threshold <= 0:
        return False
    return change <= -limit_threshold + tolerance


# ============= ST 判定 =============


def _read_parquet_parts(paths: Iterable[Path], *, table: str) -> pd.DataFrame:
    """只读取调用方已授权的确切 Parquet 对象。"""
    frames = [pd.read_parquet(path) for path in paths]
    if not frames:
        return pd.DataFrame()
    try:
        return pd.concat(frames, ignore_index=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{table} Parquet shards 无法合并") from exc


def _load_stock_basic(paths: Iterable[Path]) -> pd.DataFrame:
    """合并已授权的 legacy 单文件或逐请求 stock_basic shards。"""
    df = _read_parquet_parts(paths, table="stock_basic")
    if df.empty:
        return df
    required = {"ts_code", "list_date", "delist_date"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"stock_basic 缺少字段: {sorted(missing)}")
    codes = df["ts_code"].astype("string").str.strip()
    if codes.isna().any() or codes.eq("").any():
        raise ValueError("stock_basic ts_code 不得为空")
    if codes.duplicated().any():
        duplicated = sorted(codes[codes.duplicated(keep=False)].unique().tolist())
        raise ValueError(f"stock_basic 含重复证券: {duplicated[:3]}")
    df = df.copy()
    df["ts_code"] = codes
    if "is_st_current" not in df.columns and "name" in df.columns:
        df["is_st_current"] = df["name"].str.contains("ST", na=False)
    return df


def is_st_stock(code: str, stock_basic: pd.DataFrame | None = None) -> bool:
    """根据 stock_basic 名字判断抓取时点是否 ST/*ST。

    此函数不能用于历史回测。历史规则应向 :func:`compute_limit_flags`
    注入逐日 ``st_status``。
    """
    df = stock_basic if stock_basic is not None else pd.DataFrame()
    if df.empty:
        return False
    sub = df[df["ts_code"] == code]
    if sub.empty:
        return False
    return bool(sub.iloc[0].get("is_st_current", False))


def get_list_date(
    code: str,
    stock_basic: pd.DataFrame | None = None,
) -> pd.Timestamp | None:
    """获取上市日期。"""
    df = stock_basic if stock_basic is not None else pd.DataFrame()
    if df.empty:
        return None
    sub = df[df["ts_code"] == code]
    if sub.empty:
        return None
    ld = sub.iloc[0].get("list_date")
    if pd.isna(ld) or ld is None:
        return None
    return _normalize_date(ld)


def _get_list_dates(
    codes: Iterable[str],
    stock_basic: pd.DataFrame | None = None,
) -> dict[str, pd.Timestamp | None]:
    """从显式注入的 stock_basic 批量返回上市日期。"""
    requested = [str(code) for code in codes]
    result = dict.fromkeys(requested)
    df = stock_basic if stock_basic is not None else pd.DataFrame()
    if df.empty or not {"ts_code", "list_date"}.issubset(df.columns):
        return result

    rows = df.drop_duplicates(subset=["ts_code"], keep="first").set_index("ts_code")
    for code in requested:
        if code not in rows.index:
            continue
        value = rows.at[code, "list_date"]
        if value is not None and not pd.isna(value):
            result[code] = _normalize_date(value)
    return result


def _optional_lifecycle_date(value: object, *, field: str, code: str) -> pd.Timestamp | None:
    if value is None or pd.isna(value) or (isinstance(value, str) and not value.strip()):
        return None
    try:
        normalized = _normalize_date(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"stock_basic {code} {field} 非法: {value!r}") from exc
    if pd.isna(normalized):
        raise ValueError(f"stock_basic {code} {field} 非法: {value!r}")
    return normalized


def _get_security_lifecycle(
    codes: Iterable[str],
    stock_basic: pd.DataFrame | None,
) -> dict[str, tuple[pd.Timestamp | None, pd.Timestamp | None]]:
    """返回 ``code -> (list_date, delist_date)``；缺失保持 unknown。"""
    requested = [str(code) for code in codes]
    result = {code: (None, None) for code in requested}
    df = stock_basic if stock_basic is not None else pd.DataFrame()
    if df.empty or "ts_code" not in df.columns:
        return result
    if df["ts_code"].astype(str).duplicated().any():
        raise ValueError("stock_basic 用于生命周期时不得含重复 ts_code")
    rows = df.set_index(df["ts_code"].astype(str), drop=False)
    for code in requested:
        if code not in rows.index:
            continue
        row = rows.loc[code]
        listed = _optional_lifecycle_date(row.get("list_date"), field="list_date", code=code)
        delisted = _optional_lifecycle_date(
            row.get("delist_date"),
            field="delist_date",
            code=code,
        )
        if listed is not None and delisted is not None and delisted < listed:
            raise ValueError(f"stock_basic {code} delist_date 早于 list_date")
        result[code] = (listed, delisted)
    return result


def _classify_market_data_states(
    quote_df: pd.DataFrame,
    stock_basic: pd.DataFrame | None,
    suspension_status: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """区分已上市无行情、未上市、已退市和部分行情。"""
    codes_index = quote_df.index.get_level_values("instrument")
    lifecycle = _get_security_lifecycle(codes_index.unique(), stock_basic)
    dates = pd.to_datetime(quote_df.index.get_level_values("datetime"))
    opens = pd.to_numeric(quote_df["$open"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(quote_df["$close"], errors="coerce").to_numpy(dtype=float)
    valid_open = np.isfinite(opens) & (opens > 0)
    valid_close = np.isfinite(closes) & (closes > 0)
    explicitly_suspended = suspension_status.fillna(False).to_numpy(dtype=bool)
    states = np.full(len(quote_df), int(MarketDataState.UNKNOWN_NO_QUOTE), dtype=np.int8)
    known = np.zeros(len(quote_df), dtype=bool)

    for position, (raw_day, raw_code) in enumerate(zip(dates, codes_index, strict=True)):
        listed, delisted = lifecycle[str(raw_code)]
        day = pd.Timestamp(raw_day).normalize()
        if listed is not None and day < listed:
            states[position] = int(MarketDataState.NOT_LISTED)
            known[position] = True
            continue
        if delisted is not None and day >= delisted:
            states[position] = int(MarketDataState.DELISTED)
            known[position] = True
            continue
        # Lifecycle boundaries are authoritative even when a provider/cache
        # retains apparently valid OHLC on a non-trading security session.
        if valid_open[position] and valid_close[position]:
            states[position] = int(MarketDataState.ACTIVE)
            known[position] = True
            continue
        if explicitly_suspended[position]:
            states[position] = int(MarketDataState.SUSPENDED)
            known[position] = True
            continue
        if not valid_open[position] and valid_close[position]:
            states[position] = int(MarketDataState.UNKNOWN_NO_OPEN)
            continue
        if valid_open[position] and not valid_close[position]:
            states[position] = int(MarketDataState.INVALID_NO_CLOSE)
            continue

    return states, known


def _load_trading_calendar(
    raw_paths: Iterable[Path],
    qlib_calendar_path: Path | None,
) -> pd.DatetimeIndex:
    """合并已授权的 Tushare shards 与 Qlib 交易日历。"""
    calendars: list[pd.DatetimeIndex] = []
    df = _read_parquet_parts(raw_paths, table="trade_cal")
    if not df.empty:
        if "is_open" in df.columns:
            is_open = pd.to_numeric(df["is_open"], errors="coerce").fillna(0)
            df = df[is_open.eq(1)]
        for column in ("cal_date", "trade_date", "date"):
            if column in df.columns:
                values = pd.to_datetime(df[column].astype(str), format="%Y%m%d", errors="coerce")
                calendars.append(pd.DatetimeIndex(values.dropna()).normalize())
                break

    if qlib_calendar_path is not None:
        values = pd.to_datetime(
            pd.read_csv(qlib_calendar_path, header=None).iloc[:, 0],
            errors="coerce",
        )
        calendars.append(pd.DatetimeIndex(values.dropna()).normalize())

    if not calendars:
        return pd.DatetimeIndex([])
    combined = np.concatenate([calendar.to_numpy() for calendar in calendars])
    return pd.DatetimeIndex(combined).dropna().unique().sort_values()


def _load_st_status_history(raw_root: Path) -> pd.DataFrame:
    """读取可选的逐日 ST 状态缓存。

    约定路径为 ``data/raw/st_status/all.parquet``，至少包含
    ``ts_code``、``trade_date``、``is_st``。没有缓存时返回空表，
    调用方必须把状态标成 unknown，不能回退到当前股票名称。
    """
    path = raw_root / "st_status" / "all.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    required = {"ts_code", "trade_date", "is_st"}
    if not required.issubset(df.columns):
        return pd.DataFrame()
    return df[["ts_code", "trade_date", "is_st"]].copy()


def _to_nullable_bool(value: Any) -> bool | Any:
    """把常见布尔表示转成 pandas nullable boolean。"""
    if value is None or pd.isna(value):
        return pd.NA
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y"}:
            return True
        if normalized in {"false", "0", "no", "n"}:
            return False
    raise ValueError(f"无法解析 ST 状态: {value!r}")


def _status_mapping(
    status: pd.Series | pd.DataFrame | Mapping,
) -> dict[tuple[pd.Timestamp, str], bool | Any]:
    """把逐日 ST 输入标准化为 ``(date, code) -> nullable bool``。"""
    if isinstance(status, pd.DataFrame):
        if "is_st" not in status.columns:
            raise ValueError("st_status DataFrame 必须包含 is_st 列")
        if {"trade_date", "ts_code"}.issubset(status.columns):
            items = zip(
                zip(status["trade_date"], status["ts_code"]),
                status["is_st"],
            )
        elif isinstance(status.index, pd.MultiIndex):
            items = status["is_st"].items()
        else:
            raise ValueError("st_status DataFrame 需要 (trade_date, ts_code) 列或 MultiIndex")
    elif isinstance(status, pd.Series):
        if not isinstance(status.index, pd.MultiIndex):
            raise TypeError("st_status Series 必须使用 (datetime, instrument) MultiIndex")
        items = status.items()
    elif isinstance(status, Mapping):
        items = status.items()
    else:
        raise TypeError("st_status 只支持 Series、DataFrame 或 Mapping")

    result = {}
    for key, value in items:
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("st_status 的键必须为 (date, code)")
        result[(_normalize_date(key[0]), str(key[1]))] = _to_nullable_bool(value)
    return result


def _resolve_st_status(
    quote_df: pd.DataFrame,
    st_status: pd.Series | pd.DataFrame | Mapping | None,
) -> pd.Series:
    """解析逐日 ST 状态，缺失值保留为 ``pd.NA``。"""
    if st_status is None and "is_st" in quote_df.columns:
        values = [_to_nullable_bool(value) for value in quote_df["is_st"]]
        return pd.Series(values, index=quote_df.index, dtype="boolean")

    if st_status is None:
        return pd.Series(pd.NA, index=quote_df.index, dtype="boolean")

    mapping = _status_mapping(st_status)
    dates = quote_df.index.get_level_values("datetime")
    codes = quote_df.index.get_level_values("instrument")
    values = [
        mapping.get((_normalize_date(day), str(code)), pd.NA) for day, code in zip(dates, codes)
    ]
    return pd.Series(values, index=quote_df.index, dtype="boolean")


def _derive_pre_close(quote_df: pd.DataFrame) -> np.ndarray:
    """优先使用官方前收盘价，否则使用该证券上一有效收盘价。"""
    close = pd.to_numeric(quote_df["$close"], errors="coerce").to_numpy(dtype=float)
    rows = pd.DataFrame(
        {
            "position": np.arange(len(quote_df)),
            "datetime": pd.to_datetime(quote_df.index.get_level_values("datetime")),
            "instrument": quote_df.index.get_level_values("instrument").astype(str),
            "close": close,
        }
    ).sort_values(["instrument", "datetime", "position"])
    rows["derived_pre_close"] = rows.groupby("instrument", sort=False)["close"].transform(
        lambda values: values.ffill().shift(1)
    )
    derived = np.full(len(quote_df), np.nan, dtype=float)
    derived[rows["position"].to_numpy()] = rows["derived_pre_close"].to_numpy()

    if "$pre_close" not in quote_df.columns:
        return derived
    official = pd.to_numeric(quote_df["$pre_close"], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(official) & (official > 0), official, derived)


# ============= 批量计算 limit_buy / limit_sell =============


def compute_limit_flags(
    quote_df: pd.DataFrame,
    *,
    st_status: pd.Series | pd.DataFrame | Mapping | None = None,
    suspension_status: pd.Series | pd.DataFrame | Mapping | None = None,
    stock_basic: pd.DataFrame | None = None,
    trading_calendar: Iterable[pd.Timestamp | date | str] | None = None,
    price_tick: float = DEFAULT_PRICE_TICK,
    price_tolerance: float = DEFAULT_PRICE_TOLERANCE,
    unknown_st_policy: Literal["assume_non_st", "block", "raise"] = "block",
) -> pd.DataFrame:
    """添加开盘成交限制和收盘涨跌停状态。

    Args:
        quote_df: MultiIndex (datetime, instrument)，至少含 ``$open``、``$close``。
            若有官方 ``$pre_close`` 会优先使用，否则使用上一有效 ``$close``。
            若同时有官方 ``$up_limit``/``$down_limit``，直接使用盘前发布的实际
            涨跌停价；只有缺失时才回退到板块/ST/上市阶段规则推导。
        st_status: 可选逐日 ST 状态。可传 MultiIndex Series、DataFrame 或
            ``{(date, code): bool}``；也可直接在 quote_df 放 ``is_st`` 列。
        suspension_status: 可选逐日已观测停复牌状态。``True`` 表示
            Tushare ``suspend_d`` 明确 S 事件，``False`` 表示 R 事件；
            缺行必须保留 ``pd.NA``，不得猜成未停牌。
        stock_basic: 经数据网关读取后显式注入的上市日期元数据。
        trading_calendar: 完整交易日历，用于计算上市后第几个交易日。
        price_tick: 价格最小变动单位。
        price_tolerance: 与涨跌停价比较时的绝对价格容差。
        unknown_st_policy: ST 状态未知时的行为。``assume_non_st`` 保持可运行但
            ``limit_rule_known=False``；``block`` 双向禁成交；``raise`` 抛错。

    Returns:
        quote_df 的副本。``limit_buy/limit_sell`` 只反映开盘时可知的限制；
        ``open_limit_up/open_limit_down`` 是开盘状态；``limit_up/limit_down``
        保留为收盘状态供报告。``is_st`` 使用 nullable boolean，缺历史状态为
        ``pd.NA``，并由 ``st_status_known`` / ``limit_rule_known`` 显式标识。
    """
    required_index_names = {"datetime", "instrument"}
    if not isinstance(quote_df.index, pd.MultiIndex) or not required_index_names.issubset(
        quote_df.index.names
    ):
        raise ValueError("quote_df 必须使用 (datetime, instrument) MultiIndex")
    missing_columns = {"$open", "$close"} - set(quote_df.columns)
    if missing_columns:
        raise ValueError(f"quote_df 缺少必要列: {sorted(missing_columns)}")
    if price_tick <= 0 or not np.isfinite(price_tick):
        raise ValueError("price_tick 必须是正数")
    if price_tolerance < 0 or not np.isfinite(price_tolerance):
        raise ValueError("price_tolerance 必须是非负数")
    if unknown_st_policy not in {"assume_non_st", "block", "raise"}:
        raise ValueError("unknown_st_policy 必须是 assume_non_st、block 或 raise")

    out = quote_df.copy()
    daily_suspension = _resolve_st_status(out, suspension_status)
    suspension_known = daily_suspension.notna().to_numpy()
    suspension_observed = daily_suspension.fillna(False).to_numpy(dtype=bool)
    market_state_codes, market_state_known = _classify_market_data_states(
        out,
        stock_basic,
        daily_suspension,
    )

    # 当前 stock_basic 名称不能代表历史状态；只接受逐日状态，缺失则保留 unknown。
    daily_st = _resolve_st_status(out, st_status)
    st_known = daily_st.notna().to_numpy()
    if unknown_st_policy == "raise" and not st_known.all():
        unknown_count = int((~st_known).sum())
        raise ValueError(f"缺少 {unknown_count} 行逐日 ST 状态")

    codes_index = out.index.get_level_values("instrument")
    if stock_basic is None:
        code_meta = _get_list_dates(codes_index.unique())
    else:
        code_meta = _get_list_dates(codes_index.unique(), stock_basic)

    if trading_calendar is None:
        calendar = _normalize_calendar(out.index.get_level_values("datetime"))
    else:
        calendar = _normalize_calendar(trading_calendar)

    # 收盘缺失只影响收盘估值，不能倒灌到当天开盘成交。开盘是否可成交只使用
    # 开盘时已经可知的 open/独立开盘停牌状态。
    close_prices = pd.to_numeric(out["$close"], errors="coerce").to_numpy(dtype=float)
    open_prices = pd.to_numeric(out["$open"], errors="coerce").to_numpy(dtype=float)
    close_unavailable = ~np.isfinite(close_prices)
    open_unavailable = ~np.isfinite(open_prices) | (open_prices <= 0)
    pre_close = _derive_pre_close(out)
    official_up = pd.to_numeric(
        out["$up_limit"] if "$up_limit" in out else pd.Series(np.nan, index=out.index),
        errors="coerce",
    ).to_numpy(dtype=float)
    official_down = pd.to_numeric(
        out["$down_limit"] if "$down_limit" in out else pd.Series(np.nan, index=out.index),
        errors="coerce",
    ).to_numpy(dtype=float)
    official_limit_available = (
        np.isfinite(official_up)
        & np.isfinite(official_down)
        & (official_up > 0)
        & (official_down > 0)
        & (official_down <= official_up)
    )
    finite_reference = np.isfinite(pre_close) & (pre_close > 0)
    official_limit_available &= ~finite_reference | (
        (official_down <= pre_close) & (pre_close <= official_up)
    )

    # 开盘 flag 用于成交，收盘 flag 只用于报告。
    open_limit_up_arr = np.zeros(len(out), dtype=bool)
    open_limit_dn_arr = np.zeros(len(out), dtype=bool)
    close_limit_up_arr = np.zeros(len(out), dtype=bool)
    close_limit_dn_arr = np.zeros(len(out), dtype=bool)
    limit_up_prices = np.full(len(out), np.nan, dtype=float)
    limit_dn_prices = np.full(len(out), np.nan, dtype=float)
    limit_rates = np.full(len(out), np.nan, dtype=float)
    listing_rule_known = np.ones(len(out), dtype=bool)
    unsupported_ipo_first_day = np.zeros(len(out), dtype=bool)

    codes = codes_index.to_numpy()
    dates = out.index.get_level_values("datetime").to_numpy()

    for i in range(len(out)):
        code = codes[i]
        d = pd.Timestamp(dates[i])
        list_date = code_meta.get(str(code))
        board = get_board(code)
        listing_session = None
        initial_rule_applies = _initial_no_limit_applies(board, list_date)
        if board in NO_LIMIT_INITIAL_DAYS and list_date is None:
            # 不知道上市日期时，无法排除正处于首五日不限幅窗口。
            listing_rule_known[i] = False
        elif initial_rule_applies:
            listing_session = _get_listing_session_from_index(d, list_date, calendar)
            if listing_session is None and d.normalize() - list_date.normalize() >= pd.Timedelta(
                days=30
            ):
                # 即使本地日历从上市日之后才开始，满 30 个日历日也可确定已越过
                # 首五个交易日；不应把多年老股永久标成规则未知。
                listing_session = NO_LIMIT_INITIAL_DAYS[board] + 1
            listing_rule_known[i] = listing_session is not None
        elif list_date is not None:
            days_since_listing = d.normalize() - list_date.normalize()
            if pd.Timedelta(0) <= days_since_listing < pd.Timedelta(days=30):
                listing_session = _get_listing_session_from_index(
                    d,
                    list_date,
                    calendar,
                )
                listing_rule_known[i] = listing_session is not None
                unsupported_ipo_first_day[i] = _unsupported_legacy_ipo_first_day(
                    str(code),
                    board,
                    list_date,
                    listing_session,
                )
                if unsupported_ipo_first_day[i]:
                    listing_rule_known[i] = False

        row_is_st = bool(daily_st.iloc[i]) if st_known[i] else False
        up_th, dn_th = get_price_limit(
            code,
            d,
            list_date,
            row_is_st,
            listing_session=listing_session,
        )
        limit_rates[i] = up_th
        up_price, dn_price = calculate_limit_prices(
            pre_close[i],
            up_th,
            dn_th,
            price_tick=price_tick,
        )
        if official_limit_available[i]:
            up_price = official_up[i]
            dn_price = official_down[i]
            if finite_reference[i]:
                limit_rates[i] = (up_price / pre_close[i]) - 1.0
        limit_up_prices[i] = up_price
        limit_dn_prices[i] = dn_price
        open_limit_up_arr[i] = is_price_limit_up(
            open_prices[i], up_price, tolerance=price_tolerance
        )
        open_limit_dn_arr[i] = is_price_limit_down(
            open_prices[i], dn_price, tolerance=price_tolerance
        )
        close_limit_up_arr[i] = is_price_limit_up(
            close_prices[i], up_price, tolerance=price_tolerance
        )
        close_limit_dn_arr[i] = is_price_limit_down(
            close_prices[i], dn_price, tolerance=price_tolerance
        )

    reference_known = (limit_rates == 0) | finite_reference
    rule_known = official_limit_available | (st_known & listing_rule_known & reference_known)
    unknown_block = ~rule_known if unknown_st_policy == "block" else np.zeros(len(out), dtype=bool)
    unsupported_initial_block = unsupported_ipo_first_day & ~official_limit_available
    lifecycle_block = np.isin(
        market_state_codes,
        (int(MarketDataState.NOT_LISTED), int(MarketDataState.DELISTED)),
    )

    out["is_st"] = daily_st
    out["market_state_code"] = market_state_codes
    out["market_state_known"] = market_state_known
    out["suspension_status_known"] = suspension_known
    out["suspension_event_observed"] = suspension_observed
    out["st_status_known"] = st_known
    out["limit_rule_known"] = rule_known
    out["official_limit_available"] = official_limit_available
    out["price_limit_rate"] = limit_rates
    out["limit_up_price"] = limit_up_prices
    out["limit_down_price"] = limit_dn_prices
    out["open_limit_up"] = open_limit_up_arr
    out["open_limit_down"] = open_limit_dn_arr
    out["limit_up"] = close_limit_up_arr
    out["limit_down"] = close_limit_dn_arr
    # 开盘涨停不能买、开盘跌停不能卖；收盘状态不参与开盘成交判断。
    out["limit_buy"] = (
        open_limit_up_arr
        | open_unavailable
        | unknown_block
        | unsupported_initial_block
        | lifecycle_block
    )
    out["limit_sell"] = (
        open_limit_dn_arr
        | open_unavailable
        | unknown_block
        | unsupported_initial_block
        | lifecycle_block
    )
    # 只有显式 S 事件才能标记已知停牌；无行情且无 S 证据仍由
    # market_state=UNKNOWN_NO_* 保守阻断，不伪造停牌原因。
    out["open_suspended"] = open_unavailable & suspension_observed
    out["close_unavailable"] = close_unavailable
    # 保留旧字段给收盘估值/报告；成交逻辑不得使用它。
    out["suspended"] = open_unavailable & close_unavailable & suspension_observed

    return out
