"""A 股交易规则（涨跌停、停牌、上市初期等）。

设计原则：所有规则配置化，按日期分阶段。
"""
from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ============= 板块判定 =============

def _get_board(code: str) -> str:
    """根据代码前缀判断板块。

    返回值（用作 Board 常量）：
        MAIN      主板（沪 600/601/603, 深 000/001/002/003）
        GEM       创业板（300）
        STAR      科创板（688）
        BSE       北交所（8/9/4 开头）
    """
    # 去掉后缀
    c = code.split(".")[0]
    if c.startswith(("600", "601", "603", "000", "001", "002", "003")):
        return "MAIN"
    if c.startswith("300"):
        return "GEM"
    if c.startswith("688"):
        return "STAR"
    if c.startswith(("8", "9", "4")):
        # 简化：北交所代码是 8xxxxx, 9xxxxx 是优先股，4xxxxx 是退市整理
        return "BSE"
    return "MAIN"  # 默认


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

# ST 股票永远 ±5%
ST_LIMIT = 0.05

# 上市初期不设涨跌幅的天数（注册制下的科创板/创业板/北交所）
NO_LIMIT_INITIAL_DAYS = {
    "STAR": 5,  # 自上市日起 5 个交易日
    "GEM": 5,
    "BSE": 5,
}


def get_price_limit(
    code: str,
    trade_date: pd.Timestamp,
    list_date: pd.Timestamp | None = None,
    is_st: bool = False,
) -> tuple[float, float]:
    """获取某股票在某交易日的涨跌停阈值。

    Returns:
        (limit_up, limit_down) 涨跌幅阈值，正数
        例如：(0.10, 0.10) 表示 ±10%
        上市初期的 (0, 0) 表示不设涨跌幅
    """
    if is_st:
        return ST_LIMIT, ST_LIMIT

    board = _get_board(code)

    # 上市初期检查
    if list_date is not None and board in NO_LIMIT_INITIAL_DAYS:
        days_since_list = (trade_date - list_date).days
        if 0 <= days_since_list < NO_LIMIT_INITIAL_DAYS[board]:
            return 0.0, 0.0  # 不设涨跌幅

    # 按日期找适用规则
    rules = LIMIT_RULES.get(board, LIMIT_RULES["MAIN"])
    td = trade_date.date() if isinstance(trade_date, pd.Timestamp) else trade_date
    applicable = [t for s, t in rules if s <= td]
    if not applicable:
        return 0.10, 0.10  # 兜底
    threshold = applicable[-1]
    return threshold, threshold


def is_limit_up(change: float, limit_threshold: float) -> bool:
    """是否涨停（涨幅 ≥ 阈值 - 一点容差）。"""
    if limit_threshold <= 0:
        return False
    return change >= limit_threshold - 1e-4


def is_limit_down(change: float, limit_threshold: float) -> bool:
    """是否跌停。"""
    if limit_threshold <= 0:
        return False
    return change <= -limit_threshold + 1e-4


# ============= ST 判定 =============

def _load_stock_basic() -> pd.DataFrame:
    """读 stock_basic 缓存（含 ST 标记）。"""
    from src.utils.paths import RAW_DIR
    p = RAW_DIR / "stock_basic" / "all.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    if "name" in df.columns:
        df["is_st"] = df["name"].str.contains("ST", na=False)
    return df


def is_st_stock(code: str) -> bool:
    """根据 stock_basic 名字判断是否 ST/*ST。"""
    df = _load_stock_basic()
    if df.empty:
        return False
    sub = df[df["ts_code"] == code]
    if sub.empty:
        return False
    return bool(sub.iloc[0].get("is_st", False))


def get_list_date(code: str) -> pd.Timestamp | None:
    """获取上市日期。"""
    df = _load_stock_basic()
    if df.empty:
        return None
    sub = df[df["ts_code"] == code]
    if sub.empty:
        return None
    ld = sub.iloc[0].get("list_date")
    if pd.isna(ld) or ld is None:
        return None
    # ld 可能是 int（YYYYMMDD） 或 Timestamp
    if isinstance(ld, (int, np.integer)):
        return pd.to_datetime(str(int(ld)), format="%Y%m%d")
    return pd.Timestamp(ld)


# ============= 批量计算 limit_buy / limit_sell =============

def compute_limit_flags(quote_df: pd.DataFrame) -> pd.DataFrame:
    """为 quote_df 添加 limit_buy / limit_sell / limit_up / limit_down 列。

    Args:
        quote_df: MultiIndex (datetime, instrument)，含 $change 列

    Returns:
        同一 quote_df，新增 4 列
    """
    out = quote_df.copy()

    # 预计算每只股票的 list_date / is_st
    code_meta = {}
    for code in out.index.get_level_values("instrument").unique():
        code_meta[code] = {
            "list_date": get_list_date(code),
            "is_st": is_st_stock(code),
        }

    # 停牌：$close 为 NaN
    suspended = out["$close"].isna()

    # 对每行计算 limit
    limit_up_arr = np.zeros(len(out), dtype=bool)
    limit_dn_arr = np.zeros(len(out), dtype=bool)
    codes = out.index.get_level_values("instrument").to_numpy()
    dates = out.index.get_level_values("datetime").to_numpy()
    changes = out["$change"].to_numpy()

    for i in range(len(out)):
        code = codes[i]
        d = pd.Timestamp(dates[i])
        meta = code_meta.get(code, {})
        up_th, dn_th = get_price_limit(
            code, d, meta.get("list_date"), meta.get("is_st", False)
        )
        ch = changes[i] if not np.isnan(changes[i]) else 0.0
        if up_th > 0:
            limit_up_arr[i] = is_limit_up(ch, up_th)
            limit_dn_arr[i] = is_limit_down(ch, dn_th)

    out["limit_up"] = limit_up_arr
    out["limit_down"] = limit_dn_arr
    # 涨停不能买，跌停不能卖，停牌都不能
    out["limit_buy"] = limit_up_arr | suspended
    out["limit_sell"] = limit_dn_arr | suspended
    out["suspended"] = suspended

    return out
