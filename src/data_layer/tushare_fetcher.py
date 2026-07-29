"""Tushare 数据拉取层。

支持表：
- stock_basic     股票基础信息
- trade_cal       交易日历
- daily           日线行情（不复权）
- adj_factor      复权因子
- daily_basic     每日指标（PE/PB/换手率/量比等）

设计要点：
- 增量拉取：每个表的 Parquet 记录最后日期
- 失败重试：3 次，指数退避
- 限流：每拉一只股票后 sleep 0.1s
- 输出：data/raw/<table>/all.parquet
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable

import pandas as pd
from loguru import logger

from src.utils.paths import RAW_DIR
from src.utils.tushare_client import get_pro


# 拉数限流（Tushare Pro 200次/分钟，单接口 5000次/天）
SLEEP_BETWEEN_CALLS = 0.1  # 100ms
MAX_RETRIES = 3
BACKOFF_BASE = 1.5


def _retry(call_fn, *args, **kwargs):
    """带指数退避的重试。"""
    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return call_fn(*args, **kwargs)
        except Exception as e:
            last_err = e
            if attempt < MAX_RETRIES:
                wait = BACKOFF_BASE**attempt
                logger.warning(f"第 {attempt} 次失败: {e}, {wait:.1f}s 后重试")
                time.sleep(wait)
    raise RuntimeError(f"重试 {MAX_RETRIES} 次仍失败: {last_err}")


def _save_parquet(df: pd.DataFrame, table: str) -> Path:
    """保存到 data/raw/<table>/all.parquet。"""
    table_dir = RAW_DIR / table
    table_dir.mkdir(parents=True, exist_ok=True)
    path = table_dir / "all.parquet"
    df.to_parquet(path, index=False)
    return path


def _load_existing(table: str) -> pd.DataFrame:
    """读取已存在的 Parquet，没有就返回空 df。"""
    path = RAW_DIR / table / "all.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


def fetch_stock_basic() -> pd.DataFrame:
    """拉股票基础信息（全市场）。"""
    pro = get_pro()
    logger.info("拉取 stock_basic ...")
    df = _retry(
        pro.stock_basic,
        list_status="L",
        fields="ts_code,name,industry,list_date,delist_date",
    )
    path = _save_parquet(df, "stock_basic")
    logger.info(f"stock_basic: {len(df)} 行 -> {path}")
    return df


def fetch_trade_cal(start: str, end: str) -> pd.DataFrame:
    """拉交易日历（用于补全非交易日）。"""
    pro = get_pro()
    logger.info(f"拉取 trade_cal {start} ~ {end} ...")
    df = _retry(
        pro.trade_cal,
        exchange="SSE",
        start_date=start.replace("-", ""),
        end_date=end.replace("-", ""),
        is_open="1",
    )
    path = _save_parquet(df, "trade_cal")
    logger.info(f"trade_cal: {len(df)} 个交易日 -> {path}")
    return df


def fetch_daily(
    pool: Iterable[str],
    start: str,
    end: str,
    *,
    incremental: bool = True,
) -> pd.DataFrame:
    """拉日线行情（不复权）。

    Args:
        pool: 股票代码列表 ['600519.SH', '000858.SZ', ...]
        start: 'YYYY-MM-DD' 或 'YYYYMMDD'
        end: 同上
        incremental: True=只拉新日期，False=全量覆盖

    Returns:
        合并后的 DataFrame
    """
    pro = get_pro()
    pool = list(pool)
    if not pool:
        raise ValueError("pool 为空")

    start_d = start.replace("-", "")
    end_d = end.replace("-", "")

    existing = _load_existing("daily")
    if incremental and not existing.empty:
        # 增量：每个 ts_code 找它的最后日期
        per_stock_start = {}
        for code in pool:
            sub = existing[existing["ts_code"] == code]
            if not sub.empty:
                last = sub["trade_date"].max()
                # 从 last 第二天开始
                per_stock_start[code] = pd.Timestamp(last) + pd.Timedelta(days=1)
                per_stock_start[code] = per_stock_start[code].strftime("%Y%m%d")
            else:
                per_stock_start[code] = start_d
    else:
        per_stock_start = {c: start_d for c in pool}

    new_pieces = []
    for i, code in enumerate(pool, 1):
        s = per_stock_start[code]
        if s > end_d:
            logger.debug(f"[{i}/{len(pool)}] {code}: 已最新, 跳过")
            continue
        logger.info(f"[{i}/{len(pool)}] {code}: {s} ~ {end_d}")
        df = _retry(pro.daily, ts_code=code, start_date=s, end_date=end_d)
        if df is not None and not df.empty:
            new_pieces.append(df)
        time.sleep(SLEEP_BETWEEN_CALLS)

    if not new_pieces and not existing.empty:
        logger.info("无新增数据，使用已有")
        return existing

    new_df = pd.concat(new_pieces, ignore_index=True) if new_pieces else pd.DataFrame()
    if not existing.empty and not new_df.empty:
        merged = pd.concat([existing, new_df], ignore_index=True)
        # 去重：同 ts_code + trade_date 留最后一条
        merged = merged.drop_duplicates(subset=["ts_code", "trade_date"], keep="last")
    elif not existing.empty:
        merged = existing
    else:
        merged = new_df

    merged = merged.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    path = _save_parquet(merged, "daily")
    logger.info(f"daily: {len(merged)} 行 ({merged['ts_code'].nunique()} 只) -> {path}")
    return merged


def fetch_adj_factor(
    pool: Iterable[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """拉复权因子。"""
    pro = get_pro()
    pool = list(pool)
    start_d = start.replace("-", "")
    end_d = end.replace("-", "")

    existing = _load_existing("adj_factor")

    pieces = []
    for i, code in enumerate(pool, 1):
        logger.info(f"[{i}/{len(pool)}] adj_factor {code}: {start_d} ~ {end_d}")
        df = _retry(pro.adj_factor, ts_code=code, start_date=start_d, end_date=end_d)
        if df is not None and not df.empty:
            pieces.append(df)
        time.sleep(SLEEP_BETWEEN_CALLS)

    new_df = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    if not existing.empty and not new_df.empty:
        merged = pd.concat([existing, new_df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["ts_code", "trade_date"], keep="last")
    elif not existing.empty:
        merged = existing
    else:
        merged = new_df

    merged = merged.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    path = _save_parquet(merged, "adj_factor")
    logger.info(f"adj_factor: {len(merged)} 行 -> {path}")
    return merged


def fetch_daily_basic(
    pool: Iterable[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """拉每日指标（PE/PB/换手率/总市值/流通市值等）。"""
    pro = get_pro()
    pool = list(pool)
    start_d = start.replace("-", "")
    end_d = end.replace("-", "")

    existing = _load_existing("daily_basic")

    pieces = []
    for i, code in enumerate(pool, 1):
        logger.info(f"[{i}/{len(pool)}] daily_basic {code}: {start_d} ~ {end_d}")
        df = _retry(
            pro.daily_basic,
            ts_code=code,
            start_date=start_d,
            end_date=end_d,
            fields="ts_code,trade_date,close,turnover_rate,turnover_rate_f,volume_ratio,pe,pe_ttm,pb,ps,ps_ttm,dv_ratio,total_mv,circ_mv",
        )
        if df is not None and not df.empty:
            pieces.append(df)
        time.sleep(SLEEP_BETWEEN_CALLS)

    new_df = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    if not existing.empty and not new_df.empty:
        merged = pd.concat([existing, new_df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["ts_code", "trade_date"], keep="last")
    elif not existing.empty:
        merged = existing
    else:
        merged = new_df

    merged = merged.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    path = _save_parquet(merged, "daily_basic")
    logger.info(f"daily_basic: {len(merged)} 行 -> {path}")
    return merged


# ============= 数据健康检查 =============

def check_daily() -> dict:
    """检查 daily 数据完整性。返回报告 dict。"""
    df = _load_existing("daily")
    if df.empty:
        return {"status": "empty", "msg": "无数据"}

    pool = df["ts_code"].unique().tolist()
    key_cols = ["open", "high", "low", "close", "vol"]

    report = {
        "rows": len(df),
        "stocks": len(pool),
        "date_range": [df["trade_date"].min(), df["trade_date"].max()],
        "nulls": {c: int(df[c].isna().sum()) for c in key_cols if c in df.columns},
        "per_stock": {},
    }

    for code in pool:
        sub = df[df["ts_code"] == code]
        n = len(sub)
        date_min = sub["trade_date"].min()
        date_max = sub["trade_date"].max()
        nulls = {c: int(sub[c].isna().sum()) for c in key_cols if c in sub.columns}
        report["per_stock"][code] = {
            "rows": n,
            "date_min": date_min,
            "date_max": date_max,
            "nulls": nulls,
        }

    report["status"] = "ok" if all(
        v["nulls"].get("close", 0) == 0 for v in report["per_stock"].values()
    ) else "has_nulls"
    return report
