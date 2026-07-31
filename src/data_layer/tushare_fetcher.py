"""Tushare 数据拉取层。

支持表：
- stock_basic     股票基础信息
- trade_cal       交易日历
- daily           日线行情（不复权）
- adj_factor      复权因子
- daily_basic     每日指标（PE/PB/换手率/量比等）
- st_status       逐日历史 ST 状态（2016-01-01 起）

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

# daily / adj_factor / daily_basic 对单只证券每天至多一行。把请求限制在
# 5 个闰年长度内，即便把周末也算作数据行仍显著低于接口单次 6000 行上限。
DAILY_REQUEST_WINDOW_DAYS = 5 * 366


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


def _request_date_windows(start: str, end: str) -> list[tuple[str, str]]:
    """把日期闭区间切成无缺口、无重叠且不会触发行数上限的请求窗。"""
    start_text = str(start).replace("-", "")
    end_text = str(end).replace("-", "")
    try:
        start_date = pd.to_datetime(start_text, format="%Y%m%d", errors="raise")
        end_date = pd.to_datetime(end_text, format="%Y%m%d", errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("日期必须是 YYYY-MM-DD 或 YYYYMMDD") from exc
    if start_date > end_date:
        raise ValueError("start 不能晚于 end")
    if DAILY_REQUEST_WINDOW_DAYS <= 0:
        raise ValueError("DAILY_REQUEST_WINDOW_DAYS 必须是正整数")

    windows: list[tuple[str, str]] = []
    current = start_date
    max_span = pd.Timedelta(days=DAILY_REQUEST_WINDOW_DAYS - 1)
    while current <= end_date:
        window_end = min(current + max_span, end_date)
        windows.append(
            (current.strftime("%Y%m%d"), window_end.strftime("%Y%m%d"))
        )
        current = window_end + pd.Timedelta(days=1)
    return windows


def _fetch_security_date_windows(
    call_fn,
    *,
    code: str,
    start: str,
    end: str,
    call_kwargs: dict | None = None,
) -> list[pd.DataFrame]:
    """分窗调用一个按 ``ts_code`` 查询的日频接口。"""
    pieces: list[pd.DataFrame] = []
    windows = _request_date_windows(start, end)
    for window_index, (window_start, window_end) in enumerate(windows, 1):
        logger.debug(
            f"{code}: 请求窗 {window_index}/{len(windows)} "
            f"{window_start} ~ {window_end}"
        )
        frame = _retry(
            call_fn,
            ts_code=code,
            start_date=window_start,
            end_date=window_end,
            **(call_kwargs or {}),
        )
        if frame is not None and not frame.empty:
            pieces.append(frame)
        # 分窗后每个窗口都是一次 API 调用，必须逐次限流。
        time.sleep(SLEEP_BETWEEN_CALLS)
    return pieces


def _merge_security_daily_rows(
    existing: pd.DataFrame,
    pieces: list[pd.DataFrame],
) -> pd.DataFrame:
    """合并日频缓存；新抓取行覆盖相同证券日期的旧缓存。"""
    frames = ([existing] if not existing.empty else []) + [
        frame for frame in pieces if frame is not None and not frame.empty
    ]
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    required = {"ts_code", "trade_date"}
    missing = sorted(required - set(merged.columns))
    if missing:
        raise ValueError(f"日频接口响应缺少字段: {', '.join(missing)}")
    return (
        merged.drop_duplicates(subset=["ts_code", "trade_date"], keep="last")
        .sort_values(["ts_code", "trade_date"])
        .reset_index(drop=True)
    )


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
    """拉股票基础信息（含上市、退市和暂停上市证券）。

    ``name`` / ``is_st_current`` 只描述抓取时点，不能作为历史回测的逐日
    ST 状态。历史回测应单独提供 ``data/raw/st_status``。
    """
    pro = get_pro()
    logger.info("拉取 stock_basic ...")
    pieces = []
    fields = "ts_code,name,industry,market,exchange,list_status,list_date,delist_date"
    for list_status in ("L", "D", "P"):
        piece = _retry(
            pro.stock_basic,
            list_status=list_status,
            fields=fields,
        )
        if piece is not None and not piece.empty:
            pieces.append(piece)
    df = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=fields.split(","))
    if not df.empty:
        df = df.drop_duplicates(subset=["ts_code"], keep="first")
        df["is_st_current"] = df["name"].str.contains("ST", na=False)
        df = df.sort_values("ts_code").reset_index(drop=True)
    path = _save_parquet(df, "stock_basic")
    logger.info(f"stock_basic: {len(df)} 行 -> {path}")
    return df


def fetch_trade_cal(start: str, end: str) -> pd.DataFrame:
    """拉交易日历（用于补全非交易日）。"""
    pro = get_pro()
    logger.info(f"拉取 trade_cal {start} ~ {end} ...")
    fresh = _retry(
        pro.trade_cal,
        exchange="SSE",
        start_date=start.replace("-", ""),
        end_date=end.replace("-", ""),
        is_open="1",
    )
    if fresh is None or fresh.empty:
        raise ValueError(f"{start} ~ {end} 的 Tushare trade_cal 返回空结果")
    existing = _load_existing("trade_cal")
    if existing.empty:
        merged = fresh
    else:
        merged = pd.concat([existing, fresh], ignore_index=True)
        date_column = next(
            (
                name
                for name in ("cal_date", "trade_date", "date")
                if name in merged.columns
            ),
            None,
        )
        if date_column is None:
            raise ValueError("trade_cal 缺少日期列")
        subset = [date_column]
        if "exchange" in merged.columns:
            subset.insert(0, "exchange")
        merged = (
            merged.drop_duplicates(subset=subset, keep="last")
            .sort_values(date_column)
            .reset_index(drop=True)
        )
    path = _save_parquet(merged, "trade_cal")
    logger.info(f"trade_cal: {len(merged)} 个交易日 -> {path}")
    return merged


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

    windows = _request_date_windows(start, end)
    start_d, end_d = windows[0][0], windows[-1][1]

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
        new_pieces.extend(
            _fetch_security_date_windows(
                pro.daily,
                code=code,
                start=s,
                end=end_d,
            )
        )

    if not new_pieces and not existing.empty:
        logger.info("无新增数据，使用已有")
        return existing

    merged = _merge_security_daily_rows(existing, new_pieces)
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
    windows = _request_date_windows(start, end)
    start_d, end_d = windows[0][0], windows[-1][1]

    existing = _load_existing("adj_factor")

    pieces = []
    for i, code in enumerate(pool, 1):
        logger.info(f"[{i}/{len(pool)}] adj_factor {code}: {start_d} ~ {end_d}")
        pieces.extend(
            _fetch_security_date_windows(
                pro.adj_factor,
                code=code,
                start=start_d,
                end=end_d,
            )
        )

    merged = _merge_security_daily_rows(existing, pieces)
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
    windows = _request_date_windows(start, end)
    start_d, end_d = windows[0][0], windows[-1][1]

    existing = _load_existing("daily_basic")

    pieces = []
    for i, code in enumerate(pool, 1):
        logger.info(f"[{i}/{len(pool)}] daily_basic {code}: {start_d} ~ {end_d}")
        pieces.extend(
            _fetch_security_date_windows(
                pro.daily_basic,
                code=code,
                start=start_d,
                end=end_d,
                call_kwargs={
                    "fields": (
                        "ts_code,trade_date,close,turnover_rate,"
                        "turnover_rate_f,volume_ratio,pe,pe_ttm,pb,ps,"
                        "ps_ttm,dv_ratio,total_mv,circ_mv"
                    )
                },
            )
        )

    merged = _merge_security_daily_rows(existing, pieces)
    path = _save_parquet(merged, "daily_basic")
    logger.info(f"daily_basic: {len(merged)} 行 -> {path}")
    return merged


def fetch_st_status(
    pool: Iterable[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """拉取逐日 ST 状态并补齐为完整的 ``股票 × 交易日`` 布尔表。

    Tushare ``stock_st`` 返回的只是 ST 股票行；只有在接口请求成功且交易日历
    完整时，缺席的股票/日期才能安全解释为 ``is_st=False``。
    """
    pro = get_pro()
    pool = sorted(set(str(code) for code in pool))
    if not pool:
        raise ValueError("pool 为空")

    start_d = start.replace("-", "")
    end_d = end.replace("-", "")
    if start_d < "20160101":
        raise ValueError("Tushare stock_st 历史从 2016-01-01 开始")

    # 必须对请求区间发起一次成功的官方日历请求；部分本地缓存不能证明
    # 缺席日期是休市日，更不能据此把 stock_st 缺席解释为非 ST。
    calendar = _retry(
        pro.trade_cal,
        exchange="SSE",
        start_date=start_d,
        end_date=end_d,
        is_open="1",
    )
    if calendar is None or calendar.empty:
        raise ValueError(f"{start} ~ {end} 的 Tushare trade_cal 返回空结果")
    date_column = next(
        (name for name in ("cal_date", "trade_date", "date") if name in calendar.columns),
        None,
    )
    if date_column is None:
        raise ValueError("Tushare trade_cal 响应缺少日期列")
    if "is_open" in calendar.columns:
        is_open = pd.to_numeric(calendar["is_open"], errors="coerce").fillna(0)
        calendar = calendar[is_open.eq(1)]
    trading_dates = (
        calendar[date_column]
        .astype(str)
        .loc[lambda values: values.between(start_d, end_d)]
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    if not trading_dates:
        raise ValueError(f"{start} ~ {end} 没有可用交易日历")

    st_pieces = []
    for index, code in enumerate(pool, 1):
        logger.info(f"[{index}/{len(pool)}] stock_st {code}: {start_d} ~ {end_d}")
        offset = 0
        while True:
            page = _retry(
                pro.stock_st,
                ts_code=code,
                start_date=start_d,
                end_date=end_d,
                limit=1000,
                offset=offset,
            )
            if page is None or page.empty:
                break
            st_pieces.append(page)
            if len(page) < 1000:
                break
            offset += len(page)
        time.sleep(SLEEP_BETWEEN_CALLS)

    st_rows = (
        pd.concat(st_pieces, ignore_index=True)
        if st_pieces
        else pd.DataFrame(columns=["ts_code", "trade_date"])
    )
    st_keys = set(
        zip(
            st_rows.get("ts_code", pd.Series(dtype=str)).astype(str),
            st_rows.get("trade_date", pd.Series(dtype=str)).astype(str),
        )
    )
    complete = pd.MultiIndex.from_product(
        [pool, trading_dates],
        names=["ts_code", "trade_date"],
    ).to_frame(index=False)
    complete["is_st"] = [
        (code, trade_date) in st_keys
        for code, trade_date in zip(complete["ts_code"], complete["trade_date"])
    ]

    existing = _load_existing("st_status")
    if not existing.empty:
        existing_dates = existing["trade_date"].astype(str)
        replace_mask = (
            existing["ts_code"].astype(str).isin(pool)
            & existing_dates.between(start_d, end_d)
        )
        complete = pd.concat(
            [existing.loc[~replace_mask], complete],
            ignore_index=True,
        )
    complete = (
        complete.drop_duplicates(["ts_code", "trade_date"], keep="last")
        .sort_values(["ts_code", "trade_date"])
        .reset_index(drop=True)
    )
    path = _save_parquet(complete, "st_status")
    logger.info(
        f"st_status: {len(complete)} 行，"
        f"{int(complete['is_st'].sum())} 个 ST 股票日 -> {path}"
    )
    return complete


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

    report["status"] = (
        "ok"
        if all(v["nulls"].get("close", 0) == 0 for v in report["per_stock"].values())
        else "has_nulls"
    )
    return report
