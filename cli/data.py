"""数据层 CLI。

用法:
    python -m cli.data list-universe
    python -m cli.data pull --start 2023-01-01 --end 2025-12-31 [--pool stock_pool.csv]
    python -m cli.data check
    python -m cli.data status
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from pprint import pformat

# 让 `from src.xxx import ...` 能工作
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from loguru import logger  # noqa: E402

from src.utils.paths import ensure_dirs  # noqa: E402
from src.utils.tushare_client import get_pro  # noqa: E402
from src.data_layer.universe import (  # noqa: E402
    list_universes,
    load_universe_from_csv,
    get_default_universe,
)
from src.data_layer.tushare_fetcher import (  # noqa: E402
    fetch_stock_basic,
    fetch_trade_cal,
    fetch_daily,
    fetch_adj_factor,
    fetch_daily_basic,
    fetch_st_status,
    check_daily,
)
from src.data_layer.qlib_converter import convert as qlib_convert  # noqa: E402


def _setup_logger():
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | {level} | {message}")


def cmd_list_universe(args):
    """列出可用股票池。"""
    files = list_universes()
    if not files:
        pool = get_default_universe()
        print(f"📋 stock_pool.csv（包内默认，只读）  ({len(pool)} 只)")
        for code in pool:
            print(f"   - {code}")
        return
    for f in files:
        pool = load_universe_from_csv(f)
        print(f"📋 {f.name}  ({len(pool)} 只)")
        for c in pool:
            print(f"   - {c}")


def _resolve_pool(args) -> list[str]:
    if args.pool:
        path = Path(args.pool)
        return load_universe_from_csv(path)
    return get_default_universe()


def cmd_pull(args):
    """拉取数据。"""
    ensure_dirs()
    pool = _resolve_pool(args)
    logger.info(f"股票池: {pool}")

    if args.table in ("all", "stock_basic"):
        fetch_stock_basic()
    if args.table in ("all", "trade_cal"):
        fetch_trade_cal(args.start, args.end)
    if args.table in ("all", "daily"):
        fetch_daily(pool, args.start, args.end, incremental=not args.full)
    if args.table in ("all", "adj_factor"):
        fetch_adj_factor(pool, args.start, args.end)
    if args.table in ("all", "daily_basic"):
        fetch_daily_basic(pool, args.start, args.end)
    if args.table in ("all", "st_status"):
        fetch_st_status(pool, args.start, args.end)
    logger.info("✅ 拉取完成")


def cmd_check(args):
    """检查数据完整性。"""
    if args.table in ("all", "daily"):
        report = check_daily()
        print(pformat(report, sort_dicts=False, width=120))


def cmd_status(args):
    """快速状态总览。"""
    from src.utils.paths import RAW_DIR
    print("📦 data/raw/ 内容：")
    if not RAW_DIR.exists():
        print("  (目录不存在)")
        return
    for d in sorted(RAW_DIR.iterdir()):
        if d.is_dir():
            files = list(d.iterdir())
            total_size = sum(f.stat().st_size for f in files)
            print(f"  {d.name}/  {len(files)} 文件, {total_size/1024:.1f} KB")


def cmd_convert(args):
    """把 Parquet 转 Qlib bin 格式。"""
    ensure_dirs()
    pool = _resolve_pool(args) if args.pool else None
    fields = None
    if args.fields:
        fields = [f.strip() for f in args.fields.split(",") if f.strip()]
    report = qlib_convert(
        pool=pool,
        fields=fields,
        clean=args.clean,
        allow_calendar_fallback=args.allow_calendar_fallback,
    )
    print(pformat(report, sort_dicts=False, width=120))


def main():
    _setup_logger()
    parser = argparse.ArgumentParser(description="QuantFactory 数据层 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-universe", help="列出股票池").set_defaults(func=cmd_list_universe)

    p_pull = sub.add_parser("pull", help="拉取数据")
    p_pull.add_argument("--table", default="all",
                       choices=[
                           "all", "stock_basic", "trade_cal", "daily",
                           "adj_factor", "daily_basic", "st_status",
                       ])
    p_pull.add_argument("--start", default="2023-01-01")
    p_pull.add_argument("--end", default="2025-12-31")
    p_pull.add_argument("--pool", default=None, help="股票池 CSV 路径")
    p_pull.add_argument("--full", action="store_true", help="全量重拉（覆盖已有）")
    p_pull.set_defaults(func=cmd_pull)

    p_check = sub.add_parser("check", help="检查数据完整性")
    p_check.add_argument("--table", default="daily", choices=["all", "daily"])
    p_check.set_defaults(func=cmd_check)

    sub.add_parser("status", help="快速状态总览").set_defaults(func=cmd_status)

    p_conv = sub.add_parser("convert", help="Parquet → Qlib bin")
    p_conv.add_argument("--pool", default=None, help="股票池 CSV 路径（None=用全部）")
    p_conv.add_argument("--fields", default=None, help="逗号分隔字段列表，None=默认")
    p_conv.add_argument("--clean", action="store_true", help="清空 target_dir 再转换")
    p_conv.add_argument(
        "--allow-calendar-fallback",
        action="store_true",
        help="缺少官方 trade_cal 时显式降级为 daily 日期并集（低置信度）",
    )
    p_conv.set_defaults(func=cmd_convert)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
