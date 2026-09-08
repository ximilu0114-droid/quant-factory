"""数据层 CLI。

用法:
    python -m cli.data list-universe
    python -m cli.data pull --start 2023-01-01 --end 2025-12-31 [--pool stock_pool.csv]
    python -m cli.data check
    python -m cli.data status
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from pprint import pformat

# 让 `from src.xxx import ...` 能工作
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from loguru import logger

from cli._research_gate import add_data_snapshot_args, add_run_gate_args, preflight
from src.data_access import (
    AccessPurpose,
    AuditLedger,
    DataAccessDenied,
    DataPlane,
    DateWindow,
    DevDataSession,
    ImmutableDevSnapshotStore,
    RunDataContext,
    default_audit_path,
    open_legacy_dev_session,
    open_runtime_dev_session,
)
from src.data_layer.benchmark import (
    attest_benchmark_semantics,
    bind_owner_benchmark_semantics_approval,
    load_sealed_benchmark_series,
)
from src.data_layer.benchmark_evidence import capture_official_csi_benchmark_evidence
from src.data_layer.data_quality import (
    assess_sealed_snapshot_quality,
    compare_sealed_snapshot_revisions,
)
from src.data_layer.index_discovery import (
    discover_index_pool_from_environment,
    read_index_pool_discovery,
)
from src.data_layer.qlib_converter import assert_conversion_available
from src.data_layer.qlib_converter import convert as qlib_convert
from src.data_layer.staged_ingest import (
    describe_tushare_ingest_plan,
    publish_tushare_dev_snapshot_from_environment,
    validate_tushare_ingest_plan,
)
from src.data_layer.tushare_fetcher import (
    assert_mutable_ingest_available,
    check_daily,
    fetch_adj_factor,
    fetch_daily,
    fetch_daily_basic,
    fetch_stock_basic,
    fetch_trade_cal,
)
from src.data_layer.tushare_policy import TushareEndpoint
from src.data_layer.universe import (
    get_default_universe,
    get_pool,
    list_pools,
    load_universe_from_csv,
)
from src.research_protocol import RunPurpose
from src.utils.paths import DEV_SNAPSHOTS_DIR, INGEST_STAGING_DIR, UNIVERSE_DIR, ensure_dirs

PULL_TABLE_CHOICES = (
    "all",
    "stock_basic",
    "trade_cal",
    "daily",
    "adj_factor",
    "daily_basic",
)
DEFAULT_SNAPSHOT_ENDPOINTS = (
    TushareEndpoint.STOCK_BASIC,
    TushareEndpoint.TRADE_CAL,
    TushareEndpoint.DAILY,
    TushareEndpoint.ADJ_FACTOR,
    TushareEndpoint.DAILY_BASIC,
    TushareEndpoint.STK_LIMIT,
    TushareEndpoint.SUSPEND_D,
    TushareEndpoint.DIVIDEND,
)


def _setup_logger():
    logger.remove()
    logger.add(
        sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | {level} | {message}"
    )


def cmd_list_universe(args):
    """列出可用股票池。"""
    preflight(args, RunPurpose.DATA_CONVERT, research_capable=False)
    pools = list_pools()
    if not pools:
        pool = get_default_universe()
        print(f"📋 stock_pool.csv（包内默认，只读）  ({len(pool)} 只)")
        for code in pool:
            print(f"   - {code}")
        return
    for item in pools:
        pool = get_pool(item["name"])
        print(f"📋 {item['name']}  ({len(pool)} 只)  {item['description']}")
        for c in pool:
            print(f"   - {c}")


def _resolve_pool(args) -> list[str]:
    if args.pool:
        path = Path(args.pool)
        return load_universe_from_csv(path)
    return get_default_universe()


def cmd_pull(args):
    """拉取数据。"""
    preflight(
        args,
        RunPurpose.DATA_PULL,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    assert_mutable_ingest_available()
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
    logger.info("✅ 拉取完成")


def cmd_publish_snapshot(args):
    """Capture and atomically publish an immutable Tushare DEV snapshot."""
    authorization = preflight(
        args,
        RunPurpose.DATA_PULL,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    window = DateWindow(args.start, args.end)
    protocol_hash = (
        getattr(authorization, "protocol_provenance_hash", "") or authorization.protocol_hash
    )
    explicit_index_codes = tuple(
        code.strip().upper() for code in args.index_codes.split(",") if code.strip()
    )
    discovery_path = getattr(args, "index_discovery", None)
    if discovery_path:
        try:
            discovery = read_index_pool_discovery(discovery_path)
        except DataAccessDenied as exc:
            raise SystemExit(str(exc)) from None
        if discovery.window != window:
            raise SystemExit("[BLOCKED] index discovery 与 snapshot window 不一致")
        if explicit_index_codes and explicit_index_codes != discovery.index_codes:
            raise SystemExit("[BLOCKED] --index-codes 与 index discovery 不一致")
        pool = list(discovery.constituents)
        index_codes = discovery.index_codes
    else:
        pool = _resolve_pool(args)
        index_codes = explicit_index_codes
    tables = _parse_snapshot_tables(args.tables)
    fields = tuple(field.strip().lower() for field in args.fields.split(",") if field.strip())
    benchmark_codes = tuple(
        code.strip().upper()
        for code in getattr(args, "benchmark_codes", "").split(",")
        if code.strip()
    )
    try:
        validate_tushare_ingest_plan(
            window=window,
            pool=pool,
            tables=tables,
            fields=fields,
            index_codes=index_codes,
            benchmark_codes=benchmark_codes,
        )
    except DataAccessDenied as exc:
        raise SystemExit(str(exc)) from None
    if getattr(args, "plan_only", False):
        summary = describe_tushare_ingest_plan(
            window=window,
            pool=pool,
            tables=tables,
            fields=fields,
            index_codes=index_codes,
            benchmark_codes=benchmark_codes,
        )
        print(
            pformat(
                {
                    "status": "PLAN_ONLY",
                    "network_started": False,
                    "snapshot_created": False,
                    "proxy_mode": getattr(args, "proxy_mode", "system"),
                    **dict(summary),
                },
                sort_dicts=False,
                width=120,
            )
        )
        return
    context = RunDataContext(
        run_id=authorization.run_id,
        actor="cli.data.publish_snapshot",
        protocol_hash=protocol_hash,
        snapshot_id=args.snapshot_id,
        plane=DataPlane.DEV,
        purpose=AccessPurpose.INGEST,
    )
    staging_parent = Path(args.staging_dir).expanduser()
    store = ImmutableDevSnapshotStore(
        Path(args.store_dir).expanduser(),
        audit=AuditLedger(
            Path(args.data_audit_ledger).expanduser()
            if getattr(args, "data_audit_ledger", None)
            else default_audit_path()
        ),
    )
    try:
        published = publish_tushare_dev_snapshot_from_environment(
            context=context,
            snapshot_store=store,
            staging_parent=staging_parent,
            window=window,
            pool=pool,
            tables=tables,
            fields=fields,
            locked_oos_start=authorization.locked_oos_start,
            index_codes=index_codes,
            benchmark_codes=benchmark_codes,
            proxy_mode=getattr(args, "proxy_mode", "system"),
        )
    except DataAccessDenied as exc:
        raise SystemExit(str(exc)) from None
    print(
        pformat(
            {
                "status": "PUBLISHED",
                "proxy_mode": getattr(args, "proxy_mode", "system"),
                "snapshot_id": published.manifest.snapshot_id,
                "manifest_hash": published.manifest_hash,
                "market_coverage": published.manifest.coverage.to_dict(),
                "max_information_date": published.max_event_date.isoformat(),
                "file_count": published.manifest.file_count,
                "snapshot_root": str(published.snapshot_root),
                "coverage_report": published.manifest.coverage_report(),
            },
            sort_dicts=False,
            width=120,
        )
    )


def cmd_discover_index_pool(args) -> None:
    """Publish a planning-only historical index constituent union."""
    authorization = preflight(
        args,
        RunPurpose.DATA_PULL,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    protocol_hash = (
        getattr(authorization, "protocol_provenance_hash", "") or authorization.protocol_hash
    )
    index_codes = tuple(
        code.strip().upper() for code in args.index_codes.split(",") if code.strip()
    )
    output = (
        Path(args.output).expanduser()
        if args.output
        else UNIVERSE_DIR / f"index-discovery-{args.discovery_id}.json"
    )
    context = RunDataContext(
        run_id=authorization.run_id,
        actor="cli.data.discover_index_pool",
        protocol_hash=protocol_hash,
        snapshot_id=args.discovery_id,
        plane=DataPlane.DEV,
        purpose=AccessPurpose.INGEST,
    )
    try:
        discovery = discover_index_pool_from_environment(
            context=context,
            audit=AuditLedger(default_audit_path()),
            window=DateWindow(args.start, args.end),
            index_codes=index_codes,
            discovery_id=args.discovery_id,
            output_path=output,
            locked_oos_start=authorization.locked_oos_start,
        )
    except DataAccessDenied as exc:
        raise SystemExit(str(exc)) from None
    print(
        pformat(
            {
                "status": "PLANNING_ONLY",
                "research_ready": False,
                "discovery_id": discovery.discovery_id,
                "discovery_hash": discovery.discovery_hash,
                "window": discovery.window.to_dict(),
                "index_codes": list(discovery.index_codes),
                "constituent_count": len(discovery.constituents),
                "request_count": len(discovery.request_evidence),
                "output": str(output),
                "required_next_step": "FINAL_SNAPSHOT_MUST_RECAPTURE_INDEX_WEIGHT",
            },
            sort_dicts=False,
            width=120,
        )
    )


def _parse_snapshot_tables(value: str) -> tuple[TushareEndpoint, ...]:
    names = tuple(name.strip().lower() for name in value.split(",") if name.strip())
    if names == ("all",):
        return DEFAULT_SNAPSHOT_ENDPOINTS
    if not names or "all" in names:
        raise DataAccessDenied("--tables 必须是 all 或逗号分隔的明确 endpoint")
    try:
        return tuple(TushareEndpoint(name) for name in names)
    except ValueError as exc:
        raise DataAccessDenied(f"--tables 含未支持 endpoint: {names}") from exc


def cmd_check(args):
    """检查数据完整性。"""
    authorization = preflight(args, RunPurpose.DATA_CONVERT, research_capable=False)
    if args.table in ("all", "daily"):
        data_session = _open_legacy_read_session(authorization, actor="cli.data.check")
        report = check_daily(data_session=data_session)
        print(pformat(report, sort_dicts=False, width=120))


def cmd_status(args):
    """快速状态总览。"""
    authorization = preflight(args, RunPurpose.DATA_CONVERT, research_capable=False)
    data_session = _open_legacy_read_session(authorization, actor="cli.data.status")
    raw_root = data_session.raw_root()

    print("📦 data/raw/ 内容：")
    for item in _authorized_raw_tree(data_session, raw_root):
        if item.relative.parent != Path(".") or not item.path.is_dir():
            continue
        files = [child for child in item.children if child.path.is_file()]
        total_size = sum(child.path.stat().st_size for child in files)
        print(f"  {item.relative.name}/  {len(files)} 文件, {total_size/1024:.1f} KB")


def _open_quality_session(args, authorization, *, snapshot_id: str, actor: str) -> DevDataSession:
    if not isinstance(snapshot_id, str) or not snapshot_id.strip():
        raise SystemExit("[BLOCKED] M1 质量报告必须显式选择 sealed --data-snapshot")
    try:
        return open_runtime_dev_session(
            authorization,
            start=args.start,
            end=args.end,
            actor=actor,
            snapshot_id=snapshot_id.strip(),
            snapshot_store_dir=args.snapshot_store,
            audit_path=args.data_audit_ledger,
        )
    except DataAccessDenied as exc:
        raise SystemExit(str(exc)) from None


def cmd_assess_snapshot(args) -> None:
    """Print one deterministic, manifest-bound M1 quality report."""
    authorization = preflight(
        args,
        RunPurpose.DATA_CONVERT,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    session = _open_quality_session(
        args,
        authorization,
        snapshot_id=args.data_snapshot,
        actor="cli.data.assess_snapshot",
    )
    try:
        report = assess_sealed_snapshot_quality(session)
    except DataAccessDenied as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True, indent=2))


def cmd_compare_snapshots(args) -> None:
    """Compare provider response contents only where request scopes match."""
    authorization = preflight(
        args,
        RunPurpose.DATA_CONVERT,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    previous = _open_quality_session(
        args,
        authorization,
        snapshot_id=args.previous_snapshot,
        actor="cli.data.compare_snapshots.previous",
    )
    current = _open_quality_session(
        args,
        authorization,
        snapshot_id=args.data_snapshot,
        actor="cli.data.compare_snapshots.current",
    )
    try:
        report = compare_sealed_snapshot_revisions(previous, current)
    except DataAccessDenied as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True, indent=2))


def cmd_capture_benchmark_evidence(args) -> None:
    """Capture official CSI bytes for an explicit sealed Tushare benchmark."""
    authorization = preflight(
        args,
        RunPurpose.DATA_CONVERT,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    session = _open_quality_session(
        args,
        authorization,
        snapshot_id=args.data_snapshot,
        actor="cli.data.capture_benchmark_evidence",
    )
    try:
        benchmark = load_sealed_benchmark_series(session, args.benchmark_index)
        captured = capture_official_csi_benchmark_evidence(
            benchmark,
            output_dir=args.output,
        )
    except DataAccessDenied as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(captured.to_dict(), ensure_ascii=False, sort_keys=True, indent=2))


def cmd_verify_benchmark_evidence(args) -> None:
    """Verify evidence and optionally bind an explicit owner decision record."""
    authorization = preflight(
        args,
        RunPurpose.DATA_CONVERT,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    session = _open_quality_session(
        args,
        authorization,
        snapshot_id=args.data_snapshot,
        actor="cli.data.verify_benchmark_evidence",
    )
    try:
        benchmark = load_sealed_benchmark_series(session, args.benchmark_index)
        verified = attest_benchmark_semantics(
            benchmark,
            evidence_dir=args.evidence,
            max_absolute_error=args.max_absolute_error,
        )
        owner_approval = getattr(args, "owner_approval", None)
        if owner_approval is not None:
            verified = bind_owner_benchmark_semantics_approval(
                verified,
                approval_path=owner_approval,
            )
    except DataAccessDenied as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(verified.diagnostics(), ensure_ascii=False, sort_keys=True, indent=2))


def _open_legacy_read_session(authorization, *, actor: str) -> DevDataSession:
    """Bind whole-cache legacy inspection to an actor-specific DEV session."""
    return open_legacy_dev_session(
        authorization,
        start=date.min,
        end=date.max,
        actor=actor,
    )


class _AuthorizedRawEntry:
    """One verified RAW path and its recursively verified direct children."""

    def __init__(self, relative: Path, path: Path, children: list[_AuthorizedRawEntry]):
        self.relative = relative
        self.path = path
        self.children = children


def _authorized_raw_tree(data_session: DevDataSession, root: Path) -> list[_AuthorizedRawEntry]:
    """Enumerate RAW only after authorizing every visited resource.

    Directories are authorized before being enumerated.  The gateway rejects
    symlinks, so a link anywhere in this inspection makes ``status`` fail closed.
    """

    def visit(directory: Path, relative: Path) -> list[_AuthorizedRawEntry]:
        entries: list[_AuthorizedRawEntry] = []
        for candidate in sorted(directory.iterdir()):
            candidate_relative = relative / candidate.name
            authorized = data_session.raw_resource(candidate_relative)
            children = visit(authorized, candidate_relative) if authorized.is_dir() else []
            entries.append(_AuthorizedRawEntry(candidate_relative, authorized, children))
        return entries

    return visit(root, Path("."))


def cmd_convert(args):
    """把 Parquet 转 Qlib bin 格式。"""
    preflight(args, RunPurpose.DATA_CONVERT, research_capable=False)
    assert_conversion_available()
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

    p_list = sub.add_parser("list-universe", help="列出股票池")
    add_run_gate_args(p_list)
    p_list.set_defaults(func=cmd_list_universe)

    p_pull = sub.add_parser("pull", help="拉取数据")
    add_run_gate_args(p_pull)
    p_pull.add_argument(
        "--table",
        default="all",
        choices=PULL_TABLE_CHOICES,
    )
    p_pull.add_argument("--start", default="2023-01-01")
    p_pull.add_argument("--end", default="2025-12-31")
    p_pull.add_argument("--pool", default=None, help="股票池 CSV 路径")
    p_pull.add_argument("--full", action="store_true", help="全量重拉（覆盖已有）")
    p_pull.set_defaults(func=cmd_pull)

    p_publish = sub.add_parser(
        "publish-snapshot",
        help="逐请求拉取、转换并原子发布不可变 DEV snapshot",
    )
    add_run_gate_args(p_publish)
    p_publish.add_argument("--snapshot-id", required=True)
    p_publish.add_argument("--start", required=True)
    p_publish.add_argument("--end", required=True)
    pool_source = p_publish.add_mutually_exclusive_group(required=True)
    pool_source.add_argument("--pool", help="显式股票池 CSV 路径")
    pool_source.add_argument(
        "--index-discovery",
        help="规划期 index-discovery JSON；正式发布会重新抓取并封存 index_weight",
    )
    p_publish.add_argument(
        "--tables",
        required=True,
        help=(
            "all（含 suspend_d/dividend，不含需要额外参数的 "
            "index_daily/index_weight）或逗号分隔的 "
            "stock_basic,trade_cal,daily,adj_factor,daily_basic,stk_limit,suspend_d,dividend,"
            "index_daily,index_weight"
        ),
    )
    p_publish.add_argument(
        "--fields",
        required=True,
        help=("显式逗号分隔 Qlib 字段，例如 " "close,volume,amount,adj_factor,up_limit,down_limit"),
    )
    p_publish.add_argument(
        "--index-codes",
        default="",
        help=(
            "显式逗号分隔历史成分指数代码（如 000300.SH）；" "仅在 --tables 含 index_weight 时提供"
        ),
    )
    p_publish.add_argument(
        "--benchmark-codes",
        default="",
        help=(
            "显式逗号分隔基准指数代码（如 000300.SH）；"
            "仅在 --tables 含 index_daily 时提供，不推断价格/全收益口径"
        ),
    )
    p_publish.add_argument("--store-dir", default=str(DEV_SNAPSHOTS_DIR))
    p_publish.add_argument("--staging-dir", default=str(INGEST_STAGING_DIR))
    p_publish.add_argument(
        "--proxy-mode",
        choices=("system", "direct"),
        default="system",
        help="显式选择本次 HTTPS 路由；direct 仅绕过此 client 的代理，仍验 TLS，不自动回退",
    )
    p_publish.add_argument(
        "--data-audit-ledger",
        default=None,
        help="显式指定发布事件写入的 append-only data audit ledger",
    )
    p_publish.add_argument(
        "--plan-only",
        action="store_true",
        help="只校验并输出脱敏请求成本；不创建 store/staging，不联网",
    )
    p_publish.set_defaults(func=cmd_publish_snapshot)

    p_discover = sub.add_parser(
        "discover-index-pool",
        help="只为 snapshot 请求规划发现历史指数成分（不属于研究证据）",
    )
    add_run_gate_args(p_discover)
    p_discover.add_argument("--discovery-id", required=True)
    p_discover.add_argument("--start", required=True)
    p_discover.add_argument("--end", required=True)
    p_discover.add_argument(
        "--index-codes",
        required=True,
        help="显式逗号分隔指数代码，例如 000300.SH",
    )
    p_discover.add_argument(
        "--output",
        default=None,
        help="默认 data/universe/index-discovery-<id>.json；文件只创建一次",
    )
    p_discover.set_defaults(func=cmd_discover_index_pool)

    p_check = sub.add_parser("check", help="检查数据完整性")
    add_run_gate_args(p_check)
    p_check.add_argument("--table", default="daily", choices=["all", "daily"])
    p_check.set_defaults(func=cmd_check)

    p_status = sub.add_parser("status", help="快速状态总览")
    add_run_gate_args(p_status)
    p_status.set_defaults(func=cmd_status)

    p_assess = sub.add_parser(
        "assess-snapshot",
        help="扫描 sealed snapshot 的日历、行情、生命周期和未知状态",
    )
    add_run_gate_args(p_assess)
    add_data_snapshot_args(p_assess, required=True)
    p_assess.add_argument("--start", required=True)
    p_assess.add_argument("--end", required=True)
    p_assess.set_defaults(func=cmd_assess_snapshot)

    p_compare = sub.add_parser(
        "compare-snapshots",
        help="在相同 request scope 上比较两个 sealed snapshot 的响应内容",
    )
    add_run_gate_args(p_compare)
    add_data_snapshot_args(p_compare, required=True)
    p_compare.add_argument("--previous-snapshot", required=True)
    p_compare.add_argument("--start", required=True)
    p_compare.add_argument("--end", required=True)
    p_compare.set_defaults(func=cmd_compare_snapshots)

    p_benchmark_evidence = sub.add_parser(
        "capture-benchmark-evidence",
        help="抓取官方 CSI 基准口径/点位证据，不自动审批误差容差",
    )
    add_run_gate_args(p_benchmark_evidence)
    add_data_snapshot_args(p_benchmark_evidence, required=True)
    p_benchmark_evidence.add_argument("--start", required=True)
    p_benchmark_evidence.add_argument("--end", required=True)
    p_benchmark_evidence.add_argument(
        "--benchmark-index",
        required=True,
        help="sealed index_daily 代码；当前官方映射为 000300.SH 或 H00300.CSI",
    )
    p_benchmark_evidence.add_argument(
        "--output",
        required=True,
        help="全新、不可覆盖的 evidence 目录（父目录必须已存在且安全）",
    )
    p_benchmark_evidence.set_defaults(func=cmd_capture_benchmark_evidence)

    p_verify_benchmark = sub.add_parser(
        "verify-benchmark-evidence",
        help="用显式容差复验已捕获基准证据，不代替 owner 批准",
    )
    add_run_gate_args(p_verify_benchmark)
    add_data_snapshot_args(p_verify_benchmark, required=True)
    p_verify_benchmark.add_argument("--start", required=True)
    p_verify_benchmark.add_argument("--end", required=True)
    p_verify_benchmark.add_argument("--benchmark-index", required=True)
    p_verify_benchmark.add_argument("--evidence", required=True)
    p_verify_benchmark.add_argument("--max-absolute-error", required=True, type=float)
    p_verify_benchmark.add_argument(
        "--owner-approval",
        default=None,
        help=(
            "绑定与本次 attestation 精确一致的 owner semantics 决策 JSON；"
            "该记录不等于密码学签名，也不选择所有 campaign 的默认基准"
        ),
    )
    p_verify_benchmark.set_defaults(func=cmd_verify_benchmark_evidence)

    p_conv = sub.add_parser("convert", help="Parquet → Qlib bin")
    add_run_gate_args(p_conv)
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
