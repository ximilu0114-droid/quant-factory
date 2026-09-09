"""Discover a survivorship-aware full-market pool, then use the sealed ingestion pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from types import SimpleNamespace

import pandas as pd

from src.data_access import (
    AccessPurpose,
    AuditLedger,
    DataPlane,
    DateWindow,
    RunDataContext,
    default_audit_path,
)
from src.data_layer.data_quality import _load_lifecycle
from src.data_layer.market_universe import PointInTimeMarketUniverse, is_a_share
from src.data_layer.staged_ingest import (
    _assert_before_locked_boundary,
    _build_plan,
    _normalize_provider_response,
    _open_environment_client,
    _request_with_retry,
    _validate_response,
    describe_tushare_ingest_plan,
)
from src.data_layer.tushare_policy import TushareEndpoint
from src.research_protocol import RunPurpose, authorize_run
from src.utils.paths import DATA_DIR, INGEST_STAGING_DIR, PROJECT_ROOT, UNIVERSE_DIR
from src.utils.redaction import redact_secrets

STATUS_DIR = DATA_DIR / "web" / "market-data-status"
TABLES = (
    "stock_basic,trade_cal,daily,adj_factor,daily_basic,stk_limit,suspend_d,dividend,index_daily"
)
FIELDS = "open,high,low,close,pre_close,volume,amount,adj_factor,up_limit,down_limit"


def write_status(snapshot_id: str, payload: dict) -> None:
    STATUS_DIR.mkdir(parents=True, exist_ok=True)
    target = STATUS_DIR / f"{snapshot_id}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(
            {**payload, "snapshot_id": snapshot_id, "updated_at": datetime.now(UTC).isoformat()},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    temporary.replace(target)


def latest_status() -> dict:
    paths = sorted(
        STATUS_DIR.glob("studio-market-*.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    return (
        json.loads(paths[0].read_text())
        if paths
        else {"state": "not_started", "message": "尚未开始全市场整理"}
    )


def discover_pool(window: DateWindow, snapshot_id: str, *, proxy_mode: str = "direct") -> list[str]:
    """Discovery is planning only; final publication repeats and seals stock_basic."""
    auth = authorize_run(
        mode="demo",
        purpose=RunPurpose.DATA_PULL,
        research_capable=False,
        start=str(window.start),
        end=str(window.end),
    )
    _assert_before_locked_boundary(window, datetime.now(UTC), auth.locked_oos_start)
    context = RunDataContext(
        run_id=auth.run_id,
        actor="cli.market_data.discovery",
        protocol_hash=auth.protocol_provenance_hash or auth.protocol_hash,
        snapshot_id=snapshot_id,
        plane=DataPlane.DEV,
        purpose=AccessPurpose.INGEST,
    )
    plan = _build_plan(
        window=window,
        pool=["000001.SZ"],
        tables=["stock_basic", "daily", "trade_cal"],
        fields=["close"],
    )
    client = _open_environment_client(proxy_mode=proxy_mode)
    shards = []
    for request in plan.requests:
        if request.endpoint is not TushareEndpoint.STOCK_BASIC:
            continue
        response, _ = _request_with_retry(
            context=context,
            client=client,
            request=request,
            audit=AuditLedger(default_audit_path()),
            sleep=time.sleep,
        )
        frame, _ = _normalize_provider_response(request, response)
        if frame.empty and not len(frame.columns):
            frame = pd.DataFrame(columns=str(request.params["fields"]).split(","))
        _validate_response(request, frame)
        shards.append(SimpleNamespace(frame=frame, request={"params": dict(request.params)}))
    codes = tuple(
        sorted(
            {str(code) for shard in shards for code in shard.frame.ts_code if is_a_share(str(code))}
        )
    )
    lifecycle, anomalies = _load_lifecycle(tuple(shards), requested_codes=codes)
    if anomalies or any(
        listed is None or (status == "D" and delisted is None)
        for listed, delisted, status in lifecycle.values()
    ):
        raise ValueError("股票上市/退市日期缺失或冲突，不能把缺失股票静默排除")
    universe = PointInTimeMarketUniverse(
        tuple(
            (code, listed, delisted) for code, (listed, delisted, _) in sorted(lifecycle.items())
        ),
        window,
    )
    return sorted(universe.members_between(str(window.start), str(window.end)))


def run_market_ingest(snapshot_id: str, start: str, end: str) -> None:
    """Run a full snapshot job with visible capture counts, preserving the original dataset."""
    import re

    if not re.fullmatch(r"studio-market-[a-zA-Z0-9-]{1,90}", snapshot_id):
        raise ValueError("全市场数据批次标识无效")
    window = DateWindow(start, end)
    status = {
        "state": "discovering",
        "message": "正在整理历史上市与退市股票名单",
        "start": start,
        "end": end,
        "current": 0,
        "total": 0,
    }
    write_status(snapshot_id, status)
    try:
        pool = discover_pool(window, snapshot_id)
        plan = dict(
            describe_tushare_ingest_plan(
                window=window,
                pool=pool,
                tables=TABLES.split(","),
                fields=FIELDS.split(","),
                benchmark_codes=["000300.SH"],
            )
        )
        UNIVERSE_DIR.mkdir(parents=True, exist_ok=True)
        pool_file = UNIVERSE_DIR / f"{snapshot_id}.csv"
        with pool_file.open("x", encoding="utf-8") as output:
            output.write("ts_code\n" + "\n".join(pool) + "\n")
        status.update(
            state="capturing",
            message="正在下载全市场原始数据",
            pool_size=len(pool),
            total=plan["request_count"],
            minimum_seconds=plan["minimum_rate_limit_seconds"],
            rate_limit=plan["rate_limit_requests_per_minute"],
        )
        write_status(snapshot_id, status)
        command = [
            sys.executable,
            "-u",
            "-B",
            "-m",
            "cli.data",
            "publish-snapshot",
            "--run-mode",
            "demo",
            "--snapshot-id",
            snapshot_id,
            "--start",
            start,
            "--end",
            end,
            "--pool",
            str(pool_file),
            "--tables",
            TABLES,
            "--fields",
            FIELDS,
            "--benchmark-codes",
            "000300.SH",
            "--proxy-mode",
            "direct",
        ]
        # Child stays in this task's process group so the Web stop action ends both.
        with subprocess.Popen(command, cwd=PROJECT_ROOT) as process:
            while process.poll() is None:
                roots = list(INGEST_STAGING_DIR.glob(f".ingest-{snapshot_id}-*"))
                count = sum(1 for root in roots for _ in (root / "raw").rglob("*.parquet"))
                status.update(current=count)
                if count >= status["total"]:
                    status.update(
                        state="validating", message="原始数据下载完成，正在转换和校验；尚未切换"
                    )
                write_status(snapshot_id, status)
                time.sleep(5)
            if process.returncode:
                raise RuntimeError("数据来源或完整性校验失败，请查看任务日志；未切换现有数据")
        status.update(
            state="done",
            current=status["total"],
            message="全市场数据快照已保存；回测前仍会核对公司行动和交易数据",
        )
        write_status(snapshot_id, status)
    except Exception as exc:
        write_status(snapshot_id, {**status, "state": "error", "message": redact_secrets(exc)})
        raise
