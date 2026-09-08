"""Unified Web planning and terminable publication of immutable DEV snapshots."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from dotenv import dotenv_values

from src.data_access import DataAccessDenied, DateWindow
from src.data_layer.staged_ingest import (
    describe_tushare_ingest_plan,
    validate_tushare_ingest_plan,
)
from src.data_layer.tushare_policy import TushareEndpoint
from src.data_layer.universe import get_pool, list_pools
from src.research_protocol import PROTOCOLS_DIR, from_yaml
from src.utils.paths import DEV_SNAPSHOTS_DIR, INGEST_STAGING_DIR, PROJECT_ROOT
from src.web.process_jobs import TerminableProcessSpec, run_subprocess_as_job
from src.web.runtime_config import data_audit_ledger_path

_ENV_PATH = PROJECT_ROOT / ".env"
_PASSTHROUGH_ENV = (
    "PATH",
    "PYTHONPATH",
    "LANG",
    "LC_ALL",
    "TZ",
    "TMPDIR",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "CONDA_PREFIX",
    "DYLD_LIBRARY_PATH",
    "LD_LIBRARY_PATH",
)


class DataAdminError(ValueError):
    """A snapshot plan or publication request is unavailable or unsafe."""


def _sealed_protocol_options() -> list[dict[str, object]]:
    options: list[dict[str, object]] = []
    if not PROTOCOLS_DIR.exists():
        return options
    if PROTOCOLS_DIR.is_symlink() or not PROTOCOLS_DIR.is_dir():
        raise DataAdminError("协议目录不安全")
    for directory in sorted(PROTOCOLS_DIR.iterdir(), key=lambda item: item.name):
        if not directory.is_dir() or directory.is_symlink():
            continue
        for path in sorted(directory.glob("*.yaml")):
            if path.is_symlink() or not path.is_file():
                raise DataAdminError("封存协议路径不安全")
            try:
                protocol = from_yaml(path)
            except Exception as exc:  # noqa: BLE001
                raise DataAdminError(f"封存协议校验失败: {path.name}: {exc}") from None
            if (
                protocol.name != directory.name
                or not protocol.content_hash
                or not path.name.endswith(f"_{protocol.content_hash}.yaml")
            ):
                raise DataAdminError("封存协议身份与路径不一致")
            options.append(
                {
                    "name": protocol.name,
                    "version": protocol.version,
                    "content_hash": protocol.content_hash,
                    "label": f"{protocol.name} v{protocol.version}",
                    "sealed": True,
                }
            )
    return options


def _selected_protocol(payload: Mapping[str, object]) -> tuple[Path, dict[str, object]] | None:
    name = payload.get("protocol_name")
    content_hash = payload.get("protocol_content_hash")
    if name is None and content_hash is None:
        return None
    if not isinstance(name, str) or not isinstance(content_hash, str):
        raise DataAdminError("封存协议身份必须完整")
    selected = next(
        (
            item
            for item in _sealed_protocol_options()
            if item["name"] == name and item["content_hash"] == content_hash
        ),
        None,
    )
    if selected is None:
        raise DataAdminError("指定的封存协议不存在或身份已变化")
    path = PROTOCOLS_DIR / name / f"{selected['version']}_{content_hash}.yaml"
    if path.is_symlink() or not path.is_file():
        raise DataAdminError("指定的封存协议路径不安全")
    return path, selected


def _pool_record(name: str) -> dict[str, Any]:
    selected = next((item for item in list_pools() if item.get("name") == name), None)
    if selected is None:
        raise DataAdminError(f"股票池未注册: {name}")
    path = Path(str(selected["path"]))
    if not path.is_file() or path.is_symlink():
        raise DataAdminError("股票池注册路径不是安全普通文件")
    return selected


def _plan(payload: Mapping[str, object]) -> dict[str, object]:
    pool_name = str(payload["pool_name"])
    pool_record = _pool_record(pool_name)
    pool = get_pool(pool_name)
    tables = tuple(TushareEndpoint(str(item)) for item in payload["tables"])  # type: ignore[arg-type]
    fields = tuple(str(item) for item in payload["fields"])  # type: ignore[arg-type]
    index_codes = tuple(str(item) for item in payload.get("index_codes", []))  # type: ignore[arg-type]
    benchmark_codes = tuple(str(item) for item in payload.get("benchmark_codes", []))  # type: ignore[arg-type]
    selected_protocol = _selected_protocol(payload)
    try:
        window = DateWindow(str(payload["start"]), str(payload["end"]))
        validate_tushare_ingest_plan(
            window=window,
            pool=pool,
            tables=tables,
            fields=fields,
            index_codes=index_codes,
            benchmark_codes=benchmark_codes,
        )
        summary = dict(
            describe_tushare_ingest_plan(
                window=window,
                pool=pool,
                tables=tables,
                fields=fields,
                index_codes=index_codes,
                benchmark_codes=benchmark_codes,
            )
        )
    except (DataAccessDenied, TypeError, ValueError) as exc:
        raise DataAdminError(str(exc)) from None
    return {
        "status": "PLAN_READY",
        "network_started": False,
        "snapshot_created": False,
        "snapshot_id": payload["snapshot_id"],
        "pool_name": pool_name,
        "pool_file": pool_record.get("file", ""),
        "runtime_audit_ledger": data_audit_ledger_path().name,
        "protocol_binding": (
            selected_protocol[1]
            if selected_protocol is not None
            else {"mode": "DEMO_DRAFT_PROVENANCE", "sealed": False}
        ),
        **summary,
    }


async def options() -> dict[str, object]:
    return {
        "pools": [
            {
                "name": item["name"],
                "description": item.get("description", ""),
                "n_stocks": item.get("n_stocks", 0),
            }
            for item in list_pools()
        ],
        "tables": [item.value for item in TushareEndpoint],
        "qlib_fields": [
            "open",
            "high",
            "low",
            "close",
            "pre_close",
            "volume",
            "amount",
            "turnover_rate",
            "turnover_rate_f",
            "volume_ratio",
            "pe",
            "pe_ttm",
            "pb",
            "ps",
            "ps_ttm",
            "dv_ratio",
            "total_mv",
            "circ_mv",
            "up_limit",
            "down_limit",
            "factor",
            "adj_factor",
        ],
        "audit_ledger": data_audit_ledger_path().name,
        "sealed_protocols": _sealed_protocol_options(),
        "workflow": "PLAN_THEN_ATOMIC_PUBLISH",
        "legacy_pull_convert_enabled": False,
    }


async def plan(payload: Mapping[str, object]) -> dict[str, object]:
    return _plan(payload)


def _token() -> str:
    configured = os.getenv("TUSHARE_TOKEN", "").strip()
    if configured:
        return configured
    values = dotenv_values(_ENV_PATH) if _ENV_PATH.is_file() else {}
    return str(values.get("TUSHARE_TOKEN") or "").strip()


def _process_environment() -> dict[str, str]:
    environment = {
        key: value
        for key in _PASSTHROUGH_ENV
        if isinstance((value := os.getenv(key)), str) and value
    }
    token = _token()
    if not token:
        raise DataAdminError("TUSHARE_TOKEN 未配置；请先在 .env 配置并重试")
    environment["TUSHARE_TOKEN"] = token
    environment["PYTHONUNBUFFERED"] = "1"
    return environment


def _request_hash(payload: Mapping[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(
            dict(payload),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


async def publish(
    payload: Mapping[str, object],
    *,
    idempotency_key: str,
):
    """Launch the already-validated capture/conversion/publication in a child process."""
    _plan(payload)
    pool_record = _pool_record(str(payload["pool_name"]))
    selected_protocol = _selected_protocol(payload)
    argv = [
        str(Path(sys.executable).resolve(strict=True)),
        "-m",
        "cli.data",
        "publish-snapshot",
        "--run-mode",
        "demo",
        "--snapshot-id",
        str(payload["snapshot_id"]),
        "--start",
        str(payload["start"]),
        "--end",
        str(payload["end"]),
        "--pool",
        str(pool_record["path"]),
        "--tables",
        ",".join(str(item) for item in payload["tables"]),  # type: ignore[arg-type]
        "--fields",
        ",".join(str(item) for item in payload["fields"]),  # type: ignore[arg-type]
        "--store-dir",
        str(DEV_SNAPSHOTS_DIR),
        "--staging-dir",
        str(INGEST_STAGING_DIR),
        "--data-audit-ledger",
        str(data_audit_ledger_path()),
    ]
    if selected_protocol is not None:
        argv.extend(["--protocol", str(selected_protocol[0])])
    index_codes = payload.get("index_codes", [])
    benchmark_codes = payload.get("benchmark_codes", [])
    if index_codes:
        argv.extend(["--index-codes", ",".join(str(item) for item in index_codes)])  # type: ignore[arg-type]
    if benchmark_codes:
        argv.extend(
            ["--benchmark-codes", ",".join(str(item) for item in benchmark_codes)]  # type: ignore[arg-type]
        )
    spec = TerminableProcessSpec(
        argv=tuple(argv),
        cwd=PROJECT_ROOT.resolve(strict=True),
        termination_grace_seconds=10,
        max_output_bytes=2 * 1024 * 1024,
        environment=_process_environment(),
    )
    return await run_subprocess_as_job(
        "data.publish_snapshot",
        spec,
        idempotency_key=idempotency_key,
        request_hash=_request_hash(payload),
    )


__all__ = ["DataAdminError", "options", "plan", "publish"]


async def refresh(*, idempotency_key: str):
    """One-click refresh via the same bounded, auditable ingestion pipeline."""
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    end = (now.date() - timedelta(days=1)).isoformat()
    from src.web.services.studio import _profile

    profile = _profile()
    start = now.date() - timedelta(days=1096)
    if profile.get("start"):
        start = min(start, datetime.fromisoformat(profile["start"]).date() - timedelta(days=365))
    snapshot_id = f"studio-csi300-{hashlib.sha256(idempotency_key.encode()).hexdigest()[:24]}"
    spec = TerminableProcessSpec(
        argv=(
            str(Path(sys.executable).resolve()),
            "-B",
            "-m",
            "cli.studio_data",
            "--snapshot-id",
            snapshot_id,
            "--end",
            end,
            "--start",
            start.isoformat(),
        ),
        cwd=PROJECT_ROOT.resolve(),
        termination_grace_seconds=10,
        max_output_bytes=2 * 1024 * 1024,
        environment=_process_environment(),
    )
    return await run_subprocess_as_job(
        "studio.data_refresh",
        spec,
        idempotency_key=idempotency_key,
        request_hash=_request_hash({"snapshot_id": snapshot_id, "end": end}),
    )
