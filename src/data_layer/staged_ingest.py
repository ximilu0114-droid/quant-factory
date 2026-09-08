"""Isolated, per-request Tushare capture and immutable DEV publication.

This module is the only M1 ingest path.  It never reads or writes the legacy
``data/raw`` / ``data/qlib`` caches and never exposes a provider token or a raw
Tushare client.  Tests may supply a scoped request-client factory; the production
environment adapter uses a fixed HTTPS endpoint, denies redirects, and keeps its
credential out of manifests, logs, and response metadata.

Every production HTTP response is preserved inside the corresponding Parquet
shard's Arrow schema metadata.  The manifest binds the exact response-body
bytes, the parsed DataFrame, and the allowlisted request without creating a
second mutable sidecar file.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Protocol
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import parquet

from src.data_access import (
    UNSEALED_DEMO_PROTOCOL,
    AccessPurpose,
    AuditDecision,
    DataAccessDenied,
    DataPlane,
    DateWindow,
    ImmutableDevSnapshotStore,
    PublishedDevSnapshot,
    RunDataContext,
    SnapshotObjectProvenance,
)
from src.data_access.fs_safety import (
    UnsafeFilesystemBoundary,
    assert_trusted_directory_ancestors,
)
from src.data_access.types import market_date, parse_date
from src.data_layer import qlib_converter, tushare_fetcher
from src.data_layer.index_universe import index_weight_sum_proof
from src.data_layer.tushare_policy import (
    TushareEndpoint,
    TushareEndpointBlockedError,
    TushareEndpointPermission,
    assert_tushare_endpoint_allowed,
)
from src.utils.paths import QLIB_DIR, RAW_DIR, TUSHARE_RATE_LIMIT_PATH

_A_SHARE_CODE_RE = re.compile(r"^[0-9]{6}\.(SH|SZ|BJ)$")
# Tushare stock_basic currently retains a small number of historical provider
# identifiers such as T600018.SH.  They are market-master evidence, not canonical
# tradable universe members.  Accept this narrowly scoped shape only for the raw
# stock_basic response; every price, universe and order path remains canonical-only.
_LEGACY_STOCK_BASIC_CODE_RE = re.compile(r"^T[0-9]{6}\.(SH|SZ|BJ)$")
_INDEX_CODE_RE = re.compile(r"^[A-Z0-9]{3,16}\.[A-Z0-9]{2,8}$")
_SNAPSHOT_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
_CAPTURE_FORMAT = "tushare-dataframe-parquet-v1"
_PROVIDER_RESPONSE_FORMAT = "tushare-http-json-body-v1"
_PROVIDER_RESPONSE_METADATA_KEY = b"quantfactory.tushare.response-body.v1"
_PROVIDER_RESPONSE_INFO_KEY = b"quantfactory.tushare.response-info.v1"
_ALLOWED_TUSHARE_API_HOSTS = frozenset({"api.waditu.com", "api.tushare.pro"})
_HTTP_TIMEOUT_SECONDS = 30
# The slowest approved endpoint currently documents 50 requests/minute at the
# project's permission tier.  Keep a small safety margin across all endpoints;
# a future real adapter may enforce stricter endpoint-specific quotas too.
PROJECT_MAX_REQUESTS_PER_MINUTE = 48
MIN_REQUEST_INTERVAL_SECONDS = 60.0 / PROJECT_MAX_REQUESTS_PER_MINUTE
STAGED_MAX_REQUEST_ATTEMPTS = 8
STAGED_MAX_BACKOFF_SECONDS = 30.0

_STOCK_BASIC_FIELDS = "ts_code,name,industry,market,exchange,list_status,list_date,delist_date"
_TRADE_CAL_FIELDS = "exchange,cal_date,is_open,pretrade_date"
_DAILY_FIELDS = "ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount"
_ADJ_FACTOR_FIELDS = "ts_code,trade_date,adj_factor"
_DAILY_BASIC_FIELDS = (
    "ts_code,trade_date,close,turnover_rate,turnover_rate_f,volume_ratio,"
    "pe,pe_ttm,pb,ps,ps_ttm,dv_ratio,total_mv,circ_mv"
)
_STK_LIMIT_FIELDS = "ts_code,trade_date,pre_close,up_limit,down_limit"
_SUSPEND_D_FIELDS = "ts_code,trade_date,suspend_timing,suspend_type"
_INDEX_DAILY_FIELDS = "ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount"
_INDEX_WEIGHT_FIELDS = "index_code,con_code,trade_date,weight"
_DIVIDEND_FIELDS = (
    "ts_code,end_date,ann_date,div_proc,stk_div,stk_bo_rate,stk_co_rate,"
    "cash_div,cash_div_tax,record_date,ex_date,pay_date,div_listdate,"
    "imp_ann_date,base_date,base_share"
)
_DIVIDEND_DATE_COLUMNS = (
    "end_date",
    "ann_date",
    "record_date",
    "ex_date",
    "pay_date",
    "div_listdate",
    "imp_ann_date",
    "base_date",
)
_ENDPOINT_FIELDS: Mapping[TushareEndpoint, tuple[str, ...]] = MappingProxyType(
    {
        TushareEndpoint.STOCK_BASIC: tuple(_STOCK_BASIC_FIELDS.split(",")),
        TushareEndpoint.TRADE_CAL: tuple(_TRADE_CAL_FIELDS.split(",")),
        TushareEndpoint.DAILY: tuple(_DAILY_FIELDS.split(",")),
        TushareEndpoint.ADJ_FACTOR: tuple(_ADJ_FACTOR_FIELDS.split(",")),
        TushareEndpoint.DAILY_BASIC: tuple(_DAILY_BASIC_FIELDS.split(",")),
        TushareEndpoint.STK_LIMIT: tuple(_STK_LIMIT_FIELDS.split(",")),
        TushareEndpoint.SUSPEND_D: tuple(_SUSPEND_D_FIELDS.split(",")),
        TushareEndpoint.INDEX_DAILY: tuple(_INDEX_DAILY_FIELDS.split(",")),
        TushareEndpoint.INDEX_WEIGHT: tuple(_INDEX_WEIGHT_FIELDS.split(",")),
        TushareEndpoint.DIVIDEND: tuple(_DIVIDEND_FIELDS.split(",")),
    }
)
_ENDPOINT_ORDER = (
    TushareEndpoint.STOCK_BASIC,
    TushareEndpoint.TRADE_CAL,
    TushareEndpoint.DAILY,
    TushareEndpoint.ADJ_FACTOR,
    TushareEndpoint.DAILY_BASIC,
    TushareEndpoint.STK_LIMIT,
    TushareEndpoint.SUSPEND_D,
    TushareEndpoint.INDEX_DAILY,
    TushareEndpoint.INDEX_WEIGHT,
    TushareEndpoint.DIVIDEND,
)
_DAILY_ENDPOINTS = frozenset(
    {
        TushareEndpoint.DAILY,
        TushareEndpoint.ADJ_FACTOR,
        TushareEndpoint.DAILY_BASIC,
        TushareEndpoint.STK_LIMIT,
    }
)
_FIELD_SOURCE: Mapping[str, TushareEndpoint] = MappingProxyType(
    {
        "open": TushareEndpoint.DAILY,
        "high": TushareEndpoint.DAILY,
        "low": TushareEndpoint.DAILY,
        "close": TushareEndpoint.DAILY,
        "pre_close": TushareEndpoint.DAILY,
        "volume": TushareEndpoint.DAILY,
        "amount": TushareEndpoint.DAILY,
        "turnover_rate": TushareEndpoint.DAILY_BASIC,
        "turnover_rate_f": TushareEndpoint.DAILY_BASIC,
        "volume_ratio": TushareEndpoint.DAILY_BASIC,
        "pe": TushareEndpoint.DAILY_BASIC,
        "pe_ttm": TushareEndpoint.DAILY_BASIC,
        "pb": TushareEndpoint.DAILY_BASIC,
        "ps": TushareEndpoint.DAILY_BASIC,
        "ps_ttm": TushareEndpoint.DAILY_BASIC,
        "dv_ratio": TushareEndpoint.DAILY_BASIC,
        "total_mv": TushareEndpoint.DAILY_BASIC,
        "circ_mv": TushareEndpoint.DAILY_BASIC,
        "up_limit": TushareEndpoint.STK_LIMIT,
        "down_limit": TushareEndpoint.STK_LIMIT,
        "factor": TushareEndpoint.ADJ_FACTOR,
        "adj_factor": TushareEndpoint.ADJ_FACTOR,
    }
)
_EVENT_DATE_COLUMNS: Mapping[TushareEndpoint, tuple[str, ...]] = MappingProxyType(
    {
        TushareEndpoint.STOCK_BASIC: ("list_date", "delist_date"),
        TushareEndpoint.TRADE_CAL: ("cal_date", "pretrade_date"),
        TushareEndpoint.DAILY: ("trade_date",),
        TushareEndpoint.ADJ_FACTOR: ("trade_date",),
        TushareEndpoint.DAILY_BASIC: ("trade_date",),
        TushareEndpoint.STK_LIMIT: ("trade_date",),
        TushareEndpoint.SUSPEND_D: ("trade_date",),
        TushareEndpoint.INDEX_DAILY: ("trade_date",),
        TushareEndpoint.INDEX_WEIGHT: ("trade_date",),
        TushareEndpoint.DIVIDEND: (
            "ann_date",
            "imp_ann_date",
        ),
    }
)


class StagedIngestError(DataAccessDenied):
    """A staged request, capture, conversion, or publication failed closed."""


@dataclass(frozen=True, slots=True)
class CapturedTushareResponse:
    """Provider DataFrame plus the exact uncompressed HTTP JSON body it came from."""

    frame: pd.DataFrame = field(repr=False, compare=False)
    body: bytes = field(repr=False)
    status_code: int
    content_type: str
    request_hash: str

    def __post_init__(self) -> None:
        if not isinstance(self.frame, pd.DataFrame):
            raise TypeError("frame 必须是 DataFrame")
        if not isinstance(self.body, bytes) or not self.body:
            raise TypeError("body 必须是非空 bytes")
        if self.status_code != 200:
            raise ValueError("status_code 必须是 200")
        if not isinstance(self.content_type, str) or not self.content_type:
            raise ValueError("content_type 不得为空")
        if not isinstance(self.request_hash, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.request_hash
        ):
            raise ValueError("request_hash 必须是 SHA-256")


class TushareRequestClient(Protocol):
    """Narrow provider adapter; implementations must not expose their token."""

    def request(
        self,
        endpoint: TushareEndpoint,
        *,
        params: Mapping[str, object],
    ) -> pd.DataFrame | CapturedTushareResponse:
        """Return one endpoint response without merging it into shared state."""


class _AccountRateLimiter:
    """Cross-process request-start limiter backed by one private lock file."""

    def __init__(self, state_path: Path) -> None:
        self._path = state_path

    def wait(self) -> None:
        import fcntl

        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(self._path, flags, 0o600)
        try:
            item_stat = os.fstat(descriptor)
            if (
                not stat.S_ISREG(item_stat.st_mode)
                or item_stat.st_uid != os.geteuid()
                or item_stat.st_nlink != 1
                or bool(item_stat.st_mode & 0o022)
            ):
                raise StagedIngestError("Tushare rate-limit state 必须是当前用户唯一文件")
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            os.lseek(descriptor, 0, os.SEEK_SET)
            payload = os.read(descriptor, 128).decode("ascii", errors="strict").strip()
            try:
                previous = float(payload) if payload else None
            except ValueError as exc:
                raise StagedIngestError("Tushare rate-limit state 已损坏") from exc
            if previous is not None and not math.isfinite(previous):
                raise StagedIngestError("Tushare rate-limit state 已损坏")
            current = time.time()
            if previous is not None:
                if previous > current + 1.0:
                    raise StagedIngestError("Tushare rate-limit wall clock 发生回退")
                time.sleep(max(0.0, MIN_REQUEST_INTERVAL_SECONDS - (current - previous)))
            started = time.time()
            os.lseek(descriptor, 0, os.SEEK_SET)
            os.ftruncate(descriptor, 0)
            os.write(descriptor, f"{started:.9f}\n".encode("ascii"))
            os.fsync(descriptor)
        finally:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)


class _NoRedirectHandler(HTTPRedirectHandler):
    """Never forward a credential-bearing provider POST to another URL."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        del req, fp, code, msg, headers, newurl


class _EnvironmentTushareRequestClient:
    """Token-hiding HTTPS adapter used only after the ingest plan is authorized."""

    __slots__ = ("__base_url", "__limiter", "__proxy_mode", "__route_name", "__token")

    def __init__(
        self,
        *,
        token: str,
        base_url: str,
        route_name: str,
        limiter: _AccountRateLimiter,
        proxy_mode: str = "system",
    ) -> None:
        _validate_proxy_mode(proxy_mode)
        self.__token = token
        self.__base_url = base_url
        self.__route_name = route_name
        self.__limiter = limiter
        self.__proxy_mode = proxy_mode

    def __repr__(self) -> str:
        return "<scoped Tushare request client: credentials redacted>"

    @property
    def transport_identity(self) -> Mapping[str, object]:
        """Expose the selected non-secret route, never credentials or clients."""
        return MappingProxyType(
            {
                "https_base_url": self.__base_url,
                "proxy_mode": self.__proxy_mode,
                "tls_certificate_verification": True,
                "redirects_allowed": False,
                "automatic_route_fallback": False,
            }
        )

    def request(
        self,
        endpoint: TushareEndpoint,
        *,
        params: Mapping[str, object],
    ) -> CapturedTushareResponse:
        assert_tushare_endpoint_allowed(endpoint)
        self.__limiter.wait()
        request_params = dict(params)
        fields = request_params.pop("fields", "")
        request_params.setdefault("ts_type_name", self.__route_name)
        request_hash = _provider_request_hash(endpoint, params)
        payload = {
            "api_name": endpoint.value,
            "token": self.__token,
            "params": request_params,
            "fields": fields,
        }
        # No retry/fallback changes transport. An explicit direct client only
        # bypasses proxies for its own requests and retains verified HTTPS.
        transport = {"proxy_mode": "direct"} if self.__proxy_mode == "direct" else {}
        body, status_code, content_type = _post_tushare_json(
            f"{self.__base_url}/{endpoint.value}", payload, **transport
        )
        if self.__token.encode("utf-8") in body:
            raise StagedIngestError("Tushare response 异常回显凭据，拒绝封存")
        frame = _parse_tushare_response_body(body)
        return CapturedTushareResponse(
            frame=frame,
            body=body,
            status_code=status_code,
            content_type=content_type,
            request_hash=request_hash,
        )


@dataclass(frozen=True, slots=True)
class _PlannedRequest:
    endpoint: TushareEndpoint
    permission: TushareEndpointPermission
    sequence: int
    params: Mapping[str, object]
    relative_path: str


@dataclass(frozen=True, slots=True)
class _IngestPlan:
    window: DateWindow
    pool: tuple[str, ...]
    index_codes: tuple[str, ...]
    benchmark_codes: tuple[str, ...]
    tables: tuple[TushareEndpoint, ...]
    fields: tuple[str, ...]
    requests: tuple[_PlannedRequest, ...]
    plan_hash: str
    endpoint_plan_hashes: Mapping[TushareEndpoint, str]
    endpoint_request_counts: Mapping[TushareEndpoint, int]


@dataclass(frozen=True, slots=True)
class StagedRawIngest:
    """Captured RAW root and exact per-response provenance."""

    raw_root: Path
    window: DateWindow
    provenance: tuple[SnapshotObjectProvenance, ...]
    report: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_root", Path(self.raw_root))
        object.__setattr__(self, "report", MappingProxyType(dict(self.report)))


@dataclass(slots=True)
class StagedIngestWorkspace:
    """One private workspace whose identity is checked before cleanup."""

    root: Path
    raw_root: Path
    qlib_root: Path
    _identity: tuple[int, int] = field(repr=False)
    _parent_identity: tuple[int, int] = field(repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    @classmethod
    def create(
        cls,
        parent: str | Path,
        *,
        snapshot_id: str,
        forbidden_roots: Iterable[str | Path] = (),
    ) -> StagedIngestWorkspace:
        """Create a fresh 0700 workspace outside every protected data root."""
        if not isinstance(snapshot_id, str) or _SNAPSHOT_ID_RE.fullmatch(snapshot_id) is None:
            raise StagedIngestError("snapshot_id 不适合用于 staged workspace")
        forbidden = tuple(
            _absolute_path(root, "forbidden_root").resolve(strict=False)
            for root in (*tuple(forbidden_roots), RAW_DIR, QLIB_DIR)
        )
        requested_parent = _absolute_path(parent, "staging_parent").resolve(strict=False)
        if any(
            requested_parent == root or _contains_path(root, requested_parent) for root in forbidden
        ):
            raise StagedIngestError("staging_parent 不得位于 legacy/store 受保护目录内")
        parent_path = _prepare_private_directory(parent, "staging_parent")
        parent_identity = _directory_identity(parent_path)

        root = Path(tempfile.mkdtemp(prefix=f".ingest-{snapshot_id}-", dir=parent_path))
        try:
            os.chmod(root, 0o700, follow_symlinks=False)
            root = root.resolve(strict=True)
            if _directory_identity(parent_path) != parent_identity:
                raise StagedIngestError("staging_parent 在 workspace 创建期间发生替换")
            if any(
                root == protected
                or _contains_path(protected, root)
                or _contains_path(root, protected)
                for protected in forbidden
            ):
                raise StagedIngestError("staged workspace 与 legacy/store 受保护目录重叠")
            raw_root = root / "raw"
            raw_root.mkdir(mode=0o700)
            return cls(
                root=root,
                raw_root=raw_root,
                qlib_root=root / "qlib",
                _identity=_directory_identity(root),
                _parent_identity=parent_identity,
            )
        except BaseException:
            if os.path.lexists(root) and root.is_dir() and not root.is_symlink():
                shutil.rmtree(root)
            raise

    def cleanup(self) -> None:
        """Remove only the workspace originally created by this object."""
        if self._closed:
            return
        if not os.path.lexists(self.root):
            self._closed = True
            return
        if self.root.is_symlink():
            raise StagedIngestError("拒绝清理已被替换为 symlink 的 ingest workspace")
        if _directory_identity(self.root.parent) != self._parent_identity:
            raise StagedIngestError("拒绝在 parent 被替换后清理 ingest workspace")
        if _directory_identity(self.root) != self._identity:
            raise StagedIngestError("拒绝删除已被替换的 ingest workspace")
        shutil.rmtree(self.root)
        self._closed = True


def publish_tushare_dev_snapshot(
    *,
    context: RunDataContext,
    snapshot_store: ImmutableDevSnapshotStore,
    staging_parent: str | Path,
    client_factory: Callable[[], TushareRequestClient],
    window: DateWindow,
    pool: Iterable[str],
    tables: Iterable[TushareEndpoint | str],
    fields: Iterable[str],
    locked_oos_start: date | str | None,
    index_codes: Iterable[str] = (),
    benchmark_codes: Iterable[str] = (),
) -> PublishedDevSnapshot:
    """Publish through the production clock and rate-limit sleeper.

    Clock and sleep injection deliberately stay private so an application
    caller cannot backdate the information watermark or disable throttling.
    """
    return _publish_tushare_dev_snapshot(
        context=context,
        snapshot_store=snapshot_store,
        staging_parent=staging_parent,
        client_factory=client_factory,
        window=window,
        pool=pool,
        tables=tables,
        fields=fields,
        locked_oos_start=locked_oos_start,
        index_codes=index_codes,
        benchmark_codes=benchmark_codes,
        now=_utc_now,
        sleep=time.sleep,
    )


def validate_tushare_ingest_plan(
    *,
    window: DateWindow,
    pool: Iterable[str],
    tables: Iterable[TushareEndpoint | str],
    fields: Iterable[str],
    index_codes: Iterable[str] = (),
    benchmark_codes: Iterable[str] = (),
) -> None:
    """Validate the complete request plan without filesystem or network I/O."""
    _build_plan(
        window=window,
        pool=pool,
        tables=tables,
        fields=fields,
        index_codes=index_codes,
        benchmark_codes=benchmark_codes,
    )


def describe_tushare_ingest_plan(
    *,
    window: DateWindow,
    pool: Iterable[str],
    tables: Iterable[TushareEndpoint | str],
    fields: Iterable[str],
    index_codes: Iterable[str] = (),
    benchmark_codes: Iterable[str] = (),
) -> Mapping[str, object]:
    """Return a redacted, deterministic request-cost summary without I/O."""
    plan = _build_plan(
        window=window,
        pool=pool,
        tables=tables,
        fields=fields,
        index_codes=index_codes,
        benchmark_codes=benchmark_codes,
    )
    requests_by_endpoint = {
        endpoint.value: sum(request.endpoint is endpoint for request in plan.requests)
        for endpoint in _ENDPOINT_ORDER
        if endpoint in plan.tables
    }
    minimum_seconds = max(0.0, (len(plan.requests) - 1) * MIN_REQUEST_INTERVAL_SECONDS)
    return MappingProxyType(
        {
            "window": plan.window.to_dict(),
            "pool_size": len(plan.pool),
            "index_codes": list(plan.index_codes),
            "benchmark_codes": list(plan.benchmark_codes),
            "tables": [endpoint.value for endpoint in plan.tables],
            "fields": list(plan.fields),
            "request_count": len(plan.requests),
            "requests_by_endpoint": requests_by_endpoint,
            "request_plan_hash": plan.plan_hash,
            "rate_limit_requests_per_minute": PROJECT_MAX_REQUESTS_PER_MINUTE,
            "minimum_rate_limit_seconds": minimum_seconds,
            "estimate_excludes": ["network_latency", "retries", "conversion", "publication"],
        }
    )


def publish_tushare_dev_snapshot_from_environment(
    *,
    context: RunDataContext,
    snapshot_store: ImmutableDevSnapshotStore,
    staging_parent: str | Path,
    window: DateWindow,
    pool: Iterable[str],
    tables: Iterable[TushareEndpoint | str],
    fields: Iterable[str],
    locked_oos_start: date | str | None,
    index_codes: Iterable[str] = (),
    benchmark_codes: Iterable[str] = (),
    proxy_mode: str = "system",
) -> PublishedDevSnapshot:
    """Use the process environment through a token-hiding scoped adapter."""
    _validate_proxy_mode(proxy_mode)
    return publish_tushare_dev_snapshot(
        context=context,
        snapshot_store=snapshot_store,
        staging_parent=staging_parent,
        client_factory=partial(_open_environment_client, proxy_mode=proxy_mode),
        window=window,
        pool=pool,
        tables=tables,
        fields=fields,
        locked_oos_start=locked_oos_start,
        index_codes=index_codes,
        benchmark_codes=benchmark_codes,
    )


def _publish_tushare_dev_snapshot(
    *,
    context: RunDataContext,
    snapshot_store: ImmutableDevSnapshotStore,
    staging_parent: str | Path,
    client_factory: Callable[[], TushareRequestClient],
    window: DateWindow,
    pool: Iterable[str],
    tables: Iterable[TushareEndpoint | str],
    fields: Iterable[str],
    locked_oos_start: date | str | None,
    now: Callable[[], datetime],
    sleep: Callable[[float], None],
    index_codes: Iterable[str] = (),
    benchmark_codes: Iterable[str] = (),
) -> PublishedDevSnapshot:
    """Capture, convert, publish, and clean one immutable DEV snapshot.

    All request semantics are materialized and validated before the client
    factory is called.  ``available_at`` and ``as_of`` conservatively use the
    actual UTC receipt time until endpoint-specific historical availability is
    modeled and independently audited.
    """
    _validate_ingest_context(context)
    if not isinstance(snapshot_store, ImmutableDevSnapshotStore):
        raise TypeError("snapshot_store 必须是 ImmutableDevSnapshotStore")
    if not callable(client_factory):
        raise TypeError("client_factory 必须可调用")
    if not callable(now) or not callable(sleep):
        raise TypeError("now/sleep 必须可调用")

    try:
        plan = _build_plan(
            window=window,
            pool=pool,
            tables=tables,
            fields=fields,
            index_codes=index_codes,
            benchmark_codes=benchmark_codes,
        )
    except TushareEndpointBlockedError as exc:
        raise StagedIngestError(f"Tushare request plan 拒绝: {exc.reason}") from exc

    boundary = (
        parse_date(locked_oos_start, "locked_oos_start") if locked_oos_start is not None else None
    )
    started_at = _utc_timestamp(now(), "now()")
    _assert_before_locked_boundary(plan.window, started_at, boundary)
    snapshot_store.assert_can_publish(context=context)
    snapshot_store.audit.append(
        context=context,
        action="dev.ingest.plan",
        decision=AuditDecision.ALLOW,
        reason="complete allowlisted Tushare ingest plan authorized",
        details={
            "snapshot_id": context.snapshot_id,
            "window": plan.window.to_dict(),
            "pool_size": len(plan.pool),
            "index_codes": list(plan.index_codes),
            "benchmark_codes": list(plan.benchmark_codes),
            "tables": [item.value for item in plan.tables],
            "fields": list(plan.fields),
            "request_count": len(plan.requests),
            "plan_hash": plan.plan_hash,
            "max_requests_per_minute": PROJECT_MAX_REQUESTS_PER_MINUTE,
            "locked_oos_start": boundary.isoformat() if boundary is not None else None,
        },
    )

    workspace: StagedIngestWorkspace | None = None
    published: PublishedDevSnapshot | None = None
    pipeline_error: StagedIngestError | None = None
    try:
        workspace = StagedIngestWorkspace.create(
            staging_parent,
            snapshot_id=context.snapshot_id,
            forbidden_roots=(snapshot_store.root,),
        )
        client = _create_scoped_client(client_factory)

        raw = _capture_plan(
            context=context,
            workspace=workspace,
            client=client,
            plan=plan,
            boundary=boundary,
            started_at=started_at,
            now=now,
            sleep=sleep,
            audit=snapshot_store.audit,
        )
        converted = qlib_converter.convert_staged(
            context=context,
            source_raw_root=raw.raw_root,
            target_qlib_root=workspace.qlib_root,
            raw_provenance=raw.provenance,
            window=plan.window,
            pool=plan.pool,
            fields=plan.fields,
        )
        published = snapshot_store.publish(
            context=context,
            source_roots={"raw": raw.raw_root, "qlib": converted.qlib_root},
            provenance=raw.provenance + converted.provenance,
        )
    except StagedIngestError as exc:
        _record_ingest_denial(snapshot_store, context, exc.reason)
        pipeline_error = exc
    except DataAccessDenied as exc:
        pipeline_error = StagedIngestError(f"staged ingest pipeline 失败: {exc.reason}")
        _record_ingest_denial(snapshot_store, context, pipeline_error.reason)
    except Exception as exc:  # noqa: BLE001 - public boundary sanitizes adapter failures
        pipeline_error = StagedIngestError(f"staged ingest pipeline 失败: {type(exc).__name__}")
        _record_ingest_denial(snapshot_store, context, pipeline_error.reason)
    finally:
        if workspace is not None:
            _cleanup_workspace_best_effort(
                workspace,
                store=snapshot_store,
                context=context,
                published=published is not None,
            )
    if pipeline_error is not None:
        # Raised outside the provider/adapter exception handler: sanitized
        # failures do not retain a token-bearing exception as cause/context.
        raise pipeline_error
    if published is None:  # pragma: no cover - defensive control-flow invariant
        raise StagedIngestError("staged ingest pipeline 未产生 published snapshot")
    return published


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _open_environment_client(*, proxy_mode: str = "system") -> TushareRequestClient:
    _validate_proxy_mode(proxy_mode)
    token = os.getenv("TUSHARE_TOKEN", "").strip()
    if not token:
        raise StagedIngestError("TUSHARE_TOKEN 未在进程环境中配置")

    error_type: str | None = None
    sdk_url: object = None
    try:
        from tushare.pro.client import DataApi

        sdk_url = getattr(DataApi, "_DataApi__http_url", None)
        base_url, route_name = _normalize_tushare_api_url(sdk_url)
    except Exception as exc:  # noqa: BLE001 - SDK discovery errors are sanitized
        error_type = type(exc).__name__
        base_url = None
        route_name = None
    if error_type is not None or base_url is None or route_name is None:
        token = ""
        raise StagedIngestError(f"Tushare SDK endpoint 发现失败: {error_type or 'invalid'}")

    state_parent = _prepare_private_directory(
        TUSHARE_RATE_LIMIT_PATH.parent,
        "Tushare rate-limit parent",
    )
    limiter = _AccountRateLimiter(state_parent / TUSHARE_RATE_LIMIT_PATH.name)
    client = _EnvironmentTushareRequestClient(
        token=token,
        base_url=base_url,
        route_name=route_name,
        limiter=limiter,
        proxy_mode=proxy_mode,
    )
    token = ""
    return client


def _normalize_tushare_api_url(value: object) -> tuple[str, str]:
    """Pin SDK-discovered routing to the known API hosts and upgrade it to HTTPS."""
    if not isinstance(value, str) or not value.strip():
        raise StagedIngestError("Tushare SDK 未提供 API endpoint")
    parsed = urlparse(value.strip())
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname not in _ALLOWED_TUSHARE_API_HOSTS
        or parsed.port is not None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path.rstrip("/") != "/dataapi"
    ):
        raise StagedIngestError("Tushare SDK API endpoint 不在固定安全边界内")
    route_name = value.strip().rstrip("/")
    return f"https://{parsed.hostname}/dataapi", route_name


def _validate_proxy_mode(proxy_mode: str) -> None:
    if proxy_mode not in {"system", "direct"}:
        raise StagedIngestError("Tushare proxy_mode 必须显式为 system 或 direct")


def _post_tushare_json(
    url: str,
    payload: Mapping[str, object],
    *,
    proxy_mode: str = "system",
) -> tuple[bytes, int, str]:
    """POST once without redirects or transparent content decoding."""
    _validate_proxy_mode(proxy_mode)
    encoded = json.dumps(
        dict(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    request = Request(
        url,
        data=encoded,
        headers={
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "QuantFactory/0.1 staged-ingest",
        },
        method="POST",
    )
    handlers = [_NoRedirectHandler()]
    if proxy_mode == "direct":
        handlers.append(ProxyHandler({}))
    opener = build_opener(*handlers)
    with opener.open(request, timeout=_HTTP_TIMEOUT_SECONDS) as response:
        status_code = int(response.getcode())
        final_url = response.geturl()
        content_encoding = (response.headers.get("Content-Encoding") or "").strip().lower()
        content_type = (response.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        body = response.read()
    if final_url != url:
        raise StagedIngestError("Tushare HTTP endpoint 发生未授权跳转")
    if status_code != 200:
        raise StagedIngestError(f"Tushare HTTP status 异常: {status_code}")
    if content_encoding not in {"", "identity"}:
        raise StagedIngestError("Tushare HTTP response 必须以 identity encoding 封存")
    if not content_type.endswith(("/json", "+json")):
        raise StagedIngestError("Tushare HTTP response 不是 JSON media type")
    if not body:
        raise StagedIngestError("Tushare HTTP response body 为空")
    return body, status_code, content_type


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"non-standard JSON constant: {value}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _parse_tushare_response_body(body: bytes) -> pd.DataFrame:
    """Strictly reconstruct the same tabular response represented by the body."""
    try:
        payload = json.loads(
            body,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError):
        raise StagedIngestError("Tushare HTTP response JSON 无法严格解析") from None
    if not isinstance(payload, dict):
        raise StagedIngestError("Tushare HTTP response root 必须是 object")
    code = payload.get("code")
    if not isinstance(code, int) or isinstance(code, bool):
        raise StagedIngestError("Tushare HTTP response code 无效")
    if code != 0:
        raise StagedIngestError(f"Tushare provider 拒绝请求 (code={code})")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise StagedIngestError("Tushare HTTP response data 必须是 object")
    fields = data.get("fields")
    items = data.get("items")
    if (
        not isinstance(fields, list)
        or any(not isinstance(field, str) or not field for field in fields)
        or len(fields) != len(set(fields))
    ):
        raise StagedIngestError("Tushare HTTP response fields 无效")
    if not isinstance(items, list) or any(
        not isinstance(row, list) or len(row) != len(fields) for row in items
    ):
        raise StagedIngestError("Tushare HTTP response items 与 fields 不匹配")
    return pd.DataFrame(items, columns=fields)


def _provider_request_hash(
    endpoint: TushareEndpoint,
    params: Mapping[str, object],
) -> str:
    encoded = json.dumps(
        {"endpoint": endpoint.value, "params": dict(params)},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_provider_response(
    request: _PlannedRequest,
    response: object,
) -> tuple[pd.DataFrame, CapturedTushareResponse | None]:
    if isinstance(response, pd.DataFrame):
        # Kept for explicitly injected test/offline adapters.  The resulting
        # snapshot remains marked as lacking provider HTTP response evidence.
        return response, None
    if not isinstance(response, CapturedTushareResponse):
        raise StagedIngestError(
            f"{request.endpoint.value} response 必须是 DataFrame/CapturedTushareResponse"
        )
    expected_request_hash = _provider_request_hash(request.endpoint, request.params)
    if response.request_hash != expected_request_hash:
        raise StagedIngestError("Tushare HTTP response 与已授权 request 不一致")
    parsed = _parse_tushare_response_body(response.body)
    try:
        pd.testing.assert_frame_equal(
            response.frame.reset_index(drop=True),
            parsed.reset_index(drop=True),
            check_dtype=True,
            check_exact=True,
        )
    except AssertionError as exc:
        raise StagedIngestError("Tushare HTTP response body 与 DataFrame 不一致") from exc
    return parsed, response


def _provider_response_metadata(response: CapturedTushareResponse) -> dict[str, object]:
    return {
        "format": _PROVIDER_RESPONSE_FORMAT,
        "storage": "parquet_arrow_schema_metadata",
        "metadata_key": _PROVIDER_RESPONSE_METADATA_KEY.decode("ascii"),
        "body_sha256": hashlib.sha256(response.body).hexdigest(),
        "body_size": len(response.body),
        "http_status": response.status_code,
        "content_type": response.content_type,
        "request_hash": response.request_hash,
    }


def _provider_response_info_bytes(response: CapturedTushareResponse) -> bytes:
    return json.dumps(
        _provider_response_metadata(response),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _build_plan(
    *,
    window: DateWindow,
    pool: Iterable[str],
    tables: Iterable[TushareEndpoint | str],
    fields: Iterable[str],
    index_codes: Iterable[str] = (),
    benchmark_codes: Iterable[str] = (),
) -> _IngestPlan:
    if not isinstance(window, DateWindow):
        raise StagedIngestError("window 必须是完整 DateWindow")
    normalized_pool = _normalize_pool(pool)
    normalized_index_codes = _normalize_index_codes(index_codes)
    normalized_benchmark_codes = _normalize_index_codes(
        benchmark_codes,
        label="benchmark_codes",
    )
    normalized_tables = _normalize_tables(tables)
    normalized_fields = _normalize_fields(fields, tables=normalized_tables)
    required = {TushareEndpoint.DAILY, TushareEndpoint.TRADE_CAL}
    if not required.issubset(normalized_tables):
        raise StagedIngestError("staged snapshot 至少要求 daily + trade_cal")
    wants_index_weight = TushareEndpoint.INDEX_WEIGHT in normalized_tables
    if wants_index_weight != bool(normalized_index_codes):
        raise StagedIngestError("index_weight table 与显式 index_codes 必须同时提供")
    wants_index_daily = TushareEndpoint.INDEX_DAILY in normalized_tables
    if wants_index_daily != bool(normalized_benchmark_codes):
        raise StagedIngestError("index_daily table 与显式 benchmark_codes 必须同时提供")

    permissions = {
        endpoint: assert_tushare_endpoint_allowed(endpoint) for endpoint in normalized_tables
    }
    requests: list[_PlannedRequest] = []
    windows = tushare_fetcher._request_date_windows(
        window.start.isoformat(),
        window.end.isoformat(),
    )
    for endpoint in _ENDPOINT_ORDER:
        if endpoint not in normalized_tables:
            continue
        endpoint_requests: list[dict[str, object]] = []
        fields_text = ",".join(_ENDPOINT_FIELDS[endpoint])
        if endpoint is TushareEndpoint.STOCK_BASIC:
            endpoint_requests.extend(
                {"list_status": status, "fields": fields_text} for status in ("L", "D", "P", "G")
            )
        elif endpoint is TushareEndpoint.TRADE_CAL:
            endpoint_requests.extend(
                {
                    "exchange": "SSE",
                    "start_date": start,
                    "end_date": end,
                    "is_open": "1",
                    "fields": fields_text,
                }
                for start, end in windows
            )
        elif endpoint is TushareEndpoint.INDEX_WEIGHT:
            index_window = _index_weight_request_window(window)
            endpoint_requests.extend(
                {
                    "index_code": index_code,
                    "start_date": start,
                    "end_date": end,
                    "fields": fields_text,
                }
                for index_code in normalized_index_codes
                for start, end in _monthly_request_windows(index_window)
            )
        elif endpoint is TushareEndpoint.INDEX_DAILY:
            endpoint_requests.extend(
                {
                    "ts_code": benchmark_code,
                    "start_date": start,
                    "end_date": end,
                    "fields": fields_text,
                }
                for benchmark_code in normalized_benchmark_codes
                for start, end in windows
            )
        elif endpoint is TushareEndpoint.DIVIDEND:
            # The official endpoint has no date-range input and documents
            # all-history retrieval.  Keep one immutable response per security
            # instead of filtering/re-writing provider bytes into a fake window.
            endpoint_requests.extend(
                {"ts_code": code, "fields": fields_text} for code in normalized_pool
            )
        else:
            for code in normalized_pool:
                endpoint_requests.extend(
                    {
                        "ts_code": code,
                        "start_date": start,
                        "end_date": end,
                        "fields": fields_text,
                    }
                    for start, end in windows
                )
        for sequence, params in enumerate(endpoint_requests, start=1):
            requests.append(
                _PlannedRequest(
                    endpoint=endpoint,
                    permission=permissions[endpoint],
                    sequence=sequence,
                    params=MappingProxyType(params),
                    relative_path=f"{endpoint.value}/request-{sequence:06d}.parquet",
                )
            )
    requests_tuple = tuple(requests)
    endpoint_plan_hashes: dict[TushareEndpoint, str] = {}
    endpoint_request_counts: dict[TushareEndpoint, int] = {}
    for endpoint in normalized_tables:
        endpoint_requests = tuple(item for item in requests_tuple if item.endpoint is endpoint)
        endpoint_plan_hashes[endpoint] = _capture_request_set_hash(endpoint_requests)
        endpoint_request_counts[endpoint] = len(endpoint_requests)
    return _IngestPlan(
        window=window,
        pool=normalized_pool,
        index_codes=normalized_index_codes,
        benchmark_codes=normalized_benchmark_codes,
        tables=tuple(endpoint for endpoint in _ENDPOINT_ORDER if endpoint in normalized_tables),
        fields=normalized_fields,
        requests=requests_tuple,
        plan_hash=_capture_request_set_hash(requests_tuple),
        endpoint_plan_hashes=MappingProxyType(endpoint_plan_hashes),
        endpoint_request_counts=MappingProxyType(endpoint_request_counts),
    )


def _capture_plan(
    *,
    context: RunDataContext,
    workspace: StagedIngestWorkspace,
    client: TushareRequestClient,
    plan: _IngestPlan,
    boundary: date | None,
    started_at: datetime,
    now: Callable[[], datetime],
    sleep: Callable[[float], None],
    audit,
) -> StagedRawIngest:
    provenance: list[SnapshotObjectProvenance] = []
    seen_keys: dict[TushareEndpoint, set[tuple[str, ...]]] = {
        endpoint: set() for endpoint in plan.tables
    }
    rows_by_table = {endpoint.value: 0 for endpoint in plan.tables}
    provider_response_body_count = 0
    empty_complete_index_months: list[tuple[str, str]] = []
    last_timestamp = started_at
    for request_number, request in enumerate(plan.requests, start=1):
        response, attempts = _request_with_retry(
            context=context,
            client=client,
            request=request,
            audit=audit,
            sleep=sleep,
        )
        fetched_at = _utc_timestamp(now(), "now()")
        if fetched_at < last_timestamp:
            raise StagedIngestError("ingest UTC clock 发生回退")
        _assert_before_locked_boundary(plan.window, fetched_at, boundary)
        last_timestamp = fetched_at
        try:
            response_frame, provider_response = _normalize_provider_response(request, response)
        except StagedIngestError as exc:
            raise _request_capture_error(plan, request, exc) from None
        # Detach provider-owned mutable buffers before validation.  The copied
        # frame is then verified again from the serialized shard below.
        frame = response_frame.copy(deep=True)
        empty_schema_materialized = frame.empty and len(frame.columns) == 0
        if empty_schema_materialized:
            # The official SDK returns a zero-row, zero-column DataFrame for
            # some valid empty responses (notably stock_basic P/G).  Materialize
            # only the already registered request schema so the immutable
            # Parquet shard remains readable and auditable.  Partial or non-empty
            # schema mismatches are still rejected below.
            frame = pd.DataFrame(columns=_ENDPOINT_FIELDS[request.endpoint])
        try:
            event_time, keys = _validate_response(request, frame)
        except StagedIngestError as exc:
            raise _request_capture_error(plan, request, exc) from None
        if event_time is None:
            # stock_basic has no request date range.  An empty status response
            # is evidence observed at receipt time, never a historical event.
            fetched_market_date = market_date(fetched_at, "fetched_at")
            event_time = DateWindow(fetched_market_date, fetched_market_date)
        if boundary is not None and event_time.end >= boundary:
            raise StagedIngestError(f"{request.endpoint.value} response event_time 触及 locked OOS")
        duplicate_keys = seen_keys[request.endpoint].intersection(keys)
        if duplicate_keys:
            raise StagedIngestError(f"{request.endpoint.value} response shards 含跨请求重复主键")
        seen_keys[request.endpoint].update(keys)
        if (
            request.endpoint is TushareEndpoint.INDEX_WEIGHT
            and not keys
            and _is_complete_index_month_request(request)
        ):
            empty_complete_index_months.append(
                (str(request.params["index_code"]), str(request.params["start_date"])[:6])
            )

        relative_path = request.relative_path
        destination = workspace.raw_root / relative_path
        content_hash, restored = _write_verified_parquet(
            frame,
            destination,
            workspace=workspace,
            provider_response=provider_response,
        )
        try:
            restored_event_time, restored_keys = _validate_response(request, restored)
        except StagedIngestError as exc:
            raise _request_capture_error(plan, request, exc, phase="parquet reread") from None
        if restored_event_time is None:
            fetched_market_date = market_date(fetched_at, "fetched_at")
            restored_event_time = DateWindow(fetched_market_date, fetched_market_date)
        if restored_event_time != event_time or restored_keys != keys:
            raise StagedIngestError("response shard 重读后与请求验证结果不一致")
        request_metadata: dict[str, object] = {
            "endpoint": request.endpoint.value,
            "params": dict(request.params),
            "permission": {
                "minimum_points": request.permission.minimum_points,
                "verified_access_ceiling": request.permission.access_ceiling,
                "basis": request.permission.permission_basis,
                "verified_on": request.permission.verified_on,
            },
            "attempts": attempts,
            "capture_format": _CAPTURE_FORMAT,
            "plan_hash": plan.plan_hash,
            "plan_request_count": len(plan.requests),
            "endpoint_plan_hash": plan.endpoint_plan_hashes[request.endpoint],
            "endpoint_request_count": plan.endpoint_request_counts[request.endpoint],
            "endpoint_sequence": request.sequence,
        }
        if provider_response is not None:
            request_metadata["provider_response"] = _provider_response_metadata(provider_response)
            provider_response_body_count += 1
        if isinstance(client, _EnvironmentTushareRequestClient):
            request_metadata["transport"] = dict(client.transport_identity)
        if empty_schema_materialized:
            request_metadata["provider_empty_schema"] = {
                "reported_columns": [],
                "materialized_columns": list(_ENDPOINT_FIELDS[request.endpoint]),
                "policy": "ZERO_ROW_ZERO_COLUMN_RESPONSE_ONLY",
            }
        if request.endpoint is TushareEndpoint.STOCK_BASIC:
            request_metadata["stock_basic_semantics"] = _stock_basic_response_semantics(frame)
        elif request.endpoint is TushareEndpoint.STK_LIMIT:
            request_metadata["limit_semantics"] = _stk_limit_response_semantics(frame)
        elif request.endpoint is TushareEndpoint.SUSPEND_D:
            request_metadata["suspension_semantics"] = _suspension_response_semantics(frame)
        elif request.endpoint is TushareEndpoint.DIVIDEND:
            request_metadata["response_semantics"] = _dividend_response_semantics(frame)
        elif request.endpoint is TushareEndpoint.INDEX_DAILY:
            request_metadata["benchmark_semantics"] = _benchmark_response_semantics()
        item = SnapshotObjectProvenance(
            root_id="raw",
            relative_path=relative_path,
            source=f"tushare.{request.endpoint.value}",
            event_time=event_time,
            available_at=fetched_at,
            fetched_at=fetched_at,
            as_of=market_date(fetched_at, "fetched_at"),
            request=request_metadata,
        )
        provenance.append(item)
        rows_by_table[request.endpoint.value] += len(frame)
        audit.append(
            context=context,
            action="dev.ingest.response.capture",
            decision=AuditDecision.ALLOW,
            reason="validated Tushare response captured as isolated parquet shard",
            details={
                "snapshot_id": context.snapshot_id,
                "request_number": request_number,
                "endpoint": request.endpoint.value,
                "relative_path": relative_path,
                "row_count": len(frame),
                "content_hash": content_hash,
                "fetched_at": fetched_at.isoformat(),
                "provider_response_body_preserved": provider_response is not None,
            },
        )
        # The production HTTPS adapter enforces the account-wide request-start
        # interval across processes.  Injected/offline adapters retain the
        # explicit post-response delay so a custom network client cannot make
        # this public pipeline silently unthrottled.
        if not _has_account_request_start_limiter(client):
            sleep(MIN_REQUEST_INTERVAL_SECONDS)

    index_keys = seen_keys.get(TushareEndpoint.INDEX_WEIGHT, set())
    missing_indices = sorted(set(plan.index_codes) - {key[0] for key in index_keys})
    if missing_indices:
        raise StagedIngestError("index_weight 未返回任何可用成分: " f"{', '.join(missing_indices)}")
    if empty_complete_index_months:
        missing = ", ".join(
            f"{index_code}:{month}" for index_code, month in empty_complete_index_months[:5]
        )
        suffix = "…" if len(empty_complete_index_months) > 5 else ""
        raise StagedIngestError(
            "index_weight 完整月请求存在空响应，无法证明月度覆盖: " f"{missing}{suffix}"
        )
    missing_constituents = sorted({key[1] for key in index_keys} - set(plan.pool))
    if missing_constituents:
        preview = ", ".join(missing_constituents[:5])
        suffix = "…" if len(missing_constituents) > 5 else ""
        raise StagedIngestError("index_weight 历史成分未完整纳入行情 pool: " f"{preview}{suffix}")

    benchmark_keys = seen_keys.get(TushareEndpoint.INDEX_DAILY, set())
    missing_benchmarks = sorted(set(plan.benchmark_codes) - {key[0] for key in benchmark_keys})
    if missing_benchmarks:
        raise StagedIngestError(
            "index_daily 未返回任何可用基准点位: " + ", ".join(missing_benchmarks)
        )

    return StagedRawIngest(
        raw_root=workspace.raw_root,
        window=plan.window,
        provenance=tuple(provenance),
        report={
            "capture_format": _CAPTURE_FORMAT,
            "request_count": len(plan.requests),
            "provider_response_body_count": provider_response_body_count,
            "plan_hash": plan.plan_hash,
            "rows_by_table": rows_by_table,
            "window": plan.window.to_dict(),
            "pool": list(plan.pool),
            "index_codes": list(plan.index_codes),
            "benchmark_codes": list(plan.benchmark_codes),
            "tables": [endpoint.value for endpoint in plan.tables],
            "fields": list(plan.fields),
        },
    )


def _request_capture_error(
    plan: _IngestPlan,
    request: _PlannedRequest,
    error: StagedIngestError,
    *,
    phase: str = "provider response",
) -> StagedIngestError:
    """Attach a credential-free request identity to a capture refusal."""
    safe_keys = (
        "ts_code",
        "index_code",
        "list_status",
        "exchange",
        "start_date",
        "end_date",
    )
    safe_params = ",".join(
        f"{key}={request.params[key]}" for key in safe_keys if key in request.params
    )
    endpoint_total = plan.endpoint_request_counts[request.endpoint]
    identity = (
        f"{request.endpoint.value} request {request.sequence}/{endpoint_total} "
        f"path={request.relative_path}"
    )
    if safe_params:
        identity = f"{identity} params({safe_params})"
    return StagedIngestError(f"{identity} {phase} refused: {error.reason}")


def _capture_request_set_hash(requests: Iterable[_PlannedRequest]) -> str:
    payload = sorted(
        (
            {
                "endpoint": item.endpoint.value,
                "sequence": item.sequence,
                "params": dict(item.params),
                "relative_path": item.relative_path,
            }
            for item in requests
        ),
        key=lambda item: (
            str(item["endpoint"]),
            int(item["sequence"]),
            str(item["relative_path"]),
        ),
    )
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _request_with_retry(
    *,
    context: RunDataContext,
    client: TushareRequestClient,
    request: _PlannedRequest,
    audit,
    sleep: Callable[[float], None],
) -> tuple[pd.DataFrame, int]:
    last_error_type = "unknown"
    for attempt in range(1, STAGED_MAX_REQUEST_ATTEMPTS + 1):
        permission = assert_tushare_endpoint_allowed(request.endpoint)
        if permission != request.permission:
            raise StagedIngestError("Tushare endpoint policy 在 ingest 期间发生变化")
        audit.append(
            context=context,
            action="dev.ingest.request",
            decision=AuditDecision.ALLOW,
            reason="allowlisted scoped Tushare request authorized",
            details={
                "snapshot_id": context.snapshot_id,
                "endpoint": request.endpoint.value,
                "sequence": request.sequence,
                "attempt": attempt,
                "minimum_points": permission.minimum_points,
                "verified_access_ceiling": permission.access_ceiling,
                "permission_basis": permission.permission_basis,
                "verified_on": permission.verified_on,
            },
        )
        try:
            frame = client.request(request.endpoint, params=dict(request.params))
            return frame, attempt
        except TushareEndpointBlockedError:
            raise
        except StagedIngestError:
            # Provider-declared errors, malformed bodies, credential echo and
            # other contract failures are deterministic; retrying cannot fix them.
            raise
        except Exception as exc:  # noqa: BLE001 - provider adapters have no common error base
            last_error_type = type(exc).__name__
            if attempt < STAGED_MAX_REQUEST_ATTEMPTS:
                sleep(
                    min(
                        STAGED_MAX_BACKOFF_SECONDS,
                        tushare_fetcher.BACKOFF_BASE**attempt,
                    )
                )
    raise StagedIngestError(
        f"Tushare {request.endpoint.value} 请求在 "
        f"{STAGED_MAX_REQUEST_ATTEMPTS} 次尝试后失败 ({last_error_type})"
    )


def _create_scoped_client(
    client_factory: Callable[[], TushareRequestClient],
) -> TushareRequestClient:
    error_type: str | None = None
    safe_error: StagedIngestError | None = None
    try:
        client = client_factory()
        request_method = getattr(client, "request", None)
    except StagedIngestError as exc:
        safe_error = exc
        client = None
        request_method = None
    except Exception as exc:  # noqa: BLE001 - adapters have no common construction error base
        error_type = type(exc).__name__
        client = None
        request_method = None
    if safe_error is not None:
        raise safe_error
    if error_type is not None:
        # Raise outside the except block so the provider exception (which may
        # contain a token or URL) is neither chained nor retained as context.
        raise StagedIngestError(f"scoped Tushare client 创建失败: {error_type}")
    if client is None or not callable(request_method):
        raise StagedIngestError("client_factory 未返回 scoped request client")
    return client


def _has_account_request_start_limiter(client: TushareRequestClient) -> bool:
    """Recognize only the built-in credential-hiding production adapter."""
    return isinstance(client, _EnvironmentTushareRequestClient)


def _validate_response(
    request: _PlannedRequest,
    frame: object,
) -> tuple[DateWindow | None, set[tuple[str, ...]]]:
    endpoint = request.endpoint
    if not isinstance(frame, pd.DataFrame):
        raise StagedIngestError(f"{endpoint.value} response 必须是 DataFrame")
    columns = list(frame.columns)
    if any(not isinstance(column, str) or not column for column in columns):
        raise StagedIngestError(f"{endpoint.value} response 字段名必须是非空字符串")
    lowered = [column.lower() for column in columns]
    if len(lowered) != len(set(lowered)):
        raise StagedIngestError(f"{endpoint.value} response 字段名重复/大小写冲突")
    if columns != lowered:
        raise StagedIngestError(f"{endpoint.value} response 字段名必须为规范小写")
    expected = set(_ENDPOINT_FIELDS[endpoint])
    if set(columns) != expected:
        missing = sorted(expected - set(columns))
        extra = sorted(set(columns) - expected)
        raise StagedIngestError(
            f"{endpoint.value} response schema 与已登记 fields 不一致 "
            f"(missing={missing}, extra={extra})"
        )

    if frame.empty:
        return _empty_response_event_time(request), set()

    if endpoint in _DAILY_ENDPOINTS:
        keys = _validate_security_daily_response(request, frame)
    elif endpoint is TushareEndpoint.INDEX_DAILY:
        keys = _validate_index_daily_response(request, frame)
    elif endpoint is TushareEndpoint.SUSPEND_D:
        keys = _validate_suspend_response(request, frame)
    elif endpoint is TushareEndpoint.TRADE_CAL:
        keys = _validate_trade_cal_response(request, frame)
    elif endpoint is TushareEndpoint.INDEX_WEIGHT:
        keys = _validate_index_weight_response(request, frame)
    elif endpoint is TushareEndpoint.DIVIDEND:
        keys = _validate_dividend_response(request, frame)
    else:
        keys = _validate_stock_basic_response(request, frame)
    event_time = _observed_event_window(endpoint, frame)
    return event_time, keys


def _empty_response_event_time(request: _PlannedRequest) -> DateWindow | None:
    """Bind an empty response to its explicit query coverage.

    Daily/calendar requests carry an exact event-date range.  ``stock_basic``
    has no historical query range, so its caller binds emptiness to receipt
    time after the response is received.
    """
    if "start_date" not in request.params or "end_date" not in request.params:
        return None
    return DateWindow(
        _compact_to_date(request.params["start_date"], "start_date"),
        _compact_to_date(request.params["end_date"], "end_date"),
    )


def _validate_security_daily_response(
    request: _PlannedRequest,
    frame: pd.DataFrame,
) -> set[tuple[str, ...]]:
    requested_code = str(request.params["ts_code"])
    codes = frame["ts_code"].astype("string").str.strip()
    if codes.isna().any() or not codes.eq(requested_code).all():
        raise StagedIngestError(f"{request.endpoint.value} response 含未请求或非规范 ts_code")
    if _A_SHARE_CODE_RE.fullmatch(requested_code) is None:
        raise StagedIngestError("request ts_code 不是规范 A 股代码")
    dates = _parse_date_series(frame["trade_date"], f"{request.endpoint.value}.trade_date")
    requested_start = _compact_to_date(request.params["start_date"], "start_date")
    requested_end = _compact_to_date(request.params["end_date"], "end_date")
    if min(dates) < requested_start or max(dates) > requested_end:
        raise StagedIngestError(f"{request.endpoint.value} response 日期越出该请求窗口")
    keys = {(code, value.isoformat()) for code, value in zip(codes, dates, strict=True)}
    if len(keys) != len(frame):
        raise StagedIngestError(f"{request.endpoint.value} response 含重复主键")
    if request.endpoint is TushareEndpoint.DAILY:
        _validate_daily_market_values(frame)
    elif request.endpoint is TushareEndpoint.ADJ_FACTOR:
        factor = _required_numeric_columns(frame, ("adj_factor",), "adj_factor")
        if factor["adj_factor"].le(0).any():
            raise StagedIngestError("adj_factor.adj_factor 必须大于 0")
    elif request.endpoint is TushareEndpoint.DAILY_BASIC:
        _validate_daily_basic_values(frame)
    elif request.endpoint is TushareEndpoint.STK_LIMIT:
        _validate_stk_limit_values(frame)
    return keys


def _validate_stk_limit_values(frame: pd.DataFrame) -> None:
    values = _required_numeric_columns(frame, ("up_limit", "down_limit"), "stk_limit")
    if (values <= 0).any().any():
        raise StagedIngestError("stk_limit 价格必须大于 0")
    raw_pre_close = frame["pre_close"]
    pre_close = pd.to_numeric(raw_pre_close, errors="coerce")
    observed = ~raw_pre_close.isna()
    invalid_observed = observed & (~np.isfinite(pre_close) | pre_close.le(0))
    if invalid_observed.any():
        raise StagedIngestError("stk_limit.pre_close 非空值必须为有限正数")
    invalid = values["down_limit"].gt(values["up_limit"])
    invalid |= observed & values["down_limit"].gt(pre_close)
    invalid |= observed & values["up_limit"].lt(pre_close)
    if invalid.any():
        raise StagedIngestError("stk_limit 不满足 down_limit <= pre_close <= up_limit")


def _validate_suspend_response(
    request: _PlannedRequest,
    frame: pd.DataFrame,
) -> set[tuple[str, ...]]:
    """Validate per-security daily suspension/resumption facts without inference."""
    requested_code = str(request.params["ts_code"])
    codes = frame["ts_code"].astype("string").str.strip().str.upper()
    if (
        _A_SHARE_CODE_RE.fullmatch(requested_code) is None
        or codes.isna().any()
        or not codes.eq(requested_code).all()
    ):
        raise StagedIngestError("suspend_d response 含未请求或非规范 ts_code")
    dates = _parse_date_series(frame["trade_date"], "suspend_d.trade_date")
    requested_start = _compact_to_date(request.params["start_date"], "start_date")
    requested_end = _compact_to_date(request.params["end_date"], "end_date")
    if min(dates) < requested_start or max(dates) > requested_end:
        raise StagedIngestError("suspend_d response 日期越出该请求窗口")
    event_types = frame["suspend_type"].astype("string").str.strip().str.upper()
    if event_types.isna().any() or not event_types.isin(("S", "R")).all():
        raise StagedIngestError("suspend_d.suspend_type 只允许 S/R")
    timing = frame["suspend_timing"]
    nonempty = timing.notna() & timing.astype("string").str.strip().ne("")
    if any(not isinstance(value, str) for value in timing[nonempty].tolist()):
        raise StagedIngestError("suspend_d.suspend_timing 非空值必须是字符串")
    keys = {
        (str(code), day.isoformat(), str(event_type))
        for code, day, event_type in zip(codes, dates, event_types, strict=True)
    }
    if len(keys) != len(frame):
        raise StagedIngestError("suspend_d response 含重复证券日期事件")
    return keys


def _suspension_response_semantics(frame: pd.DataFrame) -> dict[str, object]:
    """Record the narrow facts proved by the provider response."""
    event_types = frame["suspend_type"].astype("string").str.strip().str.upper()
    return {
        "scope": "PER_SECURITY_DATE_WINDOW",
        "event_type_counts": {
            event_type: int(event_types.eq(event_type).sum()) for event_type in ("S", "R")
        },
        "provider_update_frequency": "IRREGULAR",
        "request_completeness": "UNVERIFIED_NO_DOCUMENTED_ROW_CAP",
        "timing_interpretation": "UNINTERPRETED_PROVIDER_TEXT",
        "trust": "ACCOUNT_CAPABILITY_VERIFIED_COMPLETENESS_UNVERIFIED",
    }


def _stk_limit_response_semantics(frame: pd.DataFrame) -> dict[str, object]:
    missing = frame["pre_close"].isna()
    dates = sorted(frame.loc[missing, "trade_date"].astype("string").unique())
    return {
        "missing_pre_close_count": int(missing.sum()),
        "missing_pre_close_dates": dates,
        "missing_pre_close_policy": (
            "USE_OFFICIAL_LIMITS_AND_CROSS_CHECK_REFERENCE_WHEN_AVAILABLE"
        ),
        "up_down_limits_source": "PROVIDER_OBSERVED",
    }


def _validate_index_daily_response(
    request: _PlannedRequest,
    frame: pd.DataFrame,
) -> set[tuple[str, ...]]:
    requested_code = str(request.params["ts_code"]).strip().upper()
    codes = frame["ts_code"].astype("string").str.strip().str.upper()
    if (
        _INDEX_CODE_RE.fullmatch(requested_code) is None
        or codes.isna().any()
        or not codes.eq(requested_code).all()
    ):
        raise StagedIngestError("index_daily response 含未请求或非规范指数代码")
    dates = _parse_date_series(frame["trade_date"], "index_daily.trade_date")
    requested_start = _compact_to_date(request.params["start_date"], "start_date")
    requested_end = _compact_to_date(request.params["end_date"], "end_date")
    if min(dates) < requested_start or max(dates) > requested_end:
        raise StagedIngestError("index_daily response 日期越出该请求窗口")
    keys = {(str(code), value.isoformat()) for code, value in zip(codes, dates, strict=True)}
    if len(keys) != len(frame):
        raise StagedIngestError("index_daily response 含重复指数日期")
    _validate_index_market_values(frame)
    return keys


def _validate_index_market_values(frame: pd.DataFrame) -> None:
    columns = (
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "change",
        "pct_chg",
        "vol",
        "amount",
    )
    values = _required_numeric_columns(frame, columns, "index_daily")
    prices = ("open", "high", "low", "close", "pre_close")
    if values[list(prices)].le(0).any().any():
        raise StagedIngestError("index_daily price/pre_close 必须大于 0")
    if values[["vol", "amount"]].lt(0).any().any():
        raise StagedIngestError("index_daily vol/amount 不得为负")
    upper_body = values[["open", "close"]].max(axis=1)
    lower_body = values[["open", "close"]].min(axis=1)
    invalid = values["high"].lt(upper_body) | values["low"].gt(lower_body)
    invalid |= values["high"].lt(values["low"])
    if invalid.any():
        raise StagedIngestError("index_daily OHLC 不满足 low <= open/close <= high")


def _validate_index_weight_response(
    request: _PlannedRequest,
    frame: pd.DataFrame,
) -> set[tuple[str, ...]]:
    expected_index = str(request.params["index_code"])
    indices = frame["index_code"].astype("string").str.strip().str.upper()
    constituents = frame["con_code"].astype("string").str.strip().str.upper()
    if indices.isna().any() or not indices.eq(expected_index).all():
        raise StagedIngestError("index_weight.index_code 与请求不一致")
    if constituents.isna().any() or any(
        _A_SHARE_CODE_RE.fullmatch(code) is None for code in constituents
    ):
        raise StagedIngestError("index_weight response 含非规范 A 股成分代码")
    dates = _parse_date_series(frame["trade_date"], "index_weight.trade_date")
    requested_start = _compact_to_date(request.params["start_date"], "start_date")
    requested_end = _compact_to_date(request.params["end_date"], "end_date")
    if min(dates) < requested_start or max(dates) > requested_end:
        raise StagedIngestError("index_weight response 日期越出该月请求窗口")
    weights = _required_numeric_columns(frame, ("weight",), "index_weight")["weight"]
    if weights.le(0).any() or weights.gt(100).any():
        raise StagedIngestError("index_weight.weight 必须在 (0, 100] 内")
    grouped_weights: dict[tuple[str, date], list[float]] = {}
    for index_code, trade_day, weight in zip(indices, dates, weights, strict=True):
        grouped_weights.setdefault((str(index_code), trade_day), []).append(float(weight))
    for (index_code, trade_day), group_weights in grouped_weights.items():
        complete, total, tolerance = index_weight_sum_proof(group_weights)
        if not complete:
            raise StagedIngestError(
                f"index_weight {index_code} {trade_day} 权重合计 {total} "
                f"无法证明完整（四位小数舍入边界 ±{tolerance}）"
            )
    keys = {
        (index_code, con_code, trade_day.isoformat())
        for index_code, con_code, trade_day in zip(
            indices,
            constituents,
            dates,
            strict=True,
        )
    }
    if len(keys) != len(frame):
        raise StagedIngestError("index_weight response 含重复成分权重行")
    return keys


def _validate_trade_cal_response(
    request: _PlannedRequest,
    frame: pd.DataFrame,
) -> set[tuple[str, ...]]:
    exchange = frame["exchange"].astype("string").str.strip()
    if exchange.isna().any() or not exchange.eq("SSE").all():
        raise StagedIngestError("trade_cal response 仅允许 SSE")
    is_open = pd.to_numeric(frame["is_open"], errors="coerce")
    if is_open.isna().any() or not is_open.eq(1).all():
        raise StagedIngestError("trade_cal response 仅允许 is_open=1")
    dates = _parse_date_series(frame["cal_date"], "trade_cal.cal_date")
    requested_start = _compact_to_date(request.params["start_date"], "start_date")
    requested_end = _compact_to_date(request.params["end_date"], "end_date")
    if min(dates) < requested_start or max(dates) > requested_end:
        raise StagedIngestError("trade_cal response 日期越出该请求窗口")
    pretrade = _parse_optional_date_series(frame["pretrade_date"], "trade_cal.pretrade_date")
    if any(
        previous is not None and previous > current
        for previous, current in zip(pretrade, dates, strict=True)
    ):
        raise StagedIngestError("trade_cal.pretrade_date 不得晚于 cal_date")
    keys = {("SSE", value.isoformat()) for value in dates}
    if len(keys) != len(frame):
        raise StagedIngestError("trade_cal response 含重复主键")
    return keys


def _validate_dividend_response(
    request: _PlannedRequest,
    frame: pd.DataFrame,
) -> set[tuple[str, ...]]:
    """Validate one unfiltered, all-history response for a single security.

    Capture deliberately preserves proposals and revisions.  Only the later
    consumer may select implemented events; doing that here would erase the
    provider history needed to audit revisions and duplicate entitlements.
    """
    requested_code = str(request.params["ts_code"])
    codes = frame["ts_code"].astype("string").str.strip().str.upper()
    if (
        _A_SHARE_CODE_RE.fullmatch(requested_code) is None
        or codes.isna().any()
        or not codes.eq(requested_code).all()
    ):
        raise StagedIngestError("dividend response 含未请求或非规范 ts_code")

    processes = frame["div_proc"].astype("string").str.strip()
    if processes.isna().any() or processes.eq("").any():
        raise StagedIngestError("dividend.div_proc 不得为空")

    date_columns = _DIVIDEND_DATE_COLUMNS
    parsed_dates = {
        column: _parse_optional_date_series(frame[column], f"dividend.{column}")
        for column in date_columns
    }
    if any(all(value is None for value in row) for row in zip(*parsed_dates.values(), strict=True)):
        raise StagedIngestError("dividend 每行至少需要一个可审计日期")

    numeric_columns = (
        "stk_div",
        "stk_bo_rate",
        "stk_co_rate",
        "cash_div",
        "cash_div_tax",
        "base_share",
    )
    numeric = _optional_numeric_columns(frame, numeric_columns, "dividend")
    if any(numeric[column].dropna().lt(0).any() for column in numeric_columns):
        raise StagedIngestError("dividend 比例、现金与基准股本不得为负")

    canonical = frame.astype("string").fillna("")
    # The provider does return byte-for-byte equivalent business rows in real
    # history. RAW capture must preserve that fact instead of silently dropping
    # it or making the entire market snapshot impossible to publish. The
    # dividend consumer records multiplicity and blocks ambiguous accounting.
    return {
        tuple(str(value) for value in row) for row in canonical.itertuples(index=False, name=None)
    }


def _dividend_response_semantics(frame: pd.DataFrame) -> dict[str, object]:
    """Keep information dates separate from scheduled operational dates."""

    def observed_window(columns: tuple[str, ...]) -> dict[str, str] | None:
        observed: list[date] = []
        for column in columns:
            observed.extend(
                value
                for value in _parse_optional_date_series(frame[column], f"dividend.{column}")
                if value is not None
            )
        if not observed:
            return None
        return DateWindow(min(observed), max(observed)).to_dict()

    duplicate_mask = frame.duplicated(keep=False)
    duplicate_pattern_count = int(frame.loc[duplicate_mask].drop_duplicates().shape[0])
    duplicate_excess_count = int(len(frame) - len(frame.drop_duplicates()))
    return {
        "scope": "provider_documented_all_history_by_ts_code",
        "completeness": "UNVERIFIED",
        "truncation": "INDETERMINATE_NO_DOCUMENTED_CAP_OR_PAGINATION",
        "trust": "DEMO_UNVERIFIED",
        "empty_response": "EMPTY_OBSERVED_AT_FETCH" if frame.empty else None,
        "exact_duplicate_row_count": int(duplicate_mask.sum()),
        "exact_duplicate_excess_count": duplicate_excess_count,
        "exact_duplicate_pattern_count": duplicate_pattern_count,
        "exact_duplicate_policy": "PRESERVE_RAW_AND_BLOCK_AMBIGUOUS_CONSUMPTION",
        "knowledge_window": observed_window(("ann_date", "imp_ann_date")),
        "operational_window": observed_window(
            ("record_date", "ex_date", "pay_date", "div_listdate")
        ),
        "reference_window": observed_window(("end_date", "base_date")),
    }


def _benchmark_response_semantics() -> dict[str, str]:
    """Record what ``index_daily`` does not prove about benchmark returns."""
    return {
        "value_type": "PROVIDER_INDEX_LEVEL",
        "return_basis": "UNVERIFIED_PRICE_OR_TOTAL_RETURN",
        "dividend_treatment": "UNVERIFIED",
        "historical_availability": "UNVERIFIED",
        "request_completeness": "UNVERIFIED_NO_DOCUMENTED_ROW_CAP",
        "trust": "DEMO_UNVERIFIED",
    }


def _stock_basic_response_semantics(frame: pd.DataFrame) -> dict[str, object]:
    """Describe retained provider-only identities without promoting them to a universe."""
    codes = frame["ts_code"].astype("string").str.strip().str.upper()
    legacy_codes = sorted(
        str(code)
        for code in codes.dropna().unique()
        if _LEGACY_STOCK_BASIC_CODE_RE.fullmatch(str(code)) is not None
    )
    return {
        "scope": "PROVIDER_GLOBAL_LIST_STATUS_RESPONSE",
        "noncanonical_provider_codes": legacy_codes,
        "noncanonical_policy": "RETAINED_RAW_EXCLUDED_FROM_CANONICAL_UNIVERSE",
        "trust": "DEMO_UNVERIFIED" if legacy_codes else "DEMO",
    }


def _validate_stock_basic_response(
    request: _PlannedRequest,
    frame: pd.DataFrame,
) -> set[tuple[str, ...]]:
    codes = frame["ts_code"].astype("string").str.strip().str.upper()
    if codes.isna().any() or any(
        _A_SHARE_CODE_RE.fullmatch(code) is None
        and _LEGACY_STOCK_BASIC_CODE_RE.fullmatch(code) is None
        for code in codes
    ):
        raise StagedIngestError("stock_basic response 含非规范 A 股代码")
    expected_status = str(request.params["list_status"])
    status = frame["list_status"].astype("string").str.strip()
    if status.isna().any() or not status.eq(expected_status).all():
        raise StagedIngestError("stock_basic.list_status 与该请求不一致")
    if expected_status == "G":
        listed: list[date | None] = _parse_optional_date_series(
            frame["list_date"],
            "stock_basic.list_date",
        )
    else:
        listed = _parse_date_series(frame["list_date"], "stock_basic.list_date")
    delisted = _parse_optional_date_series(frame["delist_date"], "stock_basic.delist_date")
    if any(
        end is not None and (start is None or end < start)
        for start, end in zip(listed, delisted, strict=True)
    ):
        raise StagedIngestError("stock_basic.delist_date 不得早于 list_date")
    keys = {(str(code),) for code in codes}
    if len(keys) != len(frame):
        raise StagedIngestError("stock_basic response 含重复 ts_code")
    return keys


def _validate_daily_market_values(frame: pd.DataFrame) -> None:
    columns = (
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "change",
        "pct_chg",
        "vol",
        "amount",
    )
    values = _required_numeric_columns(frame, columns, "daily")
    price_columns = ("open", "high", "low", "close", "pre_close")
    if values[list(price_columns)].le(0).any().any():
        raise StagedIngestError("daily price/pre_close 必须大于 0")
    if values[["vol", "amount"]].lt(0).any().any():
        raise StagedIngestError("daily vol/amount 不得为负")
    upper_body = values[["open", "close"]].max(axis=1)
    lower_body = values[["open", "close"]].min(axis=1)
    invalid = values["high"].lt(upper_body) | values["low"].gt(lower_body)
    invalid |= values["high"].lt(values["low"])
    if invalid.any():
        raise StagedIngestError("daily OHLC 不满足 low <= open/close <= high")


def _validate_daily_basic_values(frame: pd.DataFrame) -> None:
    close = _required_numeric_columns(frame, ("close",), "daily_basic")
    if close["close"].le(0).any():
        raise StagedIngestError("daily_basic.close 必须大于 0")
    other_columns = tuple(
        column
        for column in _ENDPOINT_FIELDS[TushareEndpoint.DAILY_BASIC]
        if column not in {"ts_code", "trade_date", "close"}
    )
    values = _optional_numeric_columns(frame, other_columns, "daily_basic")
    nonnegative = (
        "turnover_rate",
        "turnover_rate_f",
        "volume_ratio",
        "dv_ratio",
        "total_mv",
        "circ_mv",
    )
    if any(values[column].dropna().lt(0).any() for column in nonnegative):
        raise StagedIngestError("daily_basic rate/volume/dividend/market-cap 字段不得为负")


def _required_numeric_columns(
    frame: pd.DataFrame,
    columns: Iterable[str],
    label: str,
) -> pd.DataFrame:
    converted: dict[str, pd.Series] = {}
    for column in columns:
        try:
            series = pd.to_numeric(frame[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise StagedIngestError(f"{label}.{column} 含非数值") from exc
        values = series.to_numpy(dtype="float64")
        if series.isna().any() or not np.isfinite(values).all():
            raise StagedIngestError(f"{label}.{column} 不得为空或非有限数")
        converted[column] = series
    return pd.DataFrame(converted, index=frame.index)


def _optional_numeric_columns(
    frame: pd.DataFrame,
    columns: Iterable[str],
    label: str,
) -> pd.DataFrame:
    converted: dict[str, pd.Series] = {}
    for column in columns:
        original = frame[column]
        present = original.notna() & original.astype("string").str.strip().ne("")
        series = pd.to_numeric(original, errors="coerce")
        if (present & series.isna()).any():
            raise StagedIngestError(f"{label}.{column} 含非数值")
        finite = series[present].to_numpy(dtype="float64")
        if finite.size and not np.isfinite(finite).all():
            raise StagedIngestError(f"{label}.{column} 含非有限数")
        converted[column] = series
    return pd.DataFrame(converted, index=frame.index)


def _observed_event_window(
    endpoint: TushareEndpoint,
    frame: pd.DataFrame,
) -> DateWindow | None:
    observed: list[date] = []
    for column in _EVENT_DATE_COLUMNS[endpoint]:
        observed.extend(
            value
            for value in _parse_optional_date_series(frame[column], f"{endpoint.value}.{column}")
            if value is not None
        )
    return DateWindow(min(observed), max(observed)) if observed else None


def _write_verified_parquet(
    frame: pd.DataFrame,
    destination: Path,
    *,
    workspace: StagedIngestWorkspace,
    provider_response: CapturedTushareResponse | None = None,
) -> tuple[str, pd.DataFrame]:
    if _directory_identity(workspace.root) != workspace._identity:
        raise StagedIngestError("ingest workspace 在 parquet 写入前发生替换")
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(destination.parent, 0o700, follow_symlinks=False)
    if os.path.lexists(destination):
        raise StagedIngestError("response shard 目标已存在，拒绝覆盖")
    pending = destination.with_name(f".{destination.name}.pending")
    if os.path.lexists(pending):
        raise StagedIngestError("response shard pending 目标已存在")
    try:
        if provider_response is None:
            frame.to_parquet(pending, index=False)
        else:
            table = pa.Table.from_pandas(frame, preserve_index=False)
            metadata = dict(table.schema.metadata or {})
            if (
                _PROVIDER_RESPONSE_METADATA_KEY in metadata
                or _PROVIDER_RESPONSE_INFO_KEY in metadata
            ):
                raise StagedIngestError("provider response metadata key 冲突")
            metadata[_PROVIDER_RESPONSE_METADATA_KEY] = provider_response.body
            metadata[_PROVIDER_RESPONSE_INFO_KEY] = _provider_response_info_bytes(provider_response)
            parquet.write_table(table.replace_schema_metadata(metadata), pending)
        os.chmod(pending, 0o600, follow_symlinks=False)
        pending_stat = pending.stat(follow_symlinks=False)
        if not stat.S_ISREG(pending_stat.st_mode) or pending_stat.st_nlink != 1:
            raise StagedIngestError("response shard 写入结果不是唯一 regular file")
        restored = pd.read_parquet(pending)
        try:
            pd.testing.assert_frame_equal(
                frame.reset_index(drop=True),
                restored.reset_index(drop=True),
                check_dtype=True,
                check_exact=True,
            )
        except AssertionError as exc:
            raise StagedIngestError("response parquet 重读与 provider DataFrame 不一致") from exc
        if provider_response is not None:
            arrow_metadata = parquet.ParquetFile(pending).schema_arrow.metadata or {}
            if arrow_metadata.get(
                _PROVIDER_RESPONSE_METADATA_KEY
            ) != provider_response.body or arrow_metadata.get(
                _PROVIDER_RESPONSE_INFO_KEY
            ) != _provider_response_info_bytes(
                provider_response
            ):
                raise StagedIngestError("provider response bytes 未被 Parquet 精确保留")
        os.rename(pending, destination)
        if _directory_identity(workspace.root) != workspace._identity:
            raise StagedIngestError("ingest workspace 在 parquet 写入期间发生替换")
        return _stable_file_hash(destination), restored
    finally:
        if os.path.lexists(pending) and pending.is_file() and not pending.is_symlink():
            pending.unlink()


def _stable_file_hash(path: Path) -> str:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    digest = hashlib.sha256()
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise StagedIngestError("response shard 不是唯一 regular file")
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        after = os.fstat(descriptor)
        if _stat_identity(before) != _stat_identity(after):
            raise StagedIngestError("response shard 在 hash 期间发生变化")
    finally:
        os.close(descriptor)
    final = path.stat(follow_symlinks=False)
    if _stat_identity(final) != _stat_identity(after):
        raise StagedIngestError("response shard 在 hash 后发生替换")
    return digest.hexdigest()


def _normalize_pool(pool: Iterable[str]) -> tuple[str, ...]:
    if isinstance(pool, (str, bytes, Mapping)):
        raise StagedIngestError("pool 必须是股票代码序列")
    try:
        values = [str(code).strip().upper() for code in pool]
    except TypeError as exc:
        raise StagedIngestError("pool 必须是股票代码序列") from exc
    if not values or any(not code for code in values):
        raise StagedIngestError("pool 不得为空")
    if len(values) != len(set(values)):
        raise StagedIngestError("pool 不得含重复代码")
    invalid = sorted(code for code in values if _A_SHARE_CODE_RE.fullmatch(code) is None)
    if invalid:
        raise StagedIngestError(f"pool 含非规范 A 股代码: {invalid[:3]}")
    return tuple(sorted(values))


def _normalize_index_codes(
    index_codes: Iterable[str],
    *,
    label: str = "index_codes",
) -> tuple[str, ...]:
    if isinstance(index_codes, (str, bytes, Mapping)):
        raise StagedIngestError(f"{label} 必须是指数代码序列")
    try:
        values = [str(code).strip().upper() for code in index_codes]
    except TypeError as exc:
        raise StagedIngestError(f"{label} 必须是指数代码序列") from exc
    if any(not code for code in values):
        raise StagedIngestError(f"{label} 不得含空值")
    if len(values) != len(set(values)):
        raise StagedIngestError(f"{label} 不得重复")
    invalid = sorted(code for code in values if _INDEX_CODE_RE.fullmatch(code) is None)
    if invalid:
        raise StagedIngestError(f"{label} 含非规范指数代码: {invalid[:3]}")
    return tuple(sorted(values))


def _monthly_request_windows(window: DateWindow) -> tuple[tuple[str, str], ...]:
    current = pd.Timestamp(window.start).replace(day=1)
    final = pd.Timestamp(window.end)
    result: list[tuple[str, str]] = []
    while current <= final:
        month_end = current + pd.offsets.MonthEnd(0)
        start = max(current, pd.Timestamp(window.start))
        end = min(month_end, final)
        result.append((start.strftime("%Y%m%d"), end.strftime("%Y%m%d")))
        current = current + pd.offsets.MonthBegin(1)
    return tuple(result)


def _index_weight_request_window(window: DateWindow) -> DateWindow:
    """Include one complete prior month so a mid-month run can get a causal seed."""
    first_of_month = pd.Timestamp(window.start).replace(day=1)
    previous_month_start = first_of_month - pd.offsets.MonthBegin(1)
    return DateWindow(previous_month_start.date(), window.end)


def _is_complete_index_month_request(request: _PlannedRequest) -> bool:
    start = _compact_to_date(request.params["start_date"], "start_date")
    end = _compact_to_date(request.params["end_date"], "end_date")
    month_end = (pd.Timestamp(start) + pd.offsets.MonthEnd(0)).date()
    return start.day == 1 and end == month_end


def _normalize_tables(
    tables: Iterable[TushareEndpoint | str],
) -> frozenset[TushareEndpoint]:
    if isinstance(tables, (str, bytes, Mapping)):
        raise StagedIngestError("tables 必须是 Tushare endpoint 序列")
    try:
        values = list(tables)
    except TypeError as exc:
        raise StagedIngestError("tables 必须是 Tushare endpoint 序列") from exc
    if not values:
        raise StagedIngestError("tables 不得为空")
    normalized: list[TushareEndpoint] = []
    for value in values:
        permission = assert_tushare_endpoint_allowed(value)
        normalized.append(TushareEndpoint(permission.endpoint))
    if len(normalized) != len(set(normalized)):
        raise StagedIngestError("tables 不得重复")
    return frozenset(normalized)


def _normalize_fields(
    fields: Iterable[str],
    *,
    tables: frozenset[TushareEndpoint],
) -> tuple[str, ...]:
    if isinstance(fields, (str, bytes, Mapping)):
        raise StagedIngestError("fields 必须是字段序列")
    try:
        values = tuple(str(value).strip().lower() for value in fields)
    except TypeError as exc:
        raise StagedIngestError("fields 必须是字段序列") from exc
    if not values or any(not value for value in values):
        raise StagedIngestError("fields 不得为空")
    if len(values) != len(set(values)):
        raise StagedIngestError("fields 不得重复")
    unknown = sorted(set(values) - set(_FIELD_SOURCE))
    if unknown:
        raise StagedIngestError(f"fields 含未注册 Qlib 字段: {unknown}")
    missing_sources = sorted(
        {_FIELD_SOURCE[value].value for value in values if _FIELD_SOURCE[value] not in tables}
    )
    if missing_sources:
        raise StagedIngestError(f"fields 缺少 staged source tables: {missing_sources}")
    return values


def _validate_ingest_context(context: RunDataContext) -> None:
    if not isinstance(context, RunDataContext):
        raise TypeError("context 必须是 RunDataContext")
    if context.plane is not DataPlane.DEV or context.purpose is not AccessPurpose.INGEST:
        raise StagedIngestError("Tushare staged ingest 必须使用 DEV/INGEST context")
    if context.protocol_hash == UNSEALED_DEMO_PROTOCOL:
        raise StagedIngestError("Tushare staged ingest 要求完整 protocol/provenance hash")


def _assert_before_locked_boundary(
    window: DateWindow,
    timestamp: datetime,
    boundary: date | None,
) -> None:
    if boundary is None:
        return
    if window.start >= boundary or window.end >= boundary:
        raise StagedIngestError("ingest request window 触及 locked OOS")
    if market_date(timestamp) >= boundary:
        raise StagedIngestError("ingest information watermark 触及 locked OOS")


def _utc_timestamp(value: datetime, field_name: str) -> datetime:
    if not isinstance(value, datetime):
        raise StagedIngestError(f"{field_name} 必须返回 datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise StagedIngestError(f"{field_name} 必须返回带时区的 UTC timestamp")
    return value.astimezone(UTC)


def _parse_date_series(series: pd.Series, label: str) -> list[date]:
    values = series.astype("string").str.strip().str.replace("-", "", regex=False)
    if values.isna().any() or values.eq("").any():
        raise StagedIngestError(f"{label} 不得为空")
    try:
        parsed = pd.to_datetime(values, format="%Y%m%d", errors="raise")
    except (TypeError, ValueError) as exc:
        raise StagedIngestError(f"{label} 含非法日期") from exc
    return [value.date() for value in parsed]


def _parse_optional_date_series(series: pd.Series, label: str) -> list[date | None]:
    result: list[date | None] = []
    for value in series.tolist():
        if value is None or pd.isna(value) or str(value).strip() == "":
            result.append(None)
            continue
        result.append(_compact_to_date(value, label))
    return result


def _compact_to_date(value: object, label: str) -> date:
    text = str(value).strip().replace("-", "")
    try:
        if len(text) != 8 or not text.isdigit():
            raise ValueError
        return date.fromisoformat(f"{text[:4]}-{text[4:6]}-{text[6:]}")
    except ValueError as exc:
        raise StagedIngestError(f"{label} 必须是 YYYYMMDD 日期") from exc


def _existing_private_directory(value: str | Path, field_name: str) -> Path:
    path = _absolute_path(value, field_name)
    _reject_untrusted_symlink_components(path)
    path = path.resolve(strict=False)
    if not path.is_dir():
        raise StagedIngestError(f"{field_name} 必须是已存在目录")
    _reject_unsafe_writable_ancestors(path, field_name)
    item_stat = path.stat(follow_symlinks=False)
    if item_stat.st_uid != os.geteuid():
        raise StagedIngestError(f"{field_name} 必须由当前 OS 用户持有")
    if item_stat.st_mode & 0o022:
        raise StagedIngestError(f"{field_name} 不得 group/world writable")
    return path


def _prepare_private_directory(value: str | Path, field_name: str) -> Path:
    path = _absolute_path(value, field_name)
    _reject_untrusted_symlink_components(path)
    existing_ancestor = path
    while not os.path.lexists(existing_ancestor):
        existing_ancestor = existing_ancestor.parent
    if not existing_ancestor.is_dir():
        raise StagedIngestError(f"{field_name} 的最近现存祖先必须是目录")
    _reject_unsafe_writable_ancestors(
        existing_ancestor.resolve(strict=True),
        f"{field_name} creation boundary",
    )
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return _existing_private_directory(path, field_name)


def _reject_unsafe_writable_ancestors(path: Path, field_name: str) -> None:
    try:
        assert_trusted_directory_ancestors(path, label=field_name)
    except UnsafeFilesystemBoundary as exc:
        raise StagedIngestError(str(exc)) from exc


def _absolute_path(value: str | Path, field_name: str) -> Path:
    if not isinstance(value, (str, Path)):
        raise StagedIngestError(f"{field_name} 必须是路径")
    text = os.fspath(value)
    if not text or "\x00" in text:
        raise StagedIngestError(f"{field_name} 路径非法")
    return Path(os.path.abspath(os.path.expanduser(text)))


def _reject_untrusted_symlink_components(path: Path) -> None:
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        if not os.path.lexists(current):
            break
        item_stat = current.lstat()
        if stat.S_ISLNK(item_stat.st_mode) and item_stat.st_uid != 0:
            raise StagedIngestError(f"staging path 禁止用户可控 symlink: {current}")


def _directory_identity(path: Path) -> tuple[int, int]:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise StagedIngestError(f"无法安全打开 staging directory: {path}") from exc
    try:
        item_stat = os.fstat(descriptor)
        if not stat.S_ISDIR(item_stat.st_mode):
            raise StagedIngestError(f"staging path 不是目录: {path}")
        return item_stat.st_dev, item_stat.st_ino
    finally:
        os.close(descriptor)


def _stat_identity(item_stat: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (
        item_stat.st_dev,
        item_stat.st_ino,
        item_stat.st_mode,
        item_stat.st_size,
        item_stat.st_mtime_ns,
        item_stat.st_ctime_ns,
    )


def _contains_path(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
    except ValueError:
        return False
    return True


def _record_ingest_denial(
    store: ImmutableDevSnapshotStore,
    context: RunDataContext,
    reason: str,
) -> None:
    try:
        store.audit.append(
            context=context,
            action="dev.ingest.pipeline",
            decision=AuditDecision.DENY,
            reason=reason,
            details={"snapshot_id": context.snapshot_id},
        )
    except Exception:  # noqa: BLE001 - denial logging is deliberately best effort
        return


def _cleanup_workspace_best_effort(
    workspace: StagedIngestWorkspace,
    *,
    store: ImmutableDevSnapshotStore,
    context: RunDataContext,
    published: bool,
) -> None:
    """Never let cleanup turn an atomic publish into an ambiguous failure."""
    try:
        workspace.cleanup()
    except Exception as exc:  # noqa: BLE001 - cleanup refusal must preserve primary outcome
        try:
            store.audit.append(
                context=context,
                action="dev.ingest.workspace.cleanup",
                decision=AuditDecision.DENY,
                reason="staged workspace cleanup requires explicit recovery",
                details={
                    "snapshot_id": context.snapshot_id,
                    "published": published,
                    "error_type": type(exc).__name__,
                },
            )
        except Exception:  # noqa: BLE001 - publication/error outcome remains authoritative
            return
