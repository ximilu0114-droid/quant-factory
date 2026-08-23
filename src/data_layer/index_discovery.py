"""Create-only planning artifacts for a point-in-time index market-data pool.

The artifact breaks the request-planning cycle: historical ``index_weight``
must be observed before the complete security pool is known.  It is never
research evidence.  Final snapshot publication repeats and seals every index
request, then rejects any constituent missing from the discovered pool.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from types import MappingProxyType

import pandas as pd

from src.data_access import (
    AuditDecision,
    AuditLedger,
    DataAccessDenied,
    DateWindow,
    RunDataContext,
)
from src.data_access.fs_safety import (
    UnsafeFilesystemBoundary,
    assert_trusted_creation_boundary,
    assert_trusted_directory_ancestors,
)
from src.data_access.types import parse_date
from src.data_layer.staged_ingest import (
    _ENDPOINT_FIELDS,
    CapturedTushareResponse,
    StagedIngestError,
    TushareRequestClient,
    _assert_before_locked_boundary,
    _capture_request_set_hash,
    _compact_to_date,
    _create_scoped_client,
    _index_weight_request_window,
    _is_complete_index_month_request,
    _monthly_request_windows,
    _normalize_index_codes,
    _normalize_provider_response,
    _open_environment_client,
    _PlannedRequest,
    _provider_request_hash,
    _provider_response_metadata,
    _request_with_retry,
    _utc_now,
    _utc_timestamp,
    _validate_ingest_context,
    _validate_response,
)
from src.data_layer.tushare_policy import (
    TushareEndpoint,
    assert_tushare_endpoint_allowed,
)

_DISCOVERY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_INDEX_RE = re.compile(r"^[A-Z0-9]{3,16}\.[A-Z0-9]{2,8}$")
_STOCK_RE = re.compile(r"^[0-9]{6}\.(SH|SZ|BJ)$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
_SCHEMA_VERSION = "quantfactory.index-pool-discovery.v1"


class IndexDiscoveryError(StagedIngestError):
    """An index planning request or artifact failed closed."""


@dataclass(frozen=True, slots=True)
class IndexPoolDiscovery:
    """Immutable, path-free union of observed historical index constituents."""

    discovery_id: str
    protocol_hash: str
    window: DateWindow
    request_window: DateWindow
    index_codes: tuple[str, ...]
    constituents: tuple[str, ...]
    request_plan_hash: str
    schedule_observation_hash: str
    captured_at: str
    request_evidence: tuple[Mapping[str, object], ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.discovery_id, str)
            or _DISCOVERY_ID_RE.fullmatch(self.discovery_id) is None
        ):
            raise IndexDiscoveryError("discovery_id 非法")
        for field in ("protocol_hash", "request_plan_hash", "schedule_observation_hash"):
            if (
                not isinstance(getattr(self, field), str)
                or _SHA256_RE.fullmatch(getattr(self, field)) is None
            ):
                raise IndexDiscoveryError(f"{field} 必须是 SHA-256")
        if not isinstance(self.window, DateWindow) or not isinstance(
            self.request_window, DateWindow
        ):
            raise IndexDiscoveryError("discovery window 必须完整")
        if not self.request_window.contains(self.window):
            raise IndexDiscoveryError("index request_window 未包含目标 window")
        codes = tuple(self.index_codes)
        constituents = tuple(self.constituents)
        if not codes or codes != tuple(sorted(set(codes))):
            raise IndexDiscoveryError("index_codes 必须非空、唯一且排序")
        if any(_INDEX_RE.fullmatch(code) is None for code in codes):
            raise IndexDiscoveryError("index_codes 含非规范指数代码")
        if not constituents or constituents != tuple(sorted(set(constituents))):
            raise IndexDiscoveryError("constituents 必须非空、唯一且排序")
        if any(_STOCK_RE.fullmatch(code) is None for code in constituents):
            raise IndexDiscoveryError("discovery 含非规范 A 股代码")
        try:
            captured = datetime.fromisoformat(self.captured_at)
        except (TypeError, ValueError) as exc:
            raise IndexDiscoveryError("captured_at 必须是 ISO-8601") from exc
        if captured.tzinfo is None or captured.utcoffset() is None:
            raise IndexDiscoveryError("captured_at 必须带时区")
        evidence = tuple(_freeze_mapping(item) for item in self.request_evidence)
        if not evidence:
            raise IndexDiscoveryError("request_evidence 不得为空")
        sequences = [item.get("sequence") for item in evidence]
        if sequences != list(range(1, len(evidence) + 1)):
            raise IndexDiscoveryError("request_evidence sequence 不连续")
        for item in evidence:
            if set(item) != {
                "attempts",
                "event_window",
                "fetched_at",
                "params",
                "provider_response",
                "row_count",
                "sequence",
            }:
                raise IndexDiscoveryError("request_evidence 字段集非法")
            if not isinstance(item["params"], Mapping) or not isinstance(
                item["provider_response"], Mapping
            ):
                raise IndexDiscoveryError("request_evidence 容器非法")
        _validate_evidence_contract(
            evidence=evidence,
            requests=_build_index_requests(codes, self.request_window),
            request_plan_hash=self.request_plan_hash,
        )
        object.__setattr__(self, "index_codes", codes)
        object.__setattr__(self, "constituents", constituents)
        object.__setattr__(self, "request_evidence", evidence)

    @property
    def research_ready(self) -> bool:
        return False

    @property
    def discovery_hash(self) -> str:
        return _hash(self.body_dict())

    def body_dict(self) -> dict[str, object]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "status": "PLANNING_ONLY",
            "research_ready": False,
            "required_next_step": "FINAL_SNAPSHOT_MUST_RECAPTURE_INDEX_WEIGHT",
            "discovery_id": self.discovery_id,
            "protocol_hash": self.protocol_hash,
            "window": self.window.to_dict(),
            "request_window": self.request_window.to_dict(),
            "index_codes": list(self.index_codes),
            "constituents": list(self.constituents),
            "constituent_count": len(self.constituents),
            "request_count": len(self.request_evidence),
            "request_plan_hash": self.request_plan_hash,
            "schedule_observation_hash": self.schedule_observation_hash,
            "captured_at": self.captured_at,
            "request_evidence": [_plain(item) for item in self.request_evidence],
        }

    def to_dict(self) -> dict[str, object]:
        return {**self.body_dict(), "discovery_hash": self.discovery_hash}


def discover_index_pool_from_environment(
    *,
    context: RunDataContext,
    audit: AuditLedger,
    window: DateWindow,
    index_codes: Iterable[str],
    discovery_id: str,
    output_path: str | Path,
    locked_oos_start: date | str | None,
) -> IndexPoolDiscovery:
    """Capture a planning-only constituent union with the scoped HTTPS adapter."""
    failure: IndexDiscoveryError | None = None
    try:
        return _discover_index_pool(
            context=context,
            audit=audit,
            window=window,
            index_codes=index_codes,
            discovery_id=discovery_id,
            output_path=output_path,
            locked_oos_start=locked_oos_start,
            client_factory=_open_environment_client,
            now=_utc_now,
            sleep=time.sleep,
        )
    except IndexDiscoveryError as exc:
        failure = exc
    except DataAccessDenied as exc:
        failure = IndexDiscoveryError(exc.reason)
    except Exception as exc:  # noqa: BLE001 - sanitize adapter/filesystem internals
        failure = IndexDiscoveryError(f"index discovery 失败: {type(exc).__name__}")
    assert failure is not None
    _record_discovery_denial(audit, context, failure.reason)
    raise failure


def _discover_index_pool(
    *,
    context: RunDataContext,
    audit: AuditLedger,
    window: DateWindow,
    index_codes: Iterable[str],
    discovery_id: str,
    output_path: str | Path,
    locked_oos_start: date | str | None,
    client_factory: Callable[[], TushareRequestClient],
    now: Callable[[], datetime],
    sleep: Callable[[float], None],
) -> IndexPoolDiscovery:
    _validate_ingest_context(context)
    if not isinstance(audit, AuditLedger):
        raise TypeError("audit 必须是 AuditLedger")
    if not isinstance(window, DateWindow):
        raise IndexDiscoveryError("window 必须是 DateWindow")
    if not isinstance(discovery_id, str) or _DISCOVERY_ID_RE.fullmatch(discovery_id) is None:
        raise IndexDiscoveryError("discovery_id 非法")
    codes = _normalize_index_codes(index_codes)
    if not codes:
        raise IndexDiscoveryError("index_codes 不得为空")
    request_window = _index_weight_request_window(window)
    requests = list(_build_index_requests(codes, request_window))
    plan_hash = _capture_request_set_hash(requests)
    boundary = (
        parse_date(locked_oos_start, "locked_oos_start") if locked_oos_start is not None else None
    )
    started_at = _utc_timestamp(now(), "now()")
    _assert_before_locked_boundary(window, started_at, boundary)
    target = _prepare_output_target(output_path)
    audit.append(
        context=context,
        action="dev.index-discovery.plan",
        decision=AuditDecision.ALLOW,
        reason="planning-only index_weight request set authorized",
        details={
            "discovery_id": discovery_id,
            "window": window.to_dict(),
            "request_window": request_window.to_dict(),
            "index_codes": list(codes),
            "request_count": len(requests),
            "request_plan_hash": plan_hash,
        },
    )
    client = _create_scoped_client(client_factory)
    observed_keys: set[tuple[str, ...]] = set()
    schedule_rows: list[tuple[str, str, str, str]] = []
    evidence: list[Mapping[str, object]] = []
    empty_complete_months: list[str] = []
    last_timestamp = started_at
    for request in requests:
        response, attempts = _request_with_retry(
            context=context,
            client=client,
            request=request,
            audit=audit,
            sleep=sleep,
        )
        fetched_at = _utc_timestamp(now(), "now()")
        if fetched_at < last_timestamp:
            raise IndexDiscoveryError("index discovery UTC clock 发生回退")
        _assert_before_locked_boundary(window, fetched_at, boundary)
        last_timestamp = fetched_at
        response_frame, provider_response = _normalize_provider_response(request, response)
        if not isinstance(provider_response, CapturedTushareResponse):
            raise IndexDiscoveryError("production discovery 必须保留精确 HTTP response body")
        frame = response_frame.copy(deep=True)
        if frame.empty and len(frame.columns) == 0:
            frame = pd.DataFrame(columns=_ENDPOINT_FIELDS[TushareEndpoint.INDEX_WEIGHT])
        event_window, keys = _validate_response(request, frame)
        assert event_window is not None
        if boundary is not None and event_window.end >= boundary:
            raise IndexDiscoveryError("index_weight response 触及 locked OOS")
        if observed_keys.intersection(keys):
            raise IndexDiscoveryError("index_weight discovery 含跨请求重复主键")
        observed_keys.update(keys)
        if not keys and _is_complete_index_month_request(request):
            empty_complete_months.append(
                f"{request.params['index_code']}:{str(request.params['start_date'])[:6]}"
            )
        for row in frame.itertuples(index=False):
            schedule_rows.append(
                (
                    str(row.index_code).strip().upper(),
                    str(row.con_code).strip().upper(),
                    str(row.trade_date),
                    format(float(row.weight), ".17g"),
                )
            )
        provider_metadata = _provider_response_metadata(provider_response)
        evidence.append(
            MappingProxyType(
                {
                    "sequence": request.sequence,
                    "params": dict(request.params),
                    "attempts": attempts,
                    "row_count": len(frame),
                    "event_window": event_window.to_dict(),
                    "fetched_at": fetched_at.isoformat(timespec="microseconds"),
                    "provider_response": provider_metadata,
                }
            )
        )
        audit.append(
            context=context,
            action="dev.index-discovery.response",
            decision=AuditDecision.ALLOW,
            reason="validated index_weight response observed for pool planning",
            details={
                "discovery_id": discovery_id,
                "sequence": request.sequence,
                "row_count": len(frame),
                "body_sha256": provider_metadata["body_sha256"],
                "fetched_at": fetched_at.isoformat(timespec="microseconds"),
            },
        )
    missing_indices = sorted(set(codes) - {key[0] for key in observed_keys})
    if missing_indices:
        raise IndexDiscoveryError("index_weight 未返回任何可用成分: " + ", ".join(missing_indices))
    if empty_complete_months:
        raise IndexDiscoveryError(
            "index_weight 完整月请求存在空响应: " + ", ".join(empty_complete_months[:5])
        )
    constituents = tuple(sorted({key[1] for key in observed_keys}))
    discovery = IndexPoolDiscovery(
        discovery_id=discovery_id,
        protocol_hash=context.protocol_hash,
        window=window,
        request_window=request_window,
        index_codes=codes,
        constituents=constituents,
        request_plan_hash=plan_hash,
        schedule_observation_hash=_hash(sorted(schedule_rows)),
        captured_at=last_timestamp.isoformat(timespec="microseconds"),
        request_evidence=tuple(evidence),
    )
    audit.append(
        context=context,
        action="dev.index-discovery.publish-authorize",
        decision=AuditDecision.ALLOW,
        reason="planning-only index constituent union authorized for create-only publish",
        details={
            "discovery_id": discovery.discovery_id,
            "discovery_hash": discovery.discovery_hash,
            "constituent_count": len(discovery.constituents),
            "request_plan_hash": discovery.request_plan_hash,
        },
    )
    write_index_pool_discovery(discovery, target)
    return discovery


def write_index_pool_discovery(
    discovery: IndexPoolDiscovery,
    path: str | Path,
) -> Path:
    """Create one read-only canonical JSON artifact without overwriting."""
    if not isinstance(discovery, IndexPoolDiscovery):
        raise TypeError("discovery 必须是 IndexPoolDiscovery")
    target = _prepare_output_target(path)
    parent = target.parent
    parent_identity = _directory_identity(parent)
    payload = (_canonical_json(discovery.to_dict()) + "\n").encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(prefix=".index-discovery-", dir=parent)
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o400)
        os.write(descriptor, payload)
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = -1
        if _directory_identity(parent) != parent_identity:
            raise IndexDiscoveryError("output parent 在发布期间发生替换")
        os.link(temporary, target, follow_symlinks=False)
        temporary.unlink()
        _fsync_directory(parent)
    except BaseException:
        if descriptor >= 0:
            os.close(descriptor)
        if os.path.lexists(temporary):
            temporary.unlink()
        raise
    return target


def read_index_pool_discovery(path: str | Path) -> IndexPoolDiscovery:
    """Read and verify a create-only discovery artifact from one descriptor."""
    payload = _read_regular(path)

    def unique_pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in items:
            if key in result:
                raise IndexDiscoveryError("discovery JSON 含重复 key")
            result[key] = value
        return result

    try:
        value = json.loads(payload, object_pairs_hook=unique_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IndexDiscoveryError("discovery 不是规范 JSON") from exc
    if not isinstance(value, dict):
        raise IndexDiscoveryError("discovery 必须是 JSON object")
    expected = {
        "captured_at",
        "constituent_count",
        "constituents",
        "discovery_hash",
        "discovery_id",
        "index_codes",
        "protocol_hash",
        "request_count",
        "request_evidence",
        "request_plan_hash",
        "request_window",
        "required_next_step",
        "research_ready",
        "schedule_observation_hash",
        "schema_version",
        "status",
        "window",
    }
    if set(value) != expected:
        raise IndexDiscoveryError("discovery 字段集非法")
    if (
        value["schema_version"] != _SCHEMA_VERSION
        or value["status"] != "PLANNING_ONLY"
        or value["research_ready"] is not False
        or value["required_next_step"] != "FINAL_SNAPSHOT_MUST_RECAPTURE_INDEX_WEIGHT"
    ):
        raise IndexDiscoveryError("discovery 信任标签非法")
    try:
        discovery = IndexPoolDiscovery(
            discovery_id=value["discovery_id"],
            protocol_hash=value["protocol_hash"],
            window=_window(value["window"], "window"),
            request_window=_window(value["request_window"], "request_window"),
            index_codes=tuple(value["index_codes"]),
            constituents=tuple(value["constituents"]),
            request_plan_hash=value["request_plan_hash"],
            schedule_observation_hash=value["schedule_observation_hash"],
            captured_at=value["captured_at"],
            request_evidence=tuple(value["request_evidence"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise IndexDiscoveryError(f"discovery 容器非法: {exc}") from None
    if (
        value["constituent_count"] != len(discovery.constituents)
        or value["request_count"] != len(discovery.request_evidence)
        or value["discovery_hash"] != discovery.discovery_hash
        or value != discovery.to_dict()
    ):
        raise IndexDiscoveryError("discovery hash/count/canonical 校验失败")
    return discovery


def _window(value: object, field: str) -> DateWindow:
    if not isinstance(value, Mapping) or set(value) != {"start", "end"}:
        raise IndexDiscoveryError(f"{field} 必须是完整 window")
    return DateWindow(value["start"], value["end"])


def _build_index_requests(
    codes: tuple[str, ...],
    request_window: DateWindow,
) -> tuple[_PlannedRequest, ...]:
    permission = assert_tushare_endpoint_allowed(TushareEndpoint.INDEX_WEIGHT)
    fields = ",".join(_ENDPOINT_FIELDS[TushareEndpoint.INDEX_WEIGHT])
    requests: list[_PlannedRequest] = []
    for code in codes:
        for start, end in _monthly_request_windows(request_window):
            sequence = len(requests) + 1
            requests.append(
                _PlannedRequest(
                    endpoint=TushareEndpoint.INDEX_WEIGHT,
                    permission=permission,
                    sequence=sequence,
                    params=MappingProxyType(
                        {
                            "index_code": code,
                            "start_date": start,
                            "end_date": end,
                            "fields": fields,
                        }
                    ),
                    relative_path=f"index_weight/request-{sequence:06d}.parquet",
                )
            )
    return tuple(requests)


def _validate_evidence_contract(
    *,
    evidence: tuple[Mapping[str, object], ...],
    requests: tuple[_PlannedRequest, ...],
    request_plan_hash: str,
) -> None:
    if len(evidence) != len(requests):
        raise IndexDiscoveryError("request_evidence 数量与请求计划不一致")
    if _capture_request_set_hash(requests) != request_plan_hash:
        raise IndexDiscoveryError("request_plan_hash 与窗口/指数不一致")
    provider_fields = {
        "body_sha256",
        "body_size",
        "content_type",
        "format",
        "http_status",
        "metadata_key",
        "request_hash",
        "storage",
    }
    for item, request in zip(evidence, requests, strict=True):
        if item["sequence"] != request.sequence or dict(item["params"]) != dict(request.params):
            raise IndexDiscoveryError("request_evidence 与请求计划不一致")
        attempts = item["attempts"]
        row_count = item["row_count"]
        if (
            not isinstance(attempts, int)
            or isinstance(attempts, bool)
            or attempts < 1
            or not isinstance(row_count, int)
            or isinstance(row_count, bool)
            or row_count < 0
        ):
            raise IndexDiscoveryError("request_evidence attempts/row_count 非法")
        try:
            fetched_at = datetime.fromisoformat(item["fetched_at"])
        except (TypeError, ValueError) as exc:
            raise IndexDiscoveryError("request_evidence fetched_at 非法") from exc
        if fetched_at.tzinfo is None or fetched_at.utcoffset() is None:
            raise IndexDiscoveryError("request_evidence fetched_at 必须带时区")
        event_window = _window(item["event_window"], "event_window")
        requested = DateWindow(
            _compact_to_date(request.params["start_date"], "start_date"),
            _compact_to_date(request.params["end_date"], "end_date"),
        )
        if not requested.contains(event_window):
            raise IndexDiscoveryError("request_evidence event_window 越出请求")
        provider = item["provider_response"]
        if set(provider) != provider_fields:
            raise IndexDiscoveryError("provider_response 字段集非法")
        if (
            not isinstance(provider["body_sha256"], str)
            or _SHA256_RE.fullmatch(provider["body_sha256"]) is None
            or not isinstance(provider["request_hash"], str)
            or provider["request_hash"] != _provider_request_hash(request.endpoint, request.params)
            or not isinstance(provider["body_size"], int)
            or isinstance(provider["body_size"], bool)
            or provider["body_size"] <= 0
            or provider["http_status"] != 200
        ):
            raise IndexDiscoveryError("provider_response 完整性字段非法")


def _freeze_mapping(value: Mapping[str, object]) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise IndexDiscoveryError("request_evidence item 必须是 mapping")
    return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _prepare_output_target(path: str | Path) -> Path:
    if not isinstance(path, (str, Path)):
        raise IndexDiscoveryError("output_path 必须是路径")
    requested = Path(path).expanduser().absolute()
    if requested.suffix.lower() != ".json" or not requested.name.startswith("index-discovery-"):
        raise IndexDiscoveryError("output 必须是 index-discovery-*.json")
    try:
        assert_trusted_creation_boundary(requested.parent, label="index discovery output")
        requested.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        parent = requested.parent.resolve(strict=True)
        assert_trusted_directory_ancestors(parent, label="index discovery output")
    except (OSError, UnsafeFilesystemBoundary) as exc:
        raise IndexDiscoveryError(f"output filesystem boundary 不可信: {exc}") from None
    target = parent / requested.name
    if os.path.lexists(target):
        raise IndexDiscoveryError("output 已存在，拒绝覆盖")
    return target


def _read_regular(path: str | Path) -> bytes:
    requested = Path(path).expanduser().absolute()
    try:
        assert_trusted_creation_boundary(requested.parent, label="index discovery input")
        parent = requested.parent.resolve(strict=True)
        assert_trusted_directory_ancestors(parent, label="index discovery input")
    except (OSError, UnsafeFilesystemBoundary) as exc:
        raise IndexDiscoveryError(f"discovery filesystem boundary 不可信: {exc}") from None
    target = parent / requested.name
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(target, flags)
    except OSError as exc:
        raise IndexDiscoveryError("discovery 无法安全读取") from exc
    payload = bytearray()
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_uid != os.geteuid()
            or before.st_nlink != 1
            or bool(before.st_mode & 0o022)
            or before.st_size > _MAX_ARTIFACT_BYTES
        ):
            raise IndexDiscoveryError("discovery 文件身份/权限/大小非法")
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            payload.extend(chunk)
            if len(payload) > _MAX_ARTIFACT_BYTES:
                raise IndexDiscoveryError("discovery 超过大小上限")
        after = os.fstat(descriptor)
        identity = lambda item: (
            item.st_dev,
            item.st_ino,
            item.st_size,
            item.st_mtime_ns,
            stat.S_IMODE(item.st_mode),
        )
        if identity(before) != identity(after) or len(payload) != after.st_size:
            raise IndexDiscoveryError("discovery 读取期间发生变化")
    finally:
        os.close(descriptor)
    return bytes(payload)


def _directory_identity(path: Path) -> tuple[int, int, int]:
    item = path.stat(follow_symlinks=False)
    return item.st_dev, item.st_ino, stat.S_IMODE(item.st_mode)


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _record_discovery_denial(
    audit: AuditLedger,
    context: RunDataContext,
    reason: str,
) -> None:
    try:
        audit.append(
            context=context,
            action="dev.index-discovery.pipeline",
            decision=AuditDecision.DENY,
            reason=reason,
            details={"discovery_id": context.snapshot_id},
        )
    except Exception:  # noqa: BLE001 - denial logging must preserve the primary failure
        return


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _hash(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


__all__ = [
    "IndexDiscoveryError",
    "IndexPoolDiscovery",
    "discover_index_pool_from_environment",
    "read_index_pool_discovery",
    "write_index_pool_discovery",
]
