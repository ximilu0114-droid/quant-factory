"""Create-only capture of official CSI benchmark semantics evidence.

The sealed benchmark remains Tushare data.  This module captures independent
issuer bytes only for full-session comparison and code/return-basis review.  It
does not select a benchmark, choose an error tolerance, or approve the evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from urllib.parse import urlencode, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from src.data_access.fs_safety import (
    UnsafeFilesystemBoundary,
    assert_trusted_creation_boundary,
    assert_trusted_directory_ancestors,
)

from .benchmark import (
    _SEMANTICS_EVIDENCE_SCHEMA,
    BenchmarkDataError,
    SealedBenchmarkSeries,
    _validated_reference_series,
)

_CSI_REFERENCE_ENDPOINT = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
_CSI_300_FACTSHEET = (
    "https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/"
    "detail/files/zh_CN/000300factsheet.pdf"
)
_TUSHARE_INDEX_DAILY_DOCUMENT = "https://tushare.pro/document/2?doc_id=95"
_HTTP_TIMEOUT_SECONDS = 30
_MAX_RESPONSE_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class CsiBenchmarkEvidenceSpec:
    """One explicitly documented Tushare-to-CSI benchmark identity."""

    provider_index_code: str
    official_index_code: str
    official_index_name: str
    return_basis: str
    dividend_treatment: str


@dataclass(frozen=True, slots=True)
class CapturedBenchmarkSemanticsEvidence:
    """Identity of one immutable evidence directory."""

    root: Path
    provider_index_code: str
    official_index_code: str
    session_count: int
    evidence_manifest_hash: str
    reference_series_hash: str
    max_observed_absolute_error: float

    def to_dict(self) -> dict[str, object]:
        return {
            "status": "CAPTURED_AWAITING_EXPLICIT_ATTESTATION",
            "research_ready": False,
            "root": str(self.root),
            "provider_index_code": self.provider_index_code,
            "official_index_code": self.official_index_code,
            "session_count": self.session_count,
            "evidence_manifest_hash": self.evidence_manifest_hash,
            "reference_series_hash": self.reference_series_hash,
            "max_observed_absolute_error": self.max_observed_absolute_error,
            "required_next_step": "OWNER_SELECTS_EXPLICIT_MAX_ABSOLUTE_ERROR_AND_APPROVES_MEANING",
        }


_SUPPORTED_CSI_BENCHMARKS: Mapping[str, CsiBenchmarkEvidenceSpec] = MappingProxyType(
    {
        "000300.SH": CsiBenchmarkEvidenceSpec(
            provider_index_code="000300.SH",
            official_index_code="000300",
            official_index_name="沪深300指数",
            return_basis="PRICE_INDEX",
            dividend_treatment="NOT_REINVESTED",
        ),
        "H00300.CSI": CsiBenchmarkEvidenceSpec(
            provider_index_code="H00300.CSI",
            official_index_code="H00300",
            official_index_name="沪深300全收益指数",
            return_basis="GROSS_TOTAL_RETURN_INDEX",
            dividend_treatment="GROSS_REINVESTED",
        ),
    }
)


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        del req, fp, code, msg, headers, newurl


def capture_official_csi_benchmark_evidence(
    benchmark: SealedBenchmarkSeries,
    *,
    output_dir: str | Path,
) -> CapturedBenchmarkSemanticsEvidence:
    """Capture issuer/reference bytes for one already sealed benchmark series."""
    if not isinstance(benchmark, SealedBenchmarkSeries):
        raise TypeError("benchmark 必须是 SealedBenchmarkSeries")
    if benchmark.semantics_attestation is not None:
        raise BenchmarkDataError("benchmark 已绑定 semantics attestation")
    spec = _SUPPORTED_CSI_BENCHMARKS.get(benchmark.index_code)
    if spec is None:
        raise BenchmarkDataError(f"官方 CSI evidence capture 尚未登记映射: {benchmark.index_code}")

    target, parent = _validated_new_evidence_target(output_dir)
    reference_uri = _reference_uri(spec, benchmark)
    methodology = _fetch_https_bytes(
        _CSI_300_FACTSHEET,
        allowed_media_types=frozenset({"application/pdf"}),
    )
    if not methodology.startswith(b"%PDF-"):
        raise BenchmarkDataError("CSI methodology/factsheet 响应不是 PDF")
    provider_mapping = _fetch_https_bytes(
        _TUSHARE_INDEX_DAILY_DOCUMENT,
        allowed_media_types=frozenset({"text/html"}),
    )
    if b"index_daily" not in provider_mapping:
        raise BenchmarkDataError("Tushare provider mapping 响应未包含 index_daily")
    reference_response = _fetch_https_bytes(
        reference_uri,
        allowed_media_types=frozenset({"application/json"}),
    )
    reference, reference_series_hash = _validated_reference_series(
        reference_response,
        official_index_code=spec.official_index_code,
    )
    observed_dates = tuple(item.trade_date for item in benchmark.observations)
    reference_dates = tuple(reference["trade_date"].tolist())
    if reference_dates != observed_dates:
        raise BenchmarkDataError("official CSI capture 与 sealed benchmark 交易日不完全一致")
    official_values = reference["close"].tolist()
    provider_values = [item.close for item in benchmark.observations]
    maximum_error = max(
        (
            abs(float(provider) - float(official))
            for provider, official in zip(provider_values, official_values, strict=True)
        ),
        default=0.0,
    )
    if not math.isfinite(maximum_error):
        raise BenchmarkDataError("benchmark 比较误差非有限数")

    artifacts = {
        "methodology": (
            "000300-factsheet.pdf",
            methodology,
            _CSI_300_FACTSHEET,
        ),
        "provider_mapping": (
            "tushare-index-daily.html",
            provider_mapping,
            _TUSHARE_INDEX_DAILY_DOCUMENT,
        ),
        "reference_series": (
            f"{spec.official_index_code}-official-levels.json",
            reference_response,
            reference_uri,
        ),
    }
    evidence = {
        "schema_version": _SEMANTICS_EVIDENCE_SCHEMA,
        "provider_index_code": spec.provider_index_code,
        "official_index_code": spec.official_index_code,
        "official_index_name": spec.official_index_name,
        "issuer": "中证指数有限公司",
        "return_basis": spec.return_basis,
        "dividend_treatment": spec.dividend_treatment,
        "artifacts": {
            name: {
                "relative_path": relative_path,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "source_uri": source_uri,
            }
            for name, (relative_path, payload, source_uri) in artifacts.items()
        },
    }
    evidence_payload = (
        json.dumps(
            evidence,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    _publish_evidence_directory(
        target,
        parent=parent,
        files={
            **{relative_path: payload for relative_path, payload, _uri in artifacts.values()},
            "evidence.json": evidence_payload,
        },
    )
    return CapturedBenchmarkSemanticsEvidence(
        root=target,
        provider_index_code=spec.provider_index_code,
        official_index_code=spec.official_index_code,
        session_count=len(observed_dates),
        evidence_manifest_hash=hashlib.sha256(evidence_payload).hexdigest(),
        reference_series_hash=reference_series_hash,
        max_observed_absolute_error=maximum_error,
    )


def _reference_uri(
    spec: CsiBenchmarkEvidenceSpec,
    benchmark: SealedBenchmarkSeries,
) -> str:
    first = benchmark.observations[0].trade_date.strftime("%Y%m%d")
    last = benchmark.observations[-1].trade_date.strftime("%Y%m%d")
    query = urlencode(
        {
            "indexCode": spec.official_index_code,
            "startDate": first,
            "endDate": last,
        }
    )
    return f"{_CSI_REFERENCE_ENDPOINT}?{query}"


def _fetch_https_bytes(
    url: str,
    *,
    allowed_media_types: frozenset[str],
) -> bytes:
    parsed = urlparse(url)
    allowed_hosts = {"www.csindex.com.cn", "oss-ch.csindex.com.cn", "tushare.pro"}
    if (
        parsed.scheme != "https"
        or parsed.hostname not in allowed_hosts
        or parsed.port is not None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise BenchmarkDataError("benchmark evidence source URL 不在固定 HTTPS 边界内")
    request = Request(
        url,
        headers={
            "Accept": ", ".join(sorted(allowed_media_types)),
            "Accept-Encoding": "identity",
            "User-Agent": "QuantFactory/0.1 benchmark-evidence",
        },
        method="GET",
    )
    opener = build_opener(_NoRedirectHandler())
    try:
        with opener.open(request, timeout=_HTTP_TIMEOUT_SECONDS) as response:
            status_code = int(response.getcode())
            final_url = response.geturl()
            content_encoding = (response.headers.get("Content-Encoding") or "").strip().lower()
            content_type = (
                (response.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            )
            payload = response.read(_MAX_RESPONSE_BYTES + 1)
    except BenchmarkDataError:
        raise
    except Exception as exc:  # noqa: BLE001 - network errors are normalized
        raise BenchmarkDataError(
            f"benchmark evidence HTTPS 抓取失败: {type(exc).__name__}"
        ) from None
    if final_url != url:
        raise BenchmarkDataError("benchmark evidence HTTPS source 发生未授权跳转")
    if status_code != 200:
        raise BenchmarkDataError(f"benchmark evidence HTTPS status 异常: {status_code}")
    if content_encoding not in {"", "identity"}:
        raise BenchmarkDataError("benchmark evidence 必须以 identity encoding 封存")
    if content_type not in allowed_media_types:
        raise BenchmarkDataError("benchmark evidence HTTPS media type 非法")
    if not payload or len(payload) > _MAX_RESPONSE_BYTES:
        raise BenchmarkDataError("benchmark evidence HTTPS response 为空或超出 64 MiB")
    return payload


def _validated_new_evidence_target(value: str | Path) -> tuple[Path, Path]:
    if not isinstance(value, (str, Path)) or not os.fspath(value) or "\x00" in os.fspath(value):
        raise BenchmarkDataError("benchmark evidence output_dir 路径非法")
    requested = Path(value).expanduser().absolute()
    try:
        requested = assert_trusted_creation_boundary(
            requested,
            label="benchmark evidence output_dir",
        )
        if os.path.lexists(requested):
            raise BenchmarkDataError("benchmark evidence output_dir 已存在，禁止覆盖")
        parent = requested.parent.resolve(strict=True)
        assert_trusted_directory_ancestors(parent, label="benchmark evidence parent")
        parent_stat = parent.stat(follow_symlinks=False)
        if (
            not stat.S_ISDIR(parent_stat.st_mode)
            or parent_stat.st_uid not in {0, os.geteuid()}
            or parent_stat.st_mode & 0o022
        ):
            raise BenchmarkDataError(
                "benchmark evidence parent 必须由当前用户/root 持有且不得可被其他用户写入"
            )
    except BenchmarkDataError:
        raise
    except (OSError, UnsafeFilesystemBoundary) as exc:
        raise BenchmarkDataError(f"benchmark evidence output_dir 不安全: {exc}") from exc
    return requested, parent


def _publish_evidence_directory(
    target: Path,
    *,
    parent: Path,
    files: Mapping[str, bytes],
) -> None:
    lock_path = parent / f".{target.name}.publish.lock"
    lock_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_CLOEXEC"):
        lock_flags |= os.O_CLOEXEC
    try:
        lock_descriptor = os.open(lock_path, lock_flags, 0o600)
    except FileExistsError as exc:
        raise BenchmarkDataError("benchmark evidence 同名发布正在进行") from exc
    staging: Path | None = None
    published = False
    try:
        os.close(lock_descriptor)
        if os.path.lexists(target):
            raise BenchmarkDataError("benchmark evidence output_dir 已存在，禁止覆盖")
        staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=parent))
        for relative_path, payload in sorted(files.items()):
            if Path(relative_path).name != relative_path or not payload:
                raise BenchmarkDataError("benchmark evidence artifact 名称或内容非法")
            artifact = staging / relative_path
            descriptor = os.open(
                artifact,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_CLOEXEC", 0),
                0o400,
            )
            try:
                view = memoryview(payload)
                while view:
                    written = os.write(descriptor, view)
                    if written <= 0:
                        raise OSError("short write")
                    view = view[written:]
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        directory_descriptor = os.open(staging, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
        os.chmod(staging, 0o500)
        os.rename(staging, target)
        staging = None
        published = True
        parent_descriptor = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(parent_descriptor)
        finally:
            os.close(parent_descriptor)
    except BenchmarkDataError:
        raise
    except Exception as exc:
        raise BenchmarkDataError(f"benchmark evidence 发布失败: {type(exc).__name__}") from exc
    finally:
        if staging is not None and staging.exists():
            os.chmod(staging, 0o700)
            shutil.rmtree(staging)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            if not published:
                raise
