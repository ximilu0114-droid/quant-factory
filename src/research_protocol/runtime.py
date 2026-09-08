"""Fail-closed runtime gate for M0 research entry points.

The gate is deliberately independent of the CLI and of any backtest/generation
implementation.  Callers must obtain a :class:`RunAuthorization` before doing
payload work or touching market data.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from enum import Enum
from pathlib import Path
from typing import TypeVar
from uuid import uuid4

from .decisions import is_tbd
from .hash import compute_content_hash
from .io import PathLike, from_yaml
from .paths import default_protocol_path
from .types import ResearchProtocol
from .validation import assert_research_ready, assert_valid_protocol

_RESEARCH_AUTHORIZATION_SECRET = secrets.token_bytes(32)


class RunMode(str, Enum):
    """The trust level requested by a caller."""

    DEMO = "demo"
    RESEARCH = "research"


class RunPurpose(str, Enum):
    """The operation to be authorized."""

    BACKTEST = "backtest"
    GENERATE = "generate"
    OPTIMIZE = "optimize"
    ANTI_OVERFIT = "anti_overfit"
    DATA_PULL = "data_pull"
    DATA_CONVERT = "data_convert"
    FORWARD_VALIDATION = "forward_validation"
    WEB = "web"


@dataclass(frozen=True)
class RunAuthorization:
    """Serializable evidence that the protocol gate approved a run."""

    run_id: str
    label: str
    protocol_name: str
    protocol_version: str
    protocol_hash: str
    purpose: str
    mode: str
    locked_oos_start: str | None
    # Exact protocol fields seen by preflight, including an unsealed DEMO draft.
    # This is provenance only and never upgrades a draft to a sealed protocol.
    protocol_provenance_hash: str = ""
    _research_identity_json: str = field(default="", repr=False)
    _research_signature: str = field(default="", repr=False, compare=False)

    def to_dict(self) -> dict[str, object]:
        """Return the mandatory manifest fragment used by every artifact."""
        result: dict[str, object] = {
            "run_id": self.run_id,
            "requested_run_mode": self.mode,
            "credibility": self.label,
            "purpose": self.purpose,
            "protocol": {
                "name": self.protocol_name,
                "version": self.protocol_version,
                "content_hash": self.protocol_hash,
                "provenance_hash": self.protocol_provenance_hash,
            },
            "data_boundary": {"locked_oos_start": self.locked_oos_start},
            "blocked_reasons": [],
        }
        if self._research_identity_json:
            result["research_data_certification"] = json.loads(self._research_identity_json)
            result["authorization_scope"] = "DEV_DATA_ONLY"
            result["promotion_blockers"] = [
                "campaign_cross_family_trial_budget_not_certified",
                "strategy_decision_cutoff_binding_not_certified",
                "candidate_lifecycle_and_locked_oos_not_authorized",
            ]
        return result


def _issue_research_authorization(
    authorization: RunAuthorization, identity: dict[str, object]
) -> RunAuthorization:
    """Bind a verifier-issued data scope to this exact process-local authorization."""
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    bound = replace(authorization, _research_identity_json=encoded)
    signature = hmac.new(
        _RESEARCH_AUTHORIZATION_SECRET,
        _research_authorization_bytes(bound),
        hashlib.sha256,
    ).hexdigest()
    return replace(bound, _research_signature=signature)


def _research_authorization_bytes(authorization: RunAuthorization) -> bytes:
    return json.dumps(
        authorization.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def verify_research_run_authorization(authorization: RunAuthorization) -> dict[str, object]:
    """Reject constructed, altered, expired, or process-external research grants."""
    if not isinstance(authorization, RunAuthorization):
        raise RunBlockedError("研究数据权限必须来自已验证 RunAuthorization")
    if authorization.label != "RESEARCH" or authorization.mode != RunMode.RESEARCH.value:
        raise RunBlockedError("不是已认证的 RESEARCH 数据授权")
    try:
        expected = hmac.new(
            _RESEARCH_AUTHORIZATION_SECRET,
            _research_authorization_bytes(authorization),
            hashlib.sha256,
        ).hexdigest()
        if not authorization._research_signature or not hmac.compare_digest(
            authorization._research_signature, expected
        ):
            raise ValueError("capability signature")
        identity = json.loads(authorization._research_identity_json)
        expires_at = datetime.fromisoformat(identity["expires_at"])
        if expires_at.tzinfo is None or expires_at <= datetime.now(UTC):
            raise ValueError("expired capability")
        if identity["evidence_class"] != "PRODUCTION":
            raise ValueError("non-production evidence")
    except (KeyError, TypeError, ValueError) as exc:
        raise RunBlockedError("RESEARCH 数据授权未签发、内容被替换或已过期") from exc
    return identity


class RunBlockedError(RuntimeError):
    """A fail-closed runtime refusal, always visibly labelled ``BLOCKED``."""

    label = "BLOCKED"

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"[{self.label}] {reason}")


T = TypeVar("T")
ProtocolLoader = Callable[[PathLike], ResearchProtocol]
Payload = Callable[[RunAuthorization], T]


def authorize_run(
    *,
    mode: RunMode | str,
    purpose: RunPurpose | str,
    protocol_path: PathLike | None = None,
    explicit_protocol: bool = False,
    research_capable: bool = False,
    start: date | str | None = None,
    end: date | str | None = None,
    protocol_loader: ProtocolLoader = from_yaml,
) -> RunAuthorization:
    """Load and validate a protocol before permitting a runtime operation.

    ``explicit_protocol`` is supplied by the caller that implements a
    ``--research`` option.  Research mode refuses to use an implicit/default
    protocol.  Demo mode may use the repository draft protocol, but still
    receives structural validation.

    No payload callback or market-data I/O belongs in this function.  Failures
    are all normalized to :class:`RunBlockedError` so an entry point can expose
    one unambiguous, fail-closed result.
    """
    run_mode = _coerce_mode(mode)
    run_purpose = _coerce_purpose(purpose)

    # Ordinary entry points cannot self-grant research authority through a
    # boolean. The separate owner-signed, certificate-bound data authorization
    # path is the only issuer; these checks remain before protocol I/O.
    if run_mode is RunMode.RESEARCH:
        if not research_capable:
            raise RunBlockedError("该入口尚未支持 RESEARCH 运行")
        raise RunBlockedError(
            "禁止通过 research_capable 自行授予 RESEARCH 资格；"
            "必须走封存批次与独立评估器晋级路径"
        )
    if run_mode is RunMode.RESEARCH and not explicit_protocol:
        raise RunBlockedError("RESEARCH 运行必须显式指定 protocol")
    if run_mode is RunMode.RESEARCH and protocol_path is None:
        raise RunBlockedError("RESEARCH 运行缺少 protocol YAML")

    try:
        selected_path = (
            Path(protocol_path) if protocol_path is not None else default_protocol_path()
        )
        protocol = protocol_loader(selected_path)
        if not isinstance(protocol, ResearchProtocol):
            raise TypeError("protocol_loader 必须返回 ResearchProtocol")
        if run_mode is RunMode.RESEARCH:
            assert_research_ready(protocol)
        else:
            assert_valid_protocol(protocol)
        _assert_date_range_does_not_touch_locked_oos(protocol, start=start, end=end)
    except RunBlockedError:
        raise
    except Exception as exc:
        raise RunBlockedError(f"protocol 或运行范围校验失败：{exc}") from exc

    return RunAuthorization(
        run_id=uuid4().hex,
        # Run mode records caller intent. M0 has only one successful artifact
        # credibility level: DEMO. Never emit a non-existent "RESEARCH" tag.
        label="DEMO",
        protocol_name=protocol.name,
        protocol_version=protocol.version,
        protocol_hash=protocol.content_hash,
        purpose=run_purpose.value,
        mode=run_mode.value,
        locked_oos_start=(
            None
            if is_tbd(protocol.locked_oos_window.locked_oos_start)
            else str(protocol.locked_oos_window.locked_oos_start)
        ),
        protocol_provenance_hash=(protocol.content_hash or compute_content_hash(protocol)),
    )


def execute_authorized(
    payload: Payload[T],
    **authorization_kwargs: object,
) -> T:
    """Authorize first, then invoke ``payload`` exactly once on success.

    This small wrapper gives entry points a safe ordering primitive: a blocked
    request cannot start strategy generation, backtest I/O, or optimization.
    """
    authorization = authorize_run(**authorization_kwargs)  # type: ignore[arg-type]
    return payload(authorization)


def _coerce_mode(value: RunMode | str) -> RunMode:
    try:
        return RunMode(value)
    except (TypeError, ValueError) as exc:
        raise RunBlockedError(f"未知 run mode: {value!r}") from exc


def _coerce_purpose(value: RunPurpose | str) -> RunPurpose:
    try:
        return RunPurpose(value)
    except (TypeError, ValueError) as exc:
        raise RunBlockedError(f"未知 run purpose: {value!r}") from exc


def _assert_date_range_does_not_touch_locked_oos(
    protocol: ResearchProtocol,
    *,
    start: date | str | None,
    end: date | str | None,
) -> None:
    """Refuse ranges that reach a decided locked-OOS start; never clip them."""
    requested_start = _parse_date(start, "start") if start is not None else None
    requested_end = _parse_date(end, "end") if end is not None else None
    if (
        requested_start is not None
        and requested_end is not None
        and requested_start > requested_end
    ):
        raise RunBlockedError("运行日期范围要求 start 不得晚于 end")

    # A draft protocol may intentionally leave its per-campaign OOS boundary
    # undecided while running DEMO workflows.  That means there is no OOS
    # boundary to enforce yet; it does not turn the boundary into a global
    # project setting.  Basic range validation above still applies.
    raw_oos_start = protocol.locked_oos_window.locked_oos_start
    if is_tbd(raw_oos_start):
        return
    locked_oos_start = _parse_date(raw_oos_start, "locked_oos_window.locked_oos_start")
    for field_name, requested in (("start", requested_start), ("end", requested_end)):
        if requested is not None and requested >= locked_oos_start:
            raise RunBlockedError(
                f"{field_name}={requested.isoformat()} 触及锁定 OOS 起点 "
                f"{locked_oos_start.isoformat()}；禁止自动裁切"
            )


def _parse_date(value: date | str, field: str) -> date:
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise TypeError(f"{field} 必须是 YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} 必须是 YYYY-MM-DD") from exc
