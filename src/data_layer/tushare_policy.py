"""Project allowlist for Tushare Pro endpoints.

The repository owner has capped Tushare usage at 2100 points.  Endpoint
permission changes are therefore reviewed code changes: callers may not infer
access merely from token presence, dynamically dispatch an arbitrary API name,
or silently try a higher-tier endpoint.  When official minimum points are not
published, an owner-authorized account probe may establish only account
capability; it never certifies response completeness.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Final

PROJECT_TUSHARE_POINT_LIMIT: Final = 2100
PERMISSION_VERIFIED_ON: Final = "2026-08-11"


class TushareEndpoint(str, Enum):
    """Endpoints currently used by the data fetcher and allowed by policy."""

    STOCK_BASIC = "stock_basic"
    TRADE_CAL = "trade_cal"
    DAILY = "daily"
    ADJ_FACTOR = "adj_factor"
    DAILY_BASIC = "daily_basic"
    STK_LIMIT = "stk_limit"
    SUSPEND_D = "suspend_d"
    INDEX_DAILY = "index_daily"
    INDEX_WEIGHT = "index_weight"
    DIVIDEND = "dividend"


@dataclass(frozen=True)
class TushareEndpointPermission:
    """Auditable permission metadata for one endpoint."""

    endpoint: str
    minimum_points: int | None
    official_document: str
    verified_on: str = PERMISSION_VERIFIED_ON
    reason: str = ""
    verified_access_ceiling: int | None = None
    permission_basis: str = "OFFICIAL_PUBLISHED_MINIMUM"

    @property
    def access_ceiling(self) -> int:
        """Highest account tier on which access was actually verified."""
        ceiling = self.verified_access_ceiling
        if ceiling is None:
            ceiling = self.minimum_points
        if ceiling is None:
            raise ValueError(f"{self.endpoint} 缺少可验证的访问上界")
        return ceiling


TUSHARE_ENDPOINT_ALLOWLIST: Mapping[str, TushareEndpointPermission] = MappingProxyType(
    {
        TushareEndpoint.STOCK_BASIC.value: TushareEndpointPermission(
            endpoint=TushareEndpoint.STOCK_BASIC.value,
            minimum_points=2000,
            official_document="https://tushare.pro/document/1?doc_id=25",
        ),
        TushareEndpoint.TRADE_CAL.value: TushareEndpointPermission(
            endpoint=TushareEndpoint.TRADE_CAL.value,
            minimum_points=2000,
            official_document="https://tushare.pro/document/2?doc_id=26",
        ),
        TushareEndpoint.DAILY.value: TushareEndpointPermission(
            endpoint=TushareEndpoint.DAILY.value,
            minimum_points=120,
            official_document="https://tushare.pro/document/1?doc_id=27",
        ),
        TushareEndpoint.ADJ_FACTOR.value: TushareEndpointPermission(
            endpoint=TushareEndpoint.ADJ_FACTOR.value,
            minimum_points=2000,
            official_document="https://tushare.pro/document/2?doc_id=28",
        ),
        TushareEndpoint.DAILY_BASIC.value: TushareEndpointPermission(
            endpoint=TushareEndpoint.DAILY_BASIC.value,
            minimum_points=2000,
            official_document="https://tushare.pro/document/2?doc_id=32",
        ),
        TushareEndpoint.STK_LIMIT.value: TushareEndpointPermission(
            endpoint=TushareEndpoint.STK_LIMIT.value,
            minimum_points=2000,
            official_document="https://tushare.pro/document/2?doc_id=183",
        ),
        TushareEndpoint.SUSPEND_D.value: TushareEndpointPermission(
            endpoint=TushareEndpoint.SUSPEND_D.value,
            minimum_points=None,
            verified_access_ceiling=PROJECT_TUSHARE_POINT_LIMIT,
            permission_basis="OWNER_PROJECT_ACCOUNT_LIVE_PROBE",
            official_document="https://tushare.pro/document/2?doc_id=214",
            verified_on="2026-08-16",
            reason=(
                "官方页未公布最低积分或单次行数上限；2026-08-16 已用项目"
                "账户实测返回 code=0。只证明当前账户能力，不证明历史完整性"
            ),
        ),
        TushareEndpoint.INDEX_DAILY.value: TushareEndpointPermission(
            endpoint=TushareEndpoint.INDEX_DAILY.value,
            minimum_points=2000,
            official_document="https://tushare.pro/document/1?doc_id=95",
            reason=(
                "官方仅提供指数点位日线；价格/全收益口径必须由研究协议另行确认，" "不得从接口名推断"
            ),
        ),
        TushareEndpoint.INDEX_WEIGHT.value: TushareEndpointPermission(
            endpoint=TushareEndpoint.INDEX_WEIGHT.value,
            minimum_points=2000,
            official_document="https://tushare.pro/document/2?doc_id=96",
        ),
        TushareEndpoint.DIVIDEND.value: TushareEndpointPermission(
            endpoint=TushareEndpoint.DIVIDEND.value,
            minimum_points=2000,
            official_document="https://tushare.pro/document/2?doc_id=103",
            reason="官方文档标明全部历史、实时更新；按证券代码逐请求保存原始响应",
        ),
    }
)

# Known endpoints that must fail with a stable explanation rather than the
# generic "not allowlisted" message.  They are deliberately not members of
# ``TushareEndpoint`` and never become dispatchable through the fetcher.
TUSHARE_ENDPOINT_DENYLIST: Mapping[str, TushareEndpointPermission] = MappingProxyType(
    {
        "stock_st": TushareEndpointPermission(
            endpoint="stock_st",
            minimum_points=3000,
            official_document="https://tushare.pro/document/2?doc_id=397",
            reason="历史 ST 列表超出项目 2100 积分上限",
        ),
    }
)

TUSHARE_ENDPOINT_PENDING_VERIFICATION: Mapping[str, str] = MappingProxyType({})


class TushareEndpointBlockedError(PermissionError):
    """Fail-closed refusal raised before a forbidden API can be resolved."""

    label = "BLOCKED"

    def __init__(self, endpoint: str, reason: str) -> None:
        self.endpoint = endpoint
        self.reason = reason
        super().__init__(f"[{self.label}] Tushare endpoint {endpoint!r}: {reason}")


def assert_tushare_endpoint_allowed(
    endpoint: TushareEndpoint | str,
) -> TushareEndpointPermission:
    """Return allowlist metadata or refuse the endpoint before network I/O."""

    name = endpoint.value if isinstance(endpoint, TushareEndpoint) else str(endpoint)
    pending_reason = TUSHARE_ENDPOINT_PENDING_VERIFICATION.get(name)
    if pending_reason is not None:
        raise TushareEndpointBlockedError(name, pending_reason)
    denied = TUSHARE_ENDPOINT_DENYLIST.get(name)
    if denied is not None:
        raise TushareEndpointBlockedError(
            name,
            f"{denied.reason}（需 {denied.minimum_points} 积分）",
        )

    permission = TUSHARE_ENDPOINT_ALLOWLIST.get(name)
    if permission is None:
        raise TushareEndpointBlockedError(name, "未列入项目 Tushare 接口白名单")
    if permission.access_ceiling > PROJECT_TUSHARE_POINT_LIMIT:
        # Defensive invariant: a bad metadata edit must not widen access.
        raise TushareEndpointBlockedError(
            name,
            f"已验证访问层级 {permission.access_ceiling} 超出项目上限 "
            f"{PROJECT_TUSHARE_POINT_LIMIT}",
        )
    return permission
