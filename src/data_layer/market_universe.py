"""Historical A-share membership from sealed listing and delisting records."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date

import pandas as pd

from src.data_access import DataAccessDenied, DateWindow, DevDataSession
from src.data_layer.data_quality import _load_lifecycle


def is_a_share(code: str) -> bool:
    """Exclude B shares, funds and indices; include Shanghai, Shenzhen and Beijing."""
    return bool(re.fullmatch(r"(?:6\d{5}\.SH|[03]\d{5}\.SZ|[489]\d{5}\.BJ)", code))


@dataclass(frozen=True, slots=True)
class MarketMembership:
    effective_date: pd.Timestamp
    members: frozenset[str]


@dataclass(frozen=True, slots=True)
class PointInTimeMarketUniverse:
    """Membership uses lifecycle dates, never today's surviving-stock list."""

    lifecycles: tuple[tuple[str, date, date | None], ...]
    authorized_window: DateWindow

    def __post_init__(self):
        codes = [row[0] for row in self.lifecycles]
        if not codes or len(codes) != len(set(codes)):
            raise DataAccessDenied("全市场生命周期为空或重复")
        if any(
            not is_a_share(code) or (delisted is not None and delisted < listed)
            for code, listed, delisted in self.lifecycles
        ):
            raise DataAccessDenied("全市场生命周期无效")

    def snapshot_on(self, day) -> MarketMembership:
        timestamp = pd.Timestamp(day).normalize()
        requested = timestamp.date()
        if not self.authorized_window.start <= requested <= self.authorized_window.end:
            raise DataAccessDenied("股票池查询越出授权日期")
        return MarketMembership(
            timestamp,
            frozenset(
                code
                for code, listed, delisted in self.lifecycles
                if listed <= requested and (delisted is None or requested < delisted)
            ),
        )

    def members_on(self, day) -> frozenset[str]:
        return self.snapshot_on(day).members

    def members_between(self, start, end) -> frozenset[str]:
        window = DateWindow(str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date()))
        if not self.authorized_window.contains(window):
            raise DataAccessDenied("股票池区间越出授权日期")
        return frozenset(
            code
            for code, listed, delisted in self.lifecycles
            if listed <= window.end and (delisted is None or delisted > window.start)
        )

    @property
    def research_blockers(self) -> tuple[str, ...]:
        return ("stock_basic_historical_available_at_unverified",)

    def diagnostics(self) -> dict:
        payload = [[code, str(listed), str(delisted)] for code, listed, delisted in self.lifecycles]
        return {
            "mode": "point_in_time_all_a_share",
            "union_size": len(
                self.members_between(self.authorized_window.start, self.authorized_window.end)
            ),
            "schedule_hash": hashlib.sha256(
                json.dumps(payload, sort_keys=True).encode()
            ).hexdigest(),
            "selection_rule": "list_date <= decision_date < delist_date; all listing statuses",
            "research_ready": False,
            "research_blockers": list(self.research_blockers),
            "authorized_window": self.authorized_window.to_dict(),
        }


def load_point_in_time_market_universe(session: DevDataSession) -> PointInTimeMarketUniverse:
    """Require sealed lifecycle responses for active and no-longer-listed securities."""
    if not isinstance(session, DevDataSession) or session.raw_permit.snapshot_manifest_hash is None:
        raise DataAccessDenied("全市场需要已校验的数据快照")
    shards = session.read_sealed_raw_parquet_table("stock_basic")
    statuses = [shard.request["params"].get("list_status") for shard in shards]
    if sorted(statuses) != ["D", "G", "L", "P"] or any(
        shard.source != "tushare.stock_basic" or shard.request.get("endpoint") != "stock_basic"
        for shard in shards
    ):
        raise DataAccessDenied("全市场缺少完整上市、退市及暂停上市来源")
    codes = tuple(
        sorted(
            {str(code) for shard in shards for code in shard.frame.ts_code if is_a_share(str(code))}
        )
    )
    lifecycle, anomalies = _load_lifecycle(shards, requested_codes=codes)
    if anomalies or any(
        listed is None or (status == "D" and delisted is None)
        for listed, delisted, status in lifecycle.values()
    ):
        raise DataAccessDenied("全市场上市/退市日期缺失或冲突，不能忽略相关股票")
    return PointInTimeMarketUniverse(
        tuple(
            (code, listed, delisted) for code, (listed, delisted, _) in sorted(lifecycle.items())
        ),
        session.window,
    )
