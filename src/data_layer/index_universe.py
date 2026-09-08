"""Point-in-time historical index constituents from a sealed DEV snapshot."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from itertools import pairwise
from types import MappingProxyType

import numpy as np
import pandas as pd

from src.data_access import DataAccessDenied, DateWindow, DevDataSession

_A_SHARE_CODE_RE = re.compile(r"^[0-9]{6}\.(SH|SZ|BJ)$")
_INDEX_CODE_RE = re.compile(r"^[A-Z0-9]{3,16}\.[A-Z0-9]{2,8}$")
_INDEX_WEIGHT_COLUMNS = ("index_code", "con_code", "trade_date", "weight")
# Tushare index_weight is a percentage field delivered to four decimal places.
# If N independently rounded members form a complete index, the largest possible
# sum error is N * half of one 0.0001-percentage-point unit.  Keeping the formula
# explicit avoids a hidden, fixed tolerance that becomes too loose for small
# indices or too strict for broad ones.
_SOURCE_WEIGHT_QUANTUM = Decimal("0.0001")
_TARGET_WEIGHT_SUM = Decimal(100)


class IndexUniverseError(DataAccessDenied):
    """Historical index membership is absent, invalid, or not yet effective."""


@dataclass(frozen=True, slots=True)
class IndexConstituentSnapshot:
    """One effective-date constituent set and its provider weights."""

    effective_date: pd.Timestamp
    weights: Mapping[str, float]

    def __post_init__(self) -> None:
        effective_date = _normalize_day(self.effective_date, "effective_date")
        normalized = {str(code): float(weight) for code, weight in self.weights.items()}
        if not normalized:
            raise IndexUniverseError("指数成分快照不得为空")
        if any(_A_SHARE_CODE_RE.fullmatch(code) is None for code in normalized):
            raise IndexUniverseError("指数成分快照含非规范 A 股代码")
        values = np.asarray(list(normalized.values()), dtype="float64")
        if not np.isfinite(values).all() or (values <= 0).any() or (values > 100).any():
            raise IndexUniverseError("指数成分权重必须是 (0, 100] 内的有限数")
        _assert_complete_weight_sum(normalized.values(), label=str(effective_date.date()))
        object.__setattr__(self, "effective_date", effective_date)
        object.__setattr__(
            self,
            "weights",
            MappingProxyType(dict(sorted(normalized.items()))),
        )

    @property
    def members(self) -> frozenset[str]:
        return frozenset(self.weights)

    @property
    def weight_sum(self) -> float:
        return float(sum(self.weights.values()))


@dataclass(frozen=True, slots=True)
class PointInTimeIndexUniverse:
    """Effective-dated index membership with no future-date fallback."""

    index_code: str
    snapshots: tuple[IndexConstituentSnapshot, ...]
    authorized_window: DateWindow | None = None

    def __post_init__(self) -> None:
        index_code = str(self.index_code).strip().upper()
        if _INDEX_CODE_RE.fullmatch(index_code) is None:
            raise IndexUniverseError(f"非规范指数代码: {self.index_code!r}")
        snapshots = tuple(self.snapshots)
        if not snapshots:
            raise IndexUniverseError(f"快照中没有 {index_code} 的历史成分")
        if any(not isinstance(item, IndexConstituentSnapshot) for item in snapshots):
            raise TypeError("snapshots 必须是 IndexConstituentSnapshot 序列")
        dates = [item.effective_date for item in snapshots]
        if dates != sorted(set(dates)):
            raise IndexUniverseError("指数成分生效日必须严格递增且无重复")
        observed_months = sorted({_month_ordinal(item.effective_date) for item in snapshots})
        if any(current - previous > 1 for previous, current in pairwise(observed_months)):
            raise IndexUniverseError("指数成分日程缺少连续月度快照")
        window = self.authorized_window
        if window is not None:
            if not isinstance(window, DateWindow):
                raise TypeError("authorized_window 必须是 DateWindow")
            if snapshots[-1].effective_date.date() > window.end:
                raise IndexUniverseError("指数成分日程越出 data session 授权窗口")
        object.__setattr__(self, "index_code", index_code)
        object.__setattr__(self, "snapshots", snapshots)

    @property
    def first_effective_date(self) -> pd.Timestamp:
        return self.snapshots[0].effective_date

    @property
    def last_effective_date(self) -> pd.Timestamp:
        return self.snapshots[-1].effective_date

    @property
    def all_members(self) -> frozenset[str]:
        return frozenset(code for item in self.snapshots for code in item.members)

    @property
    def schedule_hash(self) -> str:
        """Hash the effective-date schedule, not just its survivorship-prone union."""
        payload = [
            {
                "effective_date": item.effective_date.date().isoformat(),
                "weights": dict(item.weights),
            }
            for item in self.snapshots
        ]
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @property
    def research_ready(self) -> bool:
        """Historical provider rows do not prove when each schedule was public."""
        return False

    @property
    def research_blockers(self) -> tuple[str, ...]:
        return (
            "index_weight_historical_available_at_unverified",
            "index_weight_provider_completeness_unverified",
        )

    def diagnostics(self) -> dict[str, object]:
        """Return replay identity plus the unresolved historical-availability caveat."""
        return {
            "mode": "point_in_time_index_weight",
            "index_code": self.index_code,
            "schedule_hash": self.schedule_hash,
            "snapshot_count": len(self.snapshots),
            "first_effective_date": self.first_effective_date.date().isoformat(),
            "last_effective_date": self.last_effective_date.date().isoformat(),
            "union_size": len(self.all_members),
            "selection_rule": "latest index_weight.trade_date <= decision date",
            "effective_date_source": "index_weight.trade_date",
            "historical_availability": "UNVERIFIED",
            "monthly_freshness_rule": (
                "latest snapshot must be in the requested calendar month or its predecessor"
            ),
            "weight_completeness_rule": (
                "sum=100 within N*0.00005 percentage points " "(four-decimal source rounding bound)"
            ),
            "research_ready": self.research_ready,
            "research_blockers": list(self.research_blockers),
            "authorized_window": (
                self.authorized_window.to_dict() if self.authorized_window is not None else None
            ),
        }

    def assert_research_ready(self) -> None:
        raise IndexUniverseError(
            "历史指数成分仍为 DEMO/UNVERIFIED: " + ", ".join(self.research_blockers)
        )

    def snapshot_on(self, day: str | pd.Timestamp) -> IndexConstituentSnapshot:
        """Return the latest constituent snapshot effective on or before ``day``."""
        requested = _normalize_day(day, "day")
        if self.authorized_window is not None and not (
            self.authorized_window.start <= requested.date() <= self.authorized_window.end
        ):
            raise IndexUniverseError("指数成分查询越出 data session 授权窗口")
        eligible = [item for item in self.snapshots if item.effective_date <= requested]
        if not eligible:
            raise IndexUniverseError(
                f"{self.index_code} 在 {requested.date()} 之前没有已生效成分快照"
            )
        selected = eligible[-1]
        if _month_ordinal(requested) - _month_ordinal(selected.effective_date) > 1:
            raise IndexUniverseError(
                f"{self.index_code} 在 {requested.date()} 的月度成分快照已过期"
                f"（最新 {selected.effective_date.date()}）"
            )
        return selected

    def members_on(self, day: str | pd.Timestamp) -> frozenset[str]:
        return self.snapshot_on(day).members

    def members_between(
        self,
        start: str | pd.Timestamp,
        end: str | pd.Timestamp,
    ) -> frozenset[str]:
        """Return every member that can be effective in the inclusive window."""
        start_day = _normalize_day(start, "start")
        end_day = _normalize_day(end, "end")
        if start_day > end_day:
            raise IndexUniverseError("start 不得晚于 end")
        seed = self.snapshot_on(start_day)
        # Validate the other boundary as well; otherwise a one-month seed could
        # be silently forward-filled through an arbitrarily long requested run.
        self.snapshot_on(end_day)
        selected = [
            item for item in self.snapshots if seed.effective_date <= item.effective_date <= end_day
        ]
        return frozenset(code for item in selected for code in item.members)


def load_point_in_time_index_universe(
    data_session: DevDataSession,
    index_code: str,
) -> PointInTimeIndexUniverse:
    """Load and validate all authorized ``index_weight`` response shards."""
    if not isinstance(data_session, DevDataSession):
        raise IndexUniverseError("加载历史指数成分需要 DEV data session")
    if (
        data_session.raw_permit.snapshot_manifest_hash is None
        or data_session.qlib_permit.snapshot_manifest_hash is None
    ):
        raise IndexUniverseError("历史指数成分只允许从 sealed DEV snapshot 读取")
    normalized_index = str(index_code).strip().upper()
    if _INDEX_CODE_RE.fullmatch(normalized_index) is None:
        raise IndexUniverseError(f"非规范指数代码: {index_code!r}")

    try:
        shards = data_session.read_sealed_raw_parquet_table("index_weight")
    except DataAccessDenied as exc:
        raise IndexUniverseError(exc.reason) from exc
    if not shards:
        raise IndexUniverseError("所选 DEV snapshot 不含 index_weight 数据")
    frames: list[pd.DataFrame] = []
    for shard in shards:
        frame = shard.frame.copy(deep=True)
        if tuple(frame.columns) != _INDEX_WEIGHT_COLUMNS:
            raise IndexUniverseError(
                "index_weight schema 必须精确为 " f"{list(_INDEX_WEIGHT_COLUMNS)}"
            )
        frames.append(frame)

    populated_frames = [frame for frame in frames if not frame.empty]
    if not populated_frames:
        raise IndexUniverseError("所选 DEV snapshot 的 index_weight 响应全部为空")
    combined = pd.concat(populated_frames, ignore_index=True)
    indices = combined["index_code"].astype("string").str.strip().str.upper()
    constituents = combined["con_code"].astype("string").str.strip().str.upper()
    if indices.isna().any() or any(_INDEX_CODE_RE.fullmatch(code) is None for code in indices):
        raise IndexUniverseError("index_weight 含非规范 index_code")
    if constituents.isna().any() or any(
        _A_SHARE_CODE_RE.fullmatch(code) is None for code in constituents
    ):
        raise IndexUniverseError("index_weight 含非规范 con_code")
    date_text = combined["trade_date"].astype("string").str.strip()
    parsed_dates = pd.to_datetime(date_text, format="%Y%m%d", errors="coerce")
    if parsed_dates.isna().any():
        raise IndexUniverseError("index_weight.trade_date 必须是 YYYYMMDD")
    weights = pd.to_numeric(combined["weight"], errors="coerce")
    values = weights.to_numpy(dtype="float64")
    if not np.isfinite(values).all() or (weights <= 0).any() or (weights > 100).any():
        raise IndexUniverseError("index_weight.weight 必须是 (0, 100] 内的有限数")

    normalized = pd.DataFrame(
        {
            "index_code": indices,
            "con_code": constituents,
            "trade_date": parsed_dates.dt.normalize(),
            "weight": weights.astype("float64"),
        }
    )
    duplicate = normalized.duplicated(["index_code", "con_code", "trade_date"], keep=False)
    if duplicate.any():
        raise IndexUniverseError("index_weight 含跨 shard 重复主键")
    _validate_monthly_request_coverage(shards)
    selected = normalized.loc[normalized["index_code"].eq(normalized_index)]
    if selected.empty:
        raise IndexUniverseError(f"所选 DEV snapshot 不含 {normalized_index} 的成分")

    # Shards may span the entire DEV snapshot while this session is narrowed to
    # a training fold. Expose only membership usable inside that fold, retaining
    # the latest prior snapshot solely to seed its first effective membership.
    window = data_session.window
    eligible_dates = selected["trade_date"].le(pd.Timestamp(window.start))
    first_date = (
        selected.loc[eligible_dates, "trade_date"].max()
        if eligible_dates.any()
        else pd.Timestamp(window.start)
    )
    selected = selected.loc[selected["trade_date"].between(first_date, pd.Timestamp(window.end))]

    snapshots = tuple(
        IndexConstituentSnapshot(
            effective_date=trade_date,
            weights=dict(zip(group["con_code"], group["weight"], strict=True)),
        )
        for trade_date, group in selected.groupby("trade_date", sort=True)
    )
    return PointInTimeIndexUniverse(
        index_code=normalized_index,
        snapshots=snapshots,
        authorized_window=window,
    )


def _validate_monthly_request_coverage(shards: tuple[object, ...]) -> None:
    """Prove that manifest requests form contiguous monthly index coverage."""
    by_index: dict[str, list[tuple[pd.Timestamp, pd.Timestamp, bool, str]]] = {}
    for shard in shards:
        relative_path = str(getattr(shard, "relative_path", "<unknown>"))
        request = getattr(shard, "request", None)
        frame = getattr(shard, "frame", None)
        if not isinstance(request, Mapping) or not isinstance(frame, pd.DataFrame):
            raise IndexUniverseError("index_weight shard 缺少 sealed request/frame 身份")
        if request.get("endpoint") != "index_weight":
            raise IndexUniverseError("index_weight shard 的 request endpoint 不一致")
        params = request.get("params")
        if not isinstance(params, Mapping):
            raise IndexUniverseError("index_weight shard 缺少 request.params")
        index_code = str(params.get("index_code", "")).strip().upper()
        if _INDEX_CODE_RE.fullmatch(index_code) is None:
            raise IndexUniverseError("index_weight request 含非规范 index_code")
        start = _parse_compact_day(params.get("start_date"), "index_weight request.start_date")
        end = _parse_compact_day(params.get("end_date"), "index_weight request.end_date")
        if start > end or start.year != end.year or start.month != end.month or start.day != 1:
            raise IndexUniverseError("index_weight request 必须是从月初开始的单月窗口")

        if not frame.empty:
            indices = frame["index_code"].astype("string").str.strip().str.upper()
            if indices.isna().any() or not indices.eq(index_code).all():
                raise IndexUniverseError(
                    f"index_weight shard 内容与 request.index_code 不一致: {relative_path}"
                )
            dates = pd.to_datetime(
                frame["trade_date"].astype("string").str.strip(),
                format="%Y%m%d",
                errors="coerce",
            )
            if (
                dates.isna().any()
                or dates.min().normalize() < start
                or dates.max().normalize() > end
            ):
                raise IndexUniverseError(
                    f"index_weight shard 内容越出 request 窗口: {relative_path}"
                )
        by_index.setdefault(index_code, []).append((start, end, frame.empty, relative_path))

    for index_code, windows in by_index.items():
        ordered = sorted(windows, key=lambda item: (item[0], item[1], item[3]))
        starts = [item[0] for item in ordered]
        if len(starts) != len(set(starts)):
            raise IndexUniverseError(f"{index_code} 含重复月度 index_weight request")
        for position, (start, end, empty, relative_path) in enumerate(ordered):
            month_end = start + pd.offsets.MonthEnd(0)
            is_complete_month = end == month_end
            if is_complete_month and empty:
                raise IndexUniverseError(
                    f"{index_code} 完整月 {start.strftime('%Y-%m')} 的 index_weight 为空"
                    f"（{relative_path}）"
                )
            if position < len(ordered) - 1 and not is_complete_month:
                raise IndexUniverseError(f"{index_code} 非最后月度 request 覆盖不完整")
            if position:
                previous_start, previous_end, _previous_empty, _previous_path = ordered[
                    position - 1
                ]
                expected = previous_start + pd.offsets.MonthBegin(1)
                if start != expected or previous_end != previous_start + pd.offsets.MonthEnd(0):
                    raise IndexUniverseError(f"{index_code} index_weight request 月度覆盖不连续")


def _assert_complete_weight_sum(weights, *, label: str) -> None:
    complete, total, tolerance = index_weight_sum_proof(weights)
    if not complete:
        raise IndexUniverseError(
            f"指数成分快照 {label} 权重合计 {total} 无法证明完整；"
            f"允许的四位小数舍入边界为 ±{tolerance}"
        )


def index_weight_sum_proof(weights) -> tuple[bool, Decimal, Decimal]:
    """Return completeness, exact sum, and the four-decimal rounding bound."""
    values = tuple(weights)
    try:
        total = sum((Decimal(str(value)) for value in values), start=Decimal(0))
    except InvalidOperation as exc:
        raise ValueError("指数成分权重无法精确求和") from exc
    tolerance = _SOURCE_WEIGHT_QUANTUM * Decimal(len(values)) / Decimal(2)
    difference = abs(total - _TARGET_WEIGHT_SUM)
    return difference <= tolerance, total, tolerance


def _parse_compact_day(value: object, label: str) -> pd.Timestamp:
    text = str(value).strip()
    if len(text) != 8 or not text.isdigit():
        raise IndexUniverseError(f"{label} 必须是 YYYYMMDD")
    parsed = pd.to_datetime(text, format="%Y%m%d", errors="coerce")
    if pd.isna(parsed):
        raise IndexUniverseError(f"{label} 必须是 YYYYMMDD")
    return pd.Timestamp(parsed).normalize()


def _month_ordinal(value: pd.Timestamp) -> int:
    day = pd.Timestamp(value)
    return day.year * 12 + day.month


def _normalize_day(value: object, label: str) -> pd.Timestamp:
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise IndexUniverseError(f"{label} 不是有效日期") from exc
    if pd.isna(result):
        raise IndexUniverseError(f"{label} 不是有效日期")
    if result.tzinfo is not None:
        result = result.tz_convert("Asia/Shanghai").tz_localize(None)
    return result.normalize()
