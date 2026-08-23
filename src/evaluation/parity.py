"""Strict daily-account comparison against an independent backtest platform."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.evidence import (
    read_verified_evidence_artifact,
    verify_evidence_bundle,
)


class ParityComparisonError(RuntimeError):
    """The two runs are not structurally comparable or an input is unsafe."""


_REQUIRED_REFERENCE_FIELDS = ("date", "nav", "cash")
_OPTIONAL_REFERENCE_SCHEMAS = (
    (),
    ("position_value",),
    ("position_value", "receivables", "other_assets", "liabilities"),
)


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _external_file_bytes(path: str | Path) -> tuple[bytes, str]:
    candidate = Path(path).expanduser().absolute()
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(candidate, flags)
    except OSError as exc:
        raise ParityComparisonError("独立平台 CSV 无法安全打开") from exc
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ParityComparisonError("独立平台 CSV 必须是单链接普通文件")
        chunks: list[bytes] = []
        while chunk := os.read(fd, 1024 * 1024):
            chunks.append(chunk)
        after = os.fstat(fd)
        if (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ParityComparisonError("独立平台 CSV 读取期间发生变化")
        payload = b"".join(chunks)
        if len(payload) != after.st_size:
            raise ParityComparisonError("独立平台 CSV 大小校验失败")
        return payload, hashlib.sha256(payload).hexdigest()
    finally:
        os.close(fd)


def _finite_nonnegative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ParityComparisonError(f"{name} 必须是显式有限非负数")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ParityComparisonError(f"{name} 必须是显式有限非负数")
    return result


def _daily_frame(frame: pd.DataFrame, *, source: str) -> pd.DataFrame:
    if source == "reference":
        columns = tuple(frame.columns)
        valid_schemas = {
            (*_REQUIRED_REFERENCE_FIELDS, *optional) for optional in _OPTIONAL_REFERENCE_SCHEMAS
        }
        if columns not in valid_schemas:
            raise ParityComparisonError(
                "独立平台 CSV 字段必须精确为 date,nav,cash，"
                "date,nav,cash,position_value，或加上 "
                "receivables,other_assets,liabilities 的完整账户路径"
            )
        dates = pd.to_datetime(frame.pop("date"), format="%Y-%m-%d", errors="raise")
        frame.index = pd.DatetimeIndex(dates)
    else:
        missing = {"nav", "cash"} - set(frame.columns)
        if missing:
            raise ParityComparisonError(f"本地 daily.parquet 缺少字段: {sorted(missing)}")
        selected = ["nav", "cash"]
        for field in ("position_value", "other_assets", "liabilities"):
            if field in frame.columns:
                selected.append(field)
        if "corporate_action_receivable" in frame.columns:
            frame = frame.rename(columns={"corporate_action_receivable": "receivables"})
            selected.append("receivables")
        frame = frame[selected].copy()
        frame.index = pd.to_datetime(frame.index, errors="raise")
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ParityComparisonError(f"{source} 日期必须严格递增且唯一")
    for column in frame.columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ParityComparisonError(f"{source}.{column} 含非有限值")
        if column == "nav":
            if (values <= 0).any():
                raise ParityComparisonError(f"{source}.nav 必须为正")
        elif (values < 0).any():
            raise ParityComparisonError(f"{source}.{column} 必须为非负")
        frame[column] = values.astype(float)
    return frame


def _first_divergence_diagnostic(
    *,
    local: pd.DataFrame,
    reference: pd.DataFrame,
    mismatches: list[dict[str, object]],
) -> dict[str, object] | None:
    """Classify the first mismatch without pretending to know its root cause."""
    if not mismatches:
        return None
    first_date = min(pd.Timestamp(item["date"]) for item in mismatches)
    local_row = local.loc[first_date]
    reference_row = reference.loc[first_date]
    cash_delta = float(local_row["cash"] - reference_row["cash"])
    nav_delta = float(local_row["nav"] - reference_row["nav"])
    diagnostic: dict[str, object] = {
        "date": first_date.strftime("%Y-%m-%d"),
        "local_minus_reference_cash": cash_delta,
        "local_minus_reference_nav": nav_delta,
        "classification": "UNRESOLVED_ACCOUNT_DIFFERENCE",
    }
    if "position_value" in reference.columns and "position_value" in local.columns:
        position_delta = float(local_row["position_value"] - reference_row["position_value"])
        diagnostic["local_minus_reference_position_value"] = position_delta
        scale = max(abs(cash_delta), abs(nav_delta), abs(position_delta), 1.0)
        rounding = 16.0 * math.ulp(scale)
        residual = nav_delta - cash_delta - position_delta
        diagnostic["unexplained_nav_residual"] = residual
        if abs(cash_delta) > rounding and abs(position_delta) <= rounding:
            diagnostic["classification"] = "CASH_OR_COST_PATH_DIVERGENCE"
        elif abs(position_delta) > rounding and abs(cash_delta) <= rounding:
            diagnostic["classification"] = "HOLDING_OR_MARK_PATH_DIVERGENCE"
        elif abs(cash_delta) > rounding and abs(position_delta) > rounding:
            diagnostic["classification"] = "TRADE_OR_CORPORATE_ACTION_PATH_DIVERGENCE"
        elif abs(residual) > rounding:
            diagnostic["classification"] = "OTHER_ASSET_OR_LIABILITY_DIVERGENCE"
    full_account_fields = {"position_value", "receivables", "other_assets", "liabilities"}
    if full_account_fields.issubset(reference.columns) and full_account_fields.issubset(
        local.columns
    ):
        component_deltas = {
            field: float(local_row[field] - reference_row[field])
            for field in sorted(full_account_fields)
        }
        diagnostic["component_deltas"] = component_deltas
        diagnostic["full_account_residual"] = nav_delta - math.fsum(
            (
                cash_delta,
                component_deltas["position_value"],
                component_deltas["receivables"],
                component_deltas["other_assets"],
                -component_deltas["liabilities"],
            )
        )
    return diagnostic


def compare_daily_account_parity(
    evidence_root: str | Path,
    reference_csv: str | Path,
    *,
    absolute_tolerance: float,
    relative_tolerance: float,
) -> dict[str, object]:
    """Compare exact calendars and daily NAV/cash with caller-owned tolerances."""
    absolute = _finite_nonnegative(absolute_tolerance, "absolute_tolerance")
    relative = _finite_nonnegative(relative_tolerance, "relative_tolerance")
    bundle = verify_evidence_bundle(Path(evidence_root))
    local_payload = read_verified_evidence_artifact(bundle, "daily.parquet")
    reference_payload, reference_hash = _external_file_bytes(reference_csv)
    try:
        local = _daily_frame(pd.read_parquet(io.BytesIO(local_payload)), source="local")
        reference = _daily_frame(
            pd.read_csv(io.BytesIO(reference_payload)),
            source="reference",
        )
    except ParityComparisonError:
        raise
    except Exception as exc:
        raise ParityComparisonError("无法解析本地或独立平台日账") from exc
    if not local.index.equals(reference.index):
        local_only = local.index.difference(reference.index)
        reference_only = reference.index.difference(local.index)
        raise ParityComparisonError(
            "交易日历不一致: " f"local_only={len(local_only)}, reference_only={len(reference_only)}"
        )

    mismatches: list[dict[str, object]] = []
    field_summary: dict[str, dict[str, object]] = {}
    compared_fields = ["nav", "cash"]
    for field in ("position_value", "receivables", "other_assets", "liabilities"):
        if field in reference.columns:
            if field not in local.columns:
                raise ParityComparisonError(f"本地 daily.parquet 缺少 {field}")
            compared_fields.append(field)
    for field in compared_fields:
        local_values = local[field].to_numpy(dtype=float)
        reference_values = reference[field].to_numpy(dtype=float)
        absolute_error = np.abs(local_values - reference_values)
        allowed = absolute + relative * np.abs(reference_values)
        failed = absolute_error > allowed
        nonzero = np.abs(reference_values) > 0
        relative_error = np.full(len(reference_values), np.nan, dtype=float)
        relative_error[nonzero] = absolute_error[nonzero] / np.abs(reference_values[nonzero])
        field_summary[field] = {
            "mismatch_count": int(failed.sum()),
            "max_absolute_error": float(absolute_error.max(initial=0.0)),
            "max_relative_error": (
                float(np.nanmax(relative_error)) if np.isfinite(relative_error).any() else None
            ),
        }
        for position in np.flatnonzero(failed):
            mismatches.append(
                {
                    "date": local.index[position].strftime("%Y-%m-%d"),
                    "field": field,
                    "local": float(local_values[position]),
                    "reference": float(reference_values[position]),
                    "absolute_error": float(absolute_error[position]),
                    "allowed_error": float(allowed[position]),
                }
            )

    payload: dict[str, object] = {
        "schema_version": "quantfactory.daily-parity.v2",
        "status": "MATCH" if not mismatches else "MISMATCH",
        "evidence_manifest_hash": bundle.manifest_hash,
        "evidence_replay_hash": bundle.replay_hash,
        "reference_content_hash": reference_hash,
        "absolute_tolerance": absolute,
        "relative_tolerance": relative,
        "session_count": len(local),
        "start": local.index[0].strftime("%Y-%m-%d") if len(local) else None,
        "end": local.index[-1].strftime("%Y-%m-%d") if len(local) else None,
        "fields": field_summary,
        "first_mismatches": mismatches[:20],
        "first_divergence": _first_divergence_diagnostic(
            local=local,
            reference=reference,
            mismatches=mismatches,
        ),
        "total_mismatch_count": len(mismatches),
    }
    payload["comparison_hash"] = _canonical_hash(payload)
    return payload
