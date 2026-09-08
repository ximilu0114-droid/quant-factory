"""Read-only risk inputs from certified RAW bytes; never opens an execution scope."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.backtest.costs import CostConfig
from src.backtest.research_risk import (
    research_risk_policy_from_dict,
    risk_measurement_contract_from_dict,
    validate_research_executed_fills,
)
from src.data_access import DateWindow, DevDataSession

from .runtime import RunBlockedError


def assert_batch_risk_session(session, certificate, protocol):
    """Require the same authenticated whole snapshot, confined to protocol DEV."""
    from src.research_certification import assert_verified_research_data_certification

    assert_verified_research_data_certification(certificate)
    boundary = protocol.locked_oos_window
    if (
        not isinstance(session, DevDataSession)
        or session.window != certificate.window
        or session.context.snapshot_id != certificate.snapshot_id
        or session.context.protocol_hash != certificate.protocol_hash
        or protocol.content_hash != certificate.protocol_hash
        or not DateWindow(boundary.train_start, boundary.valid_end).contains(certificate.window)
        or session.to_manifest_dict()["manifest_hash"] != certificate.manifest_hash
    ):
        raise RunBlockedError("batch risk session differs from certified DEV scope")
    session.physical_snapshot_window()


def load_certified_risk_quotes(*, session, certificate, window: DateWindow) -> pd.DataFrame:
    """Rebuild only volume/amount with the certified Qlib float32 representation.

    Source certification has already reconciled these RAW values, their provider
    responses and the exact float32 Qlib bytes. Missing security sessions remain
    NaN; this loader neither synthesizes suspension volume nor fills history.
    """
    if not certificate.window.contains(window):
        raise RunBlockedError("batch risk quote window exceeds certificate")
    if not {"volume", "amount"} <= {name.lstrip("$") for name in certificate.fields}:
        raise RunBlockedError("batch risk requires certified volume and amount fields")
    days = pd.DatetimeIndex(
        [
            day
            for day in sorted(certificate.to_dict()["scope"]["session_cutoffs"])
            if window.start.isoformat() <= day <= window.end.isoformat()
        ]
    )
    securities = tuple(certificate.securities)
    if not len(days) or len(days) * len(securities) > 300_000:
        raise RunBlockedError("batch risk quote materialization exceeds supported session budget")
    index = pd.MultiIndex.from_product([days, securities], names=["datetime", "instrument"])
    observed = {}
    for shard in session.read_sealed_raw_parquet_table("daily"):
        frame = shard.frame
        if not {"ts_code", "trade_date", "vol", "amount"} <= set(frame.columns):
            raise RunBlockedError("certified daily risk fields missing")
        for row in frame.loc[:, ["ts_code", "trade_date", "vol", "amount"]].itertuples(
            index=False, name=None
        ):
            code, raw_day, volume, amount = row
            day = pd.Timestamp(raw_day)
            if day.tzinfo is not None or day != day.normalize():
                raise RunBlockedError("noncanonical certified risk date")
            if not pd.Timestamp(window.start) <= day <= pd.Timestamp(window.end):
                continue
            key = (day, code)
            if key not in index or key in observed:
                raise RunBlockedError("duplicate or out-of-scope certified daily risk row")
            values = []
            for value in (volume, amount):
                if (
                    isinstance(value, (bool, np.bool_))
                    or not math.isfinite(float(value))
                    or abs(float(value)) > float(np.finfo(np.float32).max)
                ):
                    raise RunBlockedError("nonfinite certified risk value")
                value = float(np.float32(value))
                if not math.isfinite(value) or value < 0:
                    raise RunBlockedError("invalid certified risk float32 value")
                values.append(value)
            observed[key] = values
    return pd.DataFrame(
        [observed.get(key, [np.nan, np.nan]) for key in index],
        index=index,
        columns=["$volume", "$amount"],
        dtype=float,
    )


def recompute_batch_item_risk(*, payload, request, certificate, quotes, stress=False):
    """Reapply the unchanged signed risk arithmetic to the complete account ledger."""
    from src.backtest.runner import hash_backtest_ledger_payload

    return validate_research_executed_fills(
        ledger_payload=payload,
        expected_ledger_hash=hash_backtest_ledger_payload(payload),
        policy=research_risk_policy_from_dict(request.risk_policy),
        cost_config=CostConfig(**dict(request.cost_config)),
        measurement_contract=risk_measurement_contract_from_dict(request.risk_measurement_contract),
        quote_df=quotes,
        market_sessions=sorted(certificate.to_dict()["scope"]["session_cutoffs"]),
        execution_participation_cap=request.cost_config["volume_participation"] if stress else None,
    ).to_dict()
