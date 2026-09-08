"""Verify explicit campaign lineage before registering an optimization family."""

from __future__ import annotations

import hashlib
import json
import re

from src.data_access import DateWindow, DevDataSession
from src.experiments import ExperimentIntegrityError, ExperimentRegistry


def optimization_universe_identity(pool, point_in_time_universe=None) -> dict[str, object]:
    """Bind an exact requested instrument set and, when present, its PIT schedule."""
    members = sorted(pool)
    if (
        not members
        or len(members) != len(set(members))
        or any(
            not isinstance(code, str) or re.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", code) is None
            for code in members
        )
    ):
        raise ExperimentIntegrityError("campaign universe requires canonical unique instruments")
    members_hash = hashlib.sha256(
        json.dumps(members, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    identity = (
        point_in_time_universe.diagnostics()
        if point_in_time_universe is not None
        else {"mode": "static_pool"}
    )
    universe_id = (
        f"index:{identity['index_code']}:{identity['schedule_hash']}"
        if point_in_time_universe is not None
        else f"static:{members_hash}"
    )
    return {
        **identity,
        "members": members,
        "members_hash": members_hash,
        "members_count": len(members),
        "universe_id": universe_id,
    }


def verify_campaign_binding(
    registry: ExperimentRegistry | None,
    revision_hash: str | None,
    *,
    data_session: DevDataSession | None,
    window: DateWindow,
    pool=None,
    point_in_time_universe=None,
):
    """A bound search cannot discard its ledger or substitute a different data scope."""
    if revision_hash is None:
        return None
    if not isinstance(registry, ExperimentRegistry):
        raise ExperimentIntegrityError("campaign requires an explicit ExperimentRegistry")
    revision = registry.campaign_revision(revision_hash)
    if not isinstance(data_session, DevDataSession):
        raise ExperimentIntegrityError("campaign requires a sealed DEV data session")
    data_session.assert_strategy_execution_allowed()
    identity = data_session.to_manifest_dict()
    physical_window = data_session.physical_snapshot_window()
    if (
        identity.get("manifest_hash") not in revision.campaign.snapshot_lineage
        or data_session.context.protocol_hash != revision.protocol_hash
        or not revision.campaign.development_window.contains(data_session.window)
        or not revision.campaign.development_window.contains(physical_window)
        or not data_session.window.contains(window)
    ):
        raise ExperimentIntegrityError(
            "campaign data lineage/protocol/development physical window mismatch"
        )
    if (
        pool is not None
        and optimization_universe_identity(pool, point_in_time_universe)["universe_id"]
        != revision.campaign.universe_id
    ):
        raise ExperimentIntegrityError("campaign universe differs from the requested instruments")
    return revision
