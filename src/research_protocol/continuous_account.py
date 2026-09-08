"""Signed full-account replay with close-finalized score suffixes and prefix identity."""

from __future__ import annotations

import math

from .execution_contract import execution_contract_hash
from .runtime import RunBlockedError


def replay_window(request):
    """v1 starts flat at score start; v2 explicitly binds the full account start."""
    return request.account_replay_window or request.score_window


def scored_account(ledger, request, certificate):
    """Validate the full replay before slicing; never discard prior account losses."""
    replay = replay_window(request)
    dates = [str(row["date"])[:10] for row in ledger["daily"]]
    expected = sorted(
        day
        for day in certificate.to_dict()["scope"]["session_cutoffs"]
        if replay["start"] <= day <= replay["end"]
    )
    if dates != expected or not dates:
        raise RunBlockedError(
            "batch ledger does not contain every certified replay session exactly once"
        )
    if ledger["init_cash"] != request.init_cash:
        raise RunBlockedError("batch ledger initial cash differs from approved capital")
    for row in ledger["daily"]:
        value = row["nav"]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise RunBlockedError("batch NAV must be finite and positive")
    start = request.score_window["start"]
    if start not in dates:
        raise RunBlockedError("score start is not a certified replay session")
    offset = dates.index(start)
    base = ledger["daily"][offset - 1]["nav"] if offset else request.init_cash
    return base, ledger["daily"][offset:]


def account_prefix_hash(ledger, cutoff):
    """Bind every economic record already finalized by the historical cutoff."""
    body = {"init_cash": ledger["init_cash"]}
    for name in ("daily", "holdings", "trades", "orders", "corporate_actions"):
        rows = []
        for row in ledger[name]:
            if "date" not in row:
                raise RunBlockedError("continuous account requires dated complete ledger records")
            if str(row["date"])[:10] <= cutoff:
                rows.append(row)
        body[name] = rows
    return execution_contract_hash(body)


def check_continuous_prefix(item, ledger, prior):
    """Compare all successive replay prefixes for the same immutable candidate."""
    if item.execution.account_replay_window is None or item.stage == "stress":
        return
    key = item.candidate_id
    previous = prior.get(key)
    end = replay_window(item.execution)["end"]
    if previous is not None:
        prior_end, prior_ledger = previous
        cutoff = min(prior_end, end)
        if account_prefix_hash(prior_ledger, cutoff) != account_prefix_hash(ledger, cutoff):
            raise RunBlockedError("continuous account overlapping ledger prefix differs")
        if end < prior_end:
            return
    prior[key] = (end, ledger)
