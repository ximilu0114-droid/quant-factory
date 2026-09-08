"""A data certificate must not silently authorize existing strategy execution paths."""

from __future__ import annotations

import pytest

from src.backtest.file_exchange import FileFeatureExchange
from src.backtest.quote_provider import FileQuoteProvider
from src.data_access import DataAccessDenied, DevDataSession
from src.data_access.session import open_sealed_dev_session
from src.research_protocol import authorize_research_run
from src.web.services._data_access import require_dev_data_session
from tests.test_research_authorization import _inputs


@pytest.mark.parametrize("entry", ["exchange", "provider", "provider_reuse", "web"])
def test_data_only_grant_cannot_reach_strategy_market_io(tmp_path, monkeypatch, entry):
    # Real owner signature and sealed store; only source-fact verification is
    # substituted by the explicitly documented authorization test fixture.
    kwargs, store, _ = _inputs(tmp_path, monkeypatch)
    session = open_sealed_dev_session(
        authorize_research_run(**kwargs),
        snapshot_store=store,
        snapshot_id=kwargs["certificate"].snapshot_id,
        start="2026-08-01",
        end="2026-08-03",
        actor="pytest-owner",
    )
    calls = []

    def forbidden_market_io(*args, **kwargs):
        calls.append("market_io")
        raise AssertionError("data-only permission reached strategy market I/O")

    monkeypatch.setattr(DevDataSession, "raw_root", forbidden_market_io)
    monkeypatch.setattr(DevDataSession, "qlib_root", forbidden_market_io)
    with pytest.raises(DataAccessDenied, match="DEV_DATA_ONLY|策略执行"):
        if entry == "web":
            require_dev_data_session(session, operation="generate")
        elif entry == "provider_reuse":
            provider = object.__new__(FileQuoteProvider)
            provider.data_session = session
            provider.build_quote_df()
        else:
            constructor = FileFeatureExchange if entry == "exchange" else FileQuoteProvider
            constructor(
                codes=["000001.SZ"],
                start_time="2026-08-01",
                end_time="2026-08-03",
                data_session=session,
            )
    assert calls == []
