from __future__ import annotations

import pandas as pd
import pytest

from cli.data import PULL_TABLE_CHOICES
from src.data_access import DataAccessDenied
from src.data_layer import tushare_fetcher
from src.data_layer.tushare_policy import (
    PROJECT_TUSHARE_POINT_LIMIT,
    TUSHARE_ENDPOINT_ALLOWLIST,
    TushareEndpoint,
    TushareEndpointBlockedError,
    assert_tushare_endpoint_allowed,
)
from src.utils import tushare_client


def test_allowlist_contains_only_current_fetcher_endpoints_within_budget() -> None:
    assert set(TUSHARE_ENDPOINT_ALLOWLIST) == {
        "stock_basic",
        "trade_cal",
        "daily",
        "adj_factor",
        "daily_basic",
        "stk_limit",
        "suspend_d",
        "index_daily",
        "index_weight",
        "dividend",
    }
    for name, permission in TUSHARE_ENDPOINT_ALLOWLIST.items():
        assert permission.endpoint == name
        if permission.minimum_points is not None:
            assert 0 < permission.minimum_points <= PROJECT_TUSHARE_POINT_LIMIT
        assert 0 < permission.access_ceiling <= PROJECT_TUSHARE_POINT_LIMIT
        assert permission.official_document.startswith("https://tushare.pro/document/")
        assert permission.verified_on


def test_cli_does_not_offer_forbidden_st_table() -> None:
    assert "st_status" not in PULL_TABLE_CHOICES
    assert "stock_st" not in PULL_TABLE_CHOICES


def test_m0_never_exposes_raw_tushare_client_or_token() -> None:
    with pytest.raises(RuntimeError, match=r"\[BLOCKED\].*裸 Tushare client"):
        tushare_client.get_pro()
    with pytest.raises(RuntimeError, match=r"\[BLOCKED\].*TUSHARE_TOKEN"):
        tushare_client.get_token()


@pytest.mark.parametrize("endpoint", ["stock_st", "bak_basic", "unknown_api"])
def test_non_allowlisted_endpoints_fail_closed(endpoint: str) -> None:
    with pytest.raises(TushareEndpointBlockedError, match=r"\[BLOCKED\]"):
        assert_tushare_endpoint_allowed(endpoint)


def test_suspend_d_records_account_probe_without_claiming_official_minimum() -> None:
    permission = assert_tushare_endpoint_allowed("suspend_d")

    assert permission.minimum_points is None
    assert permission.access_ceiling == PROJECT_TUSHARE_POINT_LIMIT
    assert permission.permission_basis == "OWNER_PROJECT_ACCOUNT_LIVE_PROBE"
    assert "不证明历史完整性" in permission.reason


def test_stock_st_reports_known_permission_violation() -> None:
    with pytest.raises(
        TushareEndpointBlockedError,
        match=r"stock_st.*2100.*3000|stock_st.*3000.*2100",
    ):
        assert_tushare_endpoint_allowed("stock_st")


def test_retry_revalidates_allowlist_before_each_network_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validations: list[str] = []
    real_assert = assert_tushare_endpoint_allowed

    def recording_assert(endpoint):
        permission = real_assert(endpoint)
        validations.append(permission.endpoint)
        return permission

    class FakePro:
        def __init__(self) -> None:
            self.attempts = 0

        def daily(self, **kwargs) -> pd.DataFrame:
            self.attempts += 1
            if self.attempts < 3:
                raise ConnectionError("temporary fake failure")
            return pd.DataFrame([kwargs])

    pro = FakePro()
    monkeypatch.setattr(tushare_fetcher, "assert_tushare_endpoint_allowed", recording_assert)
    monkeypatch.setattr(tushare_fetcher.time, "sleep", lambda _seconds: None)

    result = tushare_fetcher._retry(
        pro,
        TushareEndpoint.DAILY,
        ts_code="000001.SZ",
        start_date="20240102",
        end_date="20240103",
    )

    assert pro.attempts == 3
    assert validations == ["daily", "daily", "daily"]
    assert result.iloc[0]["ts_code"] == "000001.SZ"


def test_retry_blocks_before_forbidden_method_resolution() -> None:
    class ExplosivePro:
        def __getattr__(self, name: str):
            raise AssertionError(f"must not resolve network method: {name}")

    with pytest.raises(
        TushareEndpointBlockedError,
        match=r"\[BLOCKED\].*stock_st.*3000",
    ):
        tushare_fetcher._retry(ExplosivePro(), "stock_st")


@pytest.mark.parametrize(
    "operation",
    [
        lambda: tushare_fetcher.fetch_stock_basic(),
        lambda: tushare_fetcher.fetch_trade_cal("2024-01-01", "2024-01-02"),
        lambda: tushare_fetcher.fetch_daily(["000001.SZ"], "2024-01-01", "2024-01-02"),
        lambda: tushare_fetcher.fetch_adj_factor(["000001.SZ"], "2024-01-01", "2024-01-02"),
        lambda: tushare_fetcher.fetch_daily_basic(["000001.SZ"], "2024-01-01", "2024-01-02"),
    ],
)
def test_legacy_public_ingest_is_permanently_blocked_before_network(
    monkeypatch: pytest.MonkeyPatch,
    operation,
) -> None:
    monkeypatch.setattr(
        tushare_fetcher,
        "get_pro",
        lambda: (_ for _ in ()).throw(AssertionError("network client resolved")),
    )

    with pytest.raises(DataAccessDenied, match=r"\[BLOCKED\].*永久关闭.*snapshot"):
        operation()
