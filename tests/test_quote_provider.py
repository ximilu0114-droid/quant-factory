from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.backtest.quote_provider as quote_provider_module
from src.backtest.quote_provider import FileQuoteProvider


CALENDAR = pd.DatetimeIndex(
    ["2024-01-02", "2024-01-03", "2024-01-04"]
)


class FakeCalendarStorage:
    def __init__(self, **_kwargs) -> None:
        self.data = CALENDAR


def make_feature_storage(
    values: dict[tuple[str, str], list[float]],
):
    class FakeFeatureStorage:
        def __init__(self, instrument: str, field: str, **_kwargs) -> None:
            self.instrument = instrument
            self.field = field

        @property
        def data(self) -> pd.Series:
            data = values.get((self.instrument, self.field))
            if data is None:
                raise FileNotFoundError(self.field)
            return pd.Series(data, index=pd.RangeIndex(len(data)), dtype="float64")

    return FakeFeatureStorage


def build_provider(
    codes: list[str],
    values: dict[tuple[str, str], list[float]],
) -> FileQuoteProvider:
    provider = object.__new__(FileQuoteProvider)
    provider.codes = codes
    provider.start_time = CALENDAR[0]
    provider.end_time = CALENDAR[-1]
    provider._FileCalendarStorage = FakeCalendarStorage
    provider._FileFeatureStorage = make_feature_storage(values)
    return provider


def base_values(code: str) -> dict[tuple[str, str], list[float]]:
    prices = [10.0, 10.0, 9.0]
    result = {
        (code, field): prices
        for field in ("open", "high", "low", "close", "pre_close")
    }
    result[(code, "volume")] = [1000.0, 1200.0, 1500.0]
    result[(code, "amount")] = [10000.0, 12000.0, 13500.0]
    result[(code, "factor")] = [1.0, 1.0, 1.1]
    result[(code, "turnover_rate")] = [1.0, 1.0, 1.0]
    result[(code, "pe")] = [10.0, 10.0, 10.0]
    result[(code, "pb")] = [2.0, 2.0, 2.0]
    return result


def test_active_factor_gap_is_not_hidden_by_forward_fill() -> None:
    values = base_values("AAA")
    values[("AAA", "factor")] = [1.0, np.nan, 1.1]
    quote = build_provider(["AAA"], values).build_quote_df()

    middle = quote.loc[(CALENDAR[1], "AAA")]
    assert bool(middle["factor_source_available"])
    assert not bool(middle["factor_observed"])
    assert pd.isna(middle["$factor"])


def test_missing_requested_instrument_cannot_silently_shrink_pool() -> None:
    provider = build_provider(["AAA", "MISSING"], base_values("AAA"))

    with pytest.raises(
        ValueError,
        match="MISSING.*缺文件 open/close/volume.*无有效 open\\+close",
    ):
        provider.build_quote_df()


def test_warmup_only_quotes_do_not_satisfy_run_period_coverage() -> None:
    values = base_values("AAA")
    for field in ("open", "high", "low", "close", "pre_close", "volume"):
        values[("AAA", field)] = [10.0, np.nan, np.nan]
    provider = build_provider(["AAA"], values)
    provider.coverage_start_time = CALENDAR[1]

    with pytest.raises(
        ValueError,
        match="回测区间.*AAA.*无有效 open\\+close",
    ):
        provider.build_quote_df()


def test_delayed_build_reactivates_the_providers_own_data_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    activations: list[str] = []
    provider_a = build_provider(["AAA"], base_values("AAA"))
    provider_b = build_provider(["BBB"], base_values("BBB"))
    provider_a.provider_uri = tmp_path / "provider-a"
    provider_b.provider_uri = tmp_path / "provider-b"
    monkeypatch.setattr(
        quote_provider_module,
        "init_qlib",
        lambda provider_uri, region: activations.append(str(provider_uri)),
    )

    # 模拟先构造 A、再构造 B，最后才读取 A。build 必须切回 A。
    quote_provider_module.init_qlib(provider_b.provider_uri, "cn")
    provider_a.build_quote_df()

    assert activations == [
        str(provider_b.provider_uri),
        str(provider_a.provider_uri),
    ]


def test_open_without_close_is_not_treated_as_a_harmless_suspension() -> None:
    values = base_values("AAA")
    values[("AAA", "close")] = [10.0, np.nan, 9.0]
    provider = build_provider(["AAA"], values)

    with pytest.raises(ValueError, match="1 行有 open 无 close"):
        provider.build_quote_df()
