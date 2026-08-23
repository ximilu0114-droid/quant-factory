from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.backtest.quote_provider as quote_provider_module
from src.backtest.file_exchange import _authorized_raw_table_parts
from src.backtest.quote_provider import FileQuoteProvider
from src.data_access import DataAccessDenied, open_legacy_dev_session
from src.research_protocol.runtime import RunAuthorization

CALENDAR = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])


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
    result = {(code, field): prices for field in ("open", "high", "low", "close", "pre_close")}
    result[(code, "volume")] = [1000.0, 1200.0, 1500.0]
    result[(code, "amount")] = [10000.0, 12000.0, 13500.0]
    result[(code, "factor")] = [1.0, 1.0, 1.1]
    result[(code, "turnover_rate")] = [1.0, 1.0, 1.0]
    result[(code, "pe")] = [10.0, 10.0, 10.0]
    result[(code, "pb")] = [2.0, 2.0, 2.0]
    return result


def _session(tmp_path, name: str = "session"):
    raw = tmp_path / name / "raw"
    qlib = tmp_path / name / "qlib"
    raw.mkdir(parents=True)
    (qlib / "calendars").mkdir(parents=True)
    (qlib / "calendars" / "day.txt").write_text(
        "2024-01-02\n2024-01-03\n2024-01-04\n",
        encoding="utf-8",
    )
    authorization = RunAuthorization(
        run_id=name,
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash="",
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
    )
    return open_legacy_dev_session(
        authorization,
        start="2024-01-02",
        end="2024-01-04",
        actor="pytest",
        raw_dir=raw,
        qlib_dir=qlib,
        audit_path=tmp_path / name / "audit.sqlite3",
    )


def test_active_factor_gap_is_not_hidden_by_forward_fill() -> None:
    values = base_values("AAA")
    values[("AAA", "factor")] = [1.0, np.nan, 1.1]
    quote = build_provider(["AAA"], values)._build_quote_df_locked()

    middle = quote.loc[(CALENDAR[1], "AAA")]
    assert bool(middle["factor_source_available"])
    assert not bool(middle["factor_observed"])
    assert pd.isna(middle["$factor"])


def test_provider_materializes_only_requested_calendar_window_plus_predecessor() -> None:
    provider = build_provider(["AAA"], base_values("AAA"))
    provider.start_time = CALENDAR[1]

    quote = provider._build_quote_df_locked()

    assert quote.index.get_level_values("datetime").unique().tolist() == list(CALENDAR[1:])
    assert len(quote) == 2
    assert quote.loc[(CALENDAR[1], "AAA"), "$pre_close"] == pytest.approx(10.0)


def test_lightweight_quote_matrix_budget_fails_before_feature_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = build_provider(["AAA", "BBB"], base_values("AAA"))
    monkeypatch.setattr(quote_provider_module, "MAX_QUOTE_MATRIX_ROWS", 5)
    reads: list[str] = []

    class ExplosiveFeatureStorage:
        def __init__(self, **_kwargs) -> None:
            reads.append("opened")

    provider._FileFeatureStorage = ExplosiveFeatureStorage

    with pytest.raises(ValueError, match="超过轻量运行上限"):
        provider._build_quote_df_locked()
    assert reads == []


def test_pre_close_preserves_observed_vs_factor_derived_lineage() -> None:
    values = base_values("AAA")
    values[("AAA", "pre_close")] = [np.nan, 10.0, np.nan]
    quote = build_provider(["AAA"], values)._build_quote_df_locked()

    observed = quote.loc[(CALENDAR[1], "AAA")]
    assert bool(observed["pre_close_source_available"])
    assert bool(observed["pre_close_observed"])
    assert not bool(observed["pre_close_derived"])
    assert observed["$pre_close"] == pytest.approx(10.0)

    derived = quote.loc[(CALENDAR[2], "AAA")]
    assert bool(derived["pre_close_source_available"])
    assert not bool(derived["pre_close_observed"])
    assert bool(derived["pre_close_derived"])
    assert derived["$pre_close"] == pytest.approx(10.0 / 1.1)


def test_missing_requested_instrument_cannot_silently_shrink_pool() -> None:
    provider = build_provider(["AAA", "MISSING"], base_values("AAA"))

    with pytest.raises(
        ValueError,
        match="MISSING.*缺文件 open/close/volume.*无有效 open\\+close",
    ):
        provider._build_quote_df_locked()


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
        provider._build_quote_df_locked()


def test_delayed_build_reactivates_the_providers_own_data_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    activations: list[str] = []
    provider_a = build_provider(["AAA"], base_values("AAA"))
    provider_b = build_provider(["BBB"], base_values("BBB"))
    provider_a.data_session = _session(tmp_path, "provider-a")
    provider_b.data_session = _session(tmp_path, "provider-b")
    provider_a.provider_uri = provider_a.data_session.qlib_root()
    provider_b.provider_uri = provider_b.data_session.qlib_root()
    monkeypatch.setattr(
        quote_provider_module,
        "init_qlib",
        lambda *, data_session, region: activations.append(str(data_session.qlib_root())),
    )

    # 模拟先构造 A、再构造 B，最后才读取 A。build 必须切回 A。
    quote_provider_module.init_qlib(data_session=provider_b.data_session, region="cn")
    provider_a.build_quote_df()

    assert activations == [
        str(provider_b.provider_uri),
        str(provider_a.provider_uri),
    ]


def test_constructor_rejects_missing_or_mismatched_session_before_qlib_io(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        quote_provider_module,
        "init_qlib",
        lambda **_kwargs: calls.append("init"),
    )

    with pytest.raises(DataAccessDenied, match="缺少 DEV data session"):
        FileQuoteProvider(
            codes=["AAA"],
            start_time="2024-01-02",
            end_time="2024-01-04",
            data_session=None,  # type: ignore[arg-type]
        )

    session = _session(tmp_path)
    with pytest.raises(DataAccessDenied, match="窗口越出.*授权范围"):
        FileQuoteProvider(
            codes=["AAA"],
            start_time="2024-01-01",
            end_time="2024-01-04",
            data_session=session,
        )
    assert calls == []


def test_raw_table_parts_reject_symlink_before_parquet_read(tmp_path) -> None:
    session = _session(tmp_path)
    raw_root = session.raw_root()
    outside = tmp_path / "outside-stock-basic"
    outside.mkdir()
    pd.DataFrame({"ts_code": ["000001.SZ"]}).to_parquet(
        outside / "request-000001.parquet",
        index=False,
    )
    (raw_root / "stock_basic").symlink_to(outside, target_is_directory=True)

    with pytest.raises(DataAccessDenied, match="符号链接"):
        _authorized_raw_table_parts(session, raw_root, "stock_basic")


def test_open_without_close_is_not_treated_as_a_harmless_suspension() -> None:
    values = base_values("AAA")
    values[("AAA", "close")] = [10.0, np.nan, 9.0]
    provider = build_provider(["AAA"], values)

    with pytest.raises(ValueError, match="1 行有 open 无 close"):
        provider._build_quote_df_locked()
