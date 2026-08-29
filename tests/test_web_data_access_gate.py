"""Web services must not become a library-level market-data bypass."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data_access import AuditDecision, AuditLedger, DataAccessDenied, DevDataSession
from src.research_protocol.runtime import RunAuthorization
from src.web.app import create_app
from src.web.jobs import Job
from src.web.services import anti_overfit, backtest, data, generate, optimize, universe
from src.web.services._data_access import require_dev_data_session


def _authorization() -> RunAuthorization:
    return RunAuthorization(
        run_id="web-test-run",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash="",
        purpose="web",
        mode="demo",
        locked_oos_start=None,
    )


def _session(tmp_path: Path) -> tuple[DevDataSession, Path]:
    from src.data_access import open_legacy_dev_session

    raw = tmp_path / "raw"
    qlib = tmp_path / "qlib"
    raw.mkdir()
    qlib.mkdir()
    audit_path = tmp_path / "audit.sqlite3"
    session = open_legacy_dev_session(
        _authorization(),
        start="2023-09-01",
        end="2024-12-31",
        actor="pytest-web",
        raw_dir=raw,
        qlib_dir=qlib,
        audit_path=audit_path,
    )
    return session, audit_path


@pytest.mark.parametrize(
    "invoke",
    [
        lambda job: backtest.run(
            job,
            strategy="double_ma",
            pool=["000001.SZ"],
        ),
        lambda _job: backtest._run_strategy_backtest(
            object(),
            ["000001.SZ"],
            "2024-01-02",
            "2024-12-31",
            1_000_000.0,
            0.001,
        ),
        lambda job: generate.generate(
            job,
            user_request="生成一个策略",
            pool=["000001.SZ"],
            auto_backtest=False,
        ),
        lambda job: optimize.param(job, pool=["000001.SZ"]),
        lambda job: optimize.code_iter(
            job,
            initial_code="def factor(df):\n    return df['close']",
            pool=["000001.SZ"],
        ),
        lambda job: optimize.artifact_family(
            job,
            artifacts=[],
            train_end="2024-06-28",
            validation_start="2024-07-01",
            benchmark_index="000300.SH",
            objective_metric="sharpe",
            objective_direction="maximize",
            constraints=[],
            relations=[],
            seed=7,
            budget={
                "max_candidates": 2,
                "max_failures": 2,
                "max_wallclock_seconds": 60,
                "max_family_size": 2,
                "early_stop_patience": None,
            },
            start="2024-01-02",
            end="2024-12-31",
            cash=1_000_000,
        ),
        lambda job: anti_overfit.run(job, pool=["000001.SZ"]),
    ],
    ids=[
        "backtest",
        "strategy-backtest",
        "generate",
        "param-opt",
        "code-opt",
        "m6-artifact-family",
        "p5",
    ],
)
def test_compute_services_refuse_missing_session_before_work(invoke) -> None:
    job = Job(job_id="job", name="test")

    with pytest.raises(DataAccessDenied, match="缺少显式 DEV data session"):
        asyncio.run(invoke(job))

    assert job.queue.empty()


def test_web_gate_revalidates_session_permits() -> None:
    forged = DevDataSession(
        gateway=object(),  # type: ignore[arg-type]
        context=object(),  # type: ignore[arg-type]
        window=object(),  # type: ignore[arg-type]
        raw_permit=object(),  # type: ignore[arg-type]
        qlib_permit=object(),  # type: ignore[arg-type]
    )

    with pytest.raises(DataAccessDenied, match="DEV data session 无效"):
        require_dev_data_session(forged, operation="test")


def test_demo_generation_keeps_display_name_separate_from_artifact_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, _ = _session(tmp_path)
    monkeypatch.setattr(generate, "REPORTS_DIR", tmp_path / "reports")
    job = Job(job_id="named-generation", name="generate")

    result = asyncio.run(
        generate.generate(
            job,
            display_name="我的动量策略",
            user_request="每 5 个交易日调仓，选择 20 日动量最高的 3 只股票",
            form="func",
            backend="mock",
            top_n=3,
            pool=["000001.SZ"],
            start="2024-01-02",
            end="2024-12-31",
            auto_backtest=False,
            data_session=session,
        )
    )

    assert result["display_name"] == "我的动量策略"
    assert result["validation_ok"] is True
    assert result["strategy_artifact"]["artifact_hash"]
    assert "我的动量策略" not in result["strategy_artifact_path"]


@pytest.mark.parametrize("invoke", [data.pull, data.convert], ids=["pull", "convert"])
def test_web_data_mutation_remains_fail_closed_without_write_permits(invoke) -> None:
    job = Job(job_id="job", name="test")

    with pytest.raises(DataAccessDenied, match="未实现可审计的 DEV 写入授权"):
        asyncio.run(invoke(job))

    assert job.queue.empty()


def test_web_universe_upload_rejects_user_paths_before_filesystem_access() -> None:
    with pytest.raises(universe.UniverseUploadError, match="无路径"):
        asyncio.run(
            universe.upload_csv(
                b"ts_code\n000001.SZ\n",
                "../../escape.csv",
                pool_name="safe_name",
            )
        )


def test_web_universe_upload_is_create_only_and_registers_per_run_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.data_layer.universe as universe_data

    root = tmp_path / "universe"
    root.mkdir()
    (root / "pools.json").write_text('{"pools": {}}\n', encoding="utf-8")
    monkeypatch.setattr(universe, "UNIVERSE_DIR", root)
    monkeypatch.setattr(universe_data, "UNIVERSE_DIR", root)

    result = asyncio.run(
        universe.upload_csv(
            b"ts_code,name\n000001.SZ,Ping An\n600000.SH,SPDB\n",
            "owner.csv",
            pool_name="owner_pool",
            description="owner selected",
        )
    )

    assert result["ok"] is True
    assert result["selection_policy"] == "PER_RUN_EXPLICIT"
    assert universe_data.get_pool("owner_pool") == ["000001.SZ", "600000.SH"]
    with pytest.raises(universe.UniverseUploadError, match="不会覆盖"):
        asyncio.run(
            universe.upload_csv(
                b"ts_code\n000001.SZ\n",
                "owner.csv",
                pool_name="owner_pool",
            )
        )


def test_web_universe_listing_skips_symlinked_csv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    universe_root = tmp_path / "universe"
    universe_root.mkdir()
    outside = tmp_path / "outside.csv"
    outside.write_text("ts_code\n000001.SZ\n", encoding="utf-8")
    (universe_root / "linked.csv").symlink_to(outside)
    monkeypatch.setattr(universe, "UNIVERSE_DIR", universe_root)

    assert universe._list_csvs() == []


def test_data_status_requires_session_and_reads_only_authorized_resources(
    tmp_path: Path,
) -> None:
    session, audit_path = _session(tmp_path)
    raw = session.raw_root()
    qlib = session.qlib_root()
    (raw / "daily").mkdir()
    pd.DataFrame({"trade_date": ["20240102", "20240103"]}).to_parquet(
        raw / "daily" / "all.parquet",
        index=False,
    )
    (qlib / "calendars").mkdir()
    (qlib / "calendars" / "day.txt").write_text(
        "2024-01-02\n2024-01-03\n",
        encoding="utf-8",
    )
    (qlib / "instruments").mkdir()
    (qlib / "instruments" / "all.txt").write_text(
        "SH600000\t2024-01-02\t2024-01-03\n",
        encoding="utf-8",
    )

    with pytest.raises(DataAccessDenied, match="data.status"):
        asyncio.run(data.status())

    result = asyncio.run(data.status(data_session=session))

    assert result["raw_daily"] == {
        "exists": True,
        "rows": 2,
        "files": 1,
        "first_date": "20240102",
        "last_date": "20240103",
    }
    assert result["qlib_data"] == {
        "exists": True,
        "instruments": 1,
        "calendar_days": 2,
    }
    ledger = AuditLedger(audit_path)
    assert ledger.verify() >= 7
    assert all(event.decision is AuditDecision.ALLOW for event in ledger.events())


def test_data_status_rejects_symlinked_resource(tmp_path: Path) -> None:
    session, _audit_path = _session(tmp_path)
    raw = session.raw_root()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.parquet").write_bytes(b"not parquet")
    (raw / "daily").symlink_to(outside, target_is_directory=True)

    with pytest.raises(DataAccessDenied, match="符号链接"):
        asyncio.run(data.status(data_session=session))


def test_read_only_http_data_status_fails_closed_without_injected_session() -> None:
    with TestClient(create_app()) as client:
        status_response = client.get("/api/data/status")
        dashboard_response = client.get("/api/dashboard")

    assert status_response.status_code == 503
    assert "缺少显式 DEV data session" in status_response.json()["detail"]
    assert dashboard_response.status_code == 200
    assert dashboard_response.json()["data_status"]["access"] == "BLOCKED"
