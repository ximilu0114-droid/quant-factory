"""Real process termination, report retention, and benchmark accounting boundaries."""

import asyncio
import json
import sys

import pandas as pd
import psutil
import pytest

from src.web import jobs
from src.web.services import studio_library, studio_process, studio_reports


def test_kill_stops_owned_process_and_detached_descendant(tmp_path):
    async def exercise():
        pid_file = tmp_path / "child.pid"
        child_code = "import time; time.sleep(60)"
        parent_code = (
            "import subprocess,sys,time,pathlib; "
            f"p=subprocess.Popen([sys.executable,'-c',{child_code!r}],start_new_session=True); "
            f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); time.sleep(60)"
        )
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-c", parent_code, start_new_session=True
        )
        try:
            for _ in range(100):
                if pid_file.exists():
                    break
                await asyncio.sleep(0.02)
            child = psutil.Process(int(pid_file.read_text()))
            assert await studio_process.kill_tree(process)
            assert process.returncode is not None
            assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
        finally:
            if process.returncode is None:
                await studio_process.kill_tree(process)

    asyncio.run(exercise())


def test_finish_step_stop_does_not_kill_active_computation(tmp_path):
    async def exercise():
        marker = tmp_path / "stop"
        completed = tmp_path / "completed"
        code = (
            "import pathlib,time; time.sleep(.4); "
            f"pathlib.Path({str(completed)!r}).write_text('current step completed'); "
            f"assert pathlib.Path({str(marker)!r}).exists()"
        )
        controller = studio_process.Controller({})
        controller.directory = tmp_path
        controller.process = await asyncio.create_subprocess_exec(sys.executable, "-c", code)
        controller.ready.set()
        assert not await controller.cancel()
        assert marker.exists() and not completed.exists()
        assert controller.process.returncode is None
        await controller.process.wait()
        assert controller.process.returncode == 0 and completed.exists()

    asyncio.run(exercise())


def test_curves_excess_matches_same_dates_and_missing_benchmark_fails():
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    nav = pd.Series([100.0, 120.0, 108.0], index=dates)
    benchmark = pd.Series([200.0, 210.0, 220.0], index=dates)
    curves = studio_reports.curves(nav, benchmark)
    assert curves["strategy"][-1] == pytest.approx(0.08)
    assert curves["excess"][-1] == pytest.approx(-0.02)
    assert curves["drawdown"][-1] == pytest.approx(-0.1)
    with pytest.raises(ValueError, match="同日"):
        studio_reports.curves(nav, benchmark.iloc[:2])
    assert studio_reports.curves(nav, None)["excess"] is None


def test_library_groups_named_strategy_keeps_three_and_preserves_audit(monkeypatch, tmp_path):
    from src.utils import paths

    monkeypatch.setattr(paths, "REPORTS_DIR", tmp_path)
    summaries, histories = [], {}
    for number in range(4):
        job_id = f"{number:064x}"
        directory = f"backtest/test/2024/2024090{number}"
        root = tmp_path / directory
        root.mkdir(parents=True)
        (root / "report.html").write_text("detail")
        (root / "daily.parquet").write_text("immutable accounting evidence")
        replay = {
            "report_dir": directory,
            "run_id": f"2024090{number}",
            "metrics": {"total_return": 0.1},
        }
        summaries.append(
            {"job_id": job_id, "status": "done", "name": "studio", "finished_at": str(number)}
        )
        histories[job_id] = {
            "job": {
                "result": {
                    "schema_version": "quantfactory.studio.v1",
                    "strategy_id": "a" * 64,
                    "strategy_name": "测试趋势",
                    "idea": "trend",
                    "scenario": {},
                    "backtest": replay,
                    "rounds": [{"round": 0, "backtest": replay}],
                }
            }
        }
    monkeypatch.setattr(jobs, "list_jobs", lambda: summaries)
    monkeypatch.setattr(jobs, "get_job_history", histories.__getitem__)
    groups = studio_library.groups()
    assert len(groups) == 1 and len(groups[0]["reports"]) == 3
    assert groups[0]["reports"][0]["run_id"] == "20240903"
    assert len(groups[0]["job_ids"]) == 4
    studio_library.rename("a" * 64, "可查找的名称")
    assert studio_library.groups()[0]["name"] == "可查找的名称"
    assert studio_library.prune_details() == 1
    assert not (tmp_path / "backtest/test/2024/20240900/report.html").exists()
    assert (tmp_path / "backtest/test/2024/20240900/daily.parquet").exists()


def test_child_worker_failure_returns_redacted_envelope_without_registry_recovery(tmp_path):
    import subprocess

    completed = subprocess.run(
        [sys.executable, "-B", "-m", "cli.studio_worker", "a" * 64, str(tmp_path)],
        input=json.dumps({}),
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert completed.returncode == 0
    assert json.loads((tmp_path / "result.json").read_text())["error"]
