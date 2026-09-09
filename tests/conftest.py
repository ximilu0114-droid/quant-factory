"""Web smoke tests must never recover or mutate the owner's live job registry."""

import pytest


@pytest.fixture(autouse=True)
def isolate_web_lifespan_state(monkeypatch, tmp_path):
    import src.web.app as app_module
    from src.data_layer import market_ingest
    from src.web import jobs
    from src.web.services import daily, studio_activity, studio_library, studio_process

    monkeypatch.setattr(app_module, "WEB_JOB_REGISTRY_PATH", tmp_path / "web-jobs.sqlite3")
    monkeypatch.setattr(daily, "DAILY_STORE_PATH", tmp_path / "daily-paper.sqlite3")
    monkeypatch.setattr(studio_activity, "ACTIVITY_DIR", tmp_path / "studio-activity")
    monkeypatch.setattr(studio_library, "LIBRARY_DB", tmp_path / "studio-library.sqlite3")
    monkeypatch.setattr(studio_process, "WORKER_DIR", tmp_path / "studio-workers")
    monkeypatch.setattr(market_ingest, "STATUS_DIR", tmp_path / "market-data-status")
    jobs.configure_job_registry(tmp_path / "web-jobs.sqlite3", recover=False)
