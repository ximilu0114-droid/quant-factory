"""The workflow home must project persisted truth without inventing promotion."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from src.evaluation.evidence import seal_evidence_bundle
from src.experiments import ExperimentRegistry
from src.research_protocol.paths import default_protocol_path
from src.web.app import create_app
from src.web.services import workflow


def test_default_protocol_projection_is_truthfully_blocked() -> None:
    projection = workflow._protocol_projection(default_protocol_path())

    assert projection["name"] == "default"
    assert projection["version"] == "0.0.0"
    assert projection["sealed"] is False
    assert projection["research_ready"] is False
    assert projection["tbd_count"] > 0
    assert len(projection["provenance_hash"]) == 64


def test_workflow_endpoint_exposes_operator_tools_without_promoting_current_campaign(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        workflow,
        "EXPERIMENT_REGISTRY_PATH",
        tmp_path / "missing-experiment-registry.sqlite3",
    )
    with TestClient(create_app()) as client:
        response = client.get("/api/workflow")

    assert response.status_code == 200
    payload = response.json()
    assert payload["schema_version"] == "quantfactory.web-workflow.v1"
    assert payload["capabilities"]["mode"] == "DEMO_INTERACTIVE"
    assert payload["capabilities"]["mutations_enabled"] is True
    assert payload["capabilities"]["demo_mutations_enabled"] is True
    assert payload["capabilities"]["research_mutations_enabled"] is True
    assert payload["capabilities"]["writable_panels"] == [
        "protocol",
        "data",
        "generate",
        "backtest",
        "optimize",
        "anti-overfit",
        "governance",
        "locked-oos",
        "universe",
        "reports",
        "workbench",
        "daily",
        "settings",
    ]
    assert payload["campaign"]["sealed"] is False
    assert payload["campaign"]["research_ready"] is False
    assert payload["active_stage"] == "protocol"

    stages = {stage["id"]: stage for stage in payload["stages"]}
    assert stages["protocol"]["status"] == "BLOCKED"
    assert stages["anti-overfit"]["status"] != "PASSED"
    assert stages["locked-oos"]["status"] == "NOT EVALUATED"
    assert stages["export"]["status"] == "BLOCKED"
    assert all(stage["state"] != "complete" for stage in stages.values())
    assert payload["sources"]["data_access"]["access"] == "BLOCKED"
    assert (
        payload["sources"]["snapshots"]["discovered_count"]
        == payload["sources"]["snapshots"]["count"]
    )
    assert payload["sources"]["reports"]["count"] == payload["sources"]["dashboard"]["n_runs"]
    assert (
        payload["sources"]["reports"]["inventory"]
        == payload["sources"]["dashboard"]["run_inventory"]
    )
    assert (
        payload["sources"]["strategies"]["count"] == payload["sources"]["dashboard"]["n_strategies"]
    )
    assert payload["sources"]["m6"]["integrity"] == "BLOCKED"
    assert payload["sources"]["m6"]["available"] is False
    assert payload["sources"]["m6"]["research_ready"] is False
    assert payload["sources"]["m6"]["promotion_allowed"] is False


def test_production_shell_wires_workflow_projection_without_demo_campaign_copy() -> None:
    with TestClient(create_app()) as client:
        index_response = client.get("/")
        script_response = client.get("/static/app.js")
        style_response = client.get("/static/style.css")

    assert index_response.status_code == 200
    assert script_response.status_code == 200
    assert style_response.status_code == 200
    index = index_response.text
    script = script_response.text
    style = style_response.text
    assert 'id="panel-workflow"' in index
    assert 'href="#studio"' in index
    assert 'href="/static/vendor/phosphor/regular/style.css"' in index
    assert "RENDERERS.workflow = async function" in script
    assert 'api.get("/api/workflow")' in script
    assert "workflow.sources.data_access" in script
    assert 'id="locked-request"' in script
    assert 'api.post("/api/locked-oos/requests/validate"' in script
    assert "RENDERERS.governance = async function" in script
    assert "EXPECTED-BLOCKED" in script
    assert "Idempotency-Key" in script
    assert 'location.hash || "#studio"' in script
    assert "${tag(m7.status" not in script
    assert "M9 正式研究批次" not in index + script
    assert "策略数：128" not in index + script
    assert 'label: "已注册策略"' in script
    assert 'label: "可读取历史报告"' in script
    assert "AUTHENTICATED M6 HISTORY" in script
    assert "async function applyReadOnlyBoundary" in script
    assert "demo_mutations_enabled" in script
    assert 'run_mode: "demo"' in script
    assert "data_snapshot" in script
    assert "MiniMax M3" in script
    assert 'id="${prefix}-start" type="date" required' in script
    assert 'demoScenarioFields("gen")' in script
    assert 'id="gen-name"' in script
    assert 'class="factory-sidebar"' in script
    assert "策略定义" in script
    assert "生成契约" in script
    assert "回测场景" in script
    assert "结果与报告" in script
    assert "任务失败，未生成回测报告" in script
    assert "if (this.conn !== conn) return" in script
    assert "dispatchEvent(jobId, data)" in script
    assert "dashboardChartBox" in script
    assert "回测结果与证据" in index + script
    assert "累计收益曲线" in script
    assert "回撤曲线" in script
    assert "每日收益分布" in script
    assert "月度收益" in script
    assert "renderReportCharts" in script
    assert "nav-history?run_id=" in script
    assert ".report-chart-grid" in style
    assert ".factory-layout" in style
    assert "grid-template-columns: minmax(0, 1fr)" in style
    assert "#dash-recent" in style


def test_report_projection_refuses_symlink_escape(tmp_path, monkeypatch) -> None:
    reports = tmp_path / "reports"
    outside = tmp_path / "outside"
    reports.mkdir()
    outside.mkdir()
    (outside / "secret.json").write_text('{"secret": true}', encoding="utf-8")
    (reports / "linked").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(workflow, "REPORTS_DIR", reports)

    assert workflow.read_report_json("linked/secret.json") is None


def test_snapshot_projection_never_silently_drops_oversized_manifest(tmp_path, monkeypatch) -> None:
    root = tmp_path / "snapshots"
    root.mkdir()
    small = root / "small"
    small.mkdir()
    small_payload = {
        "snapshot_id": "small",
        "manifest_hash": "a" * 64,
        "created_at": "2026-08-18T00:00:00+00:00",
        "max_event_date": "2026-08-18",
        "entries": [],
    }
    (small / "manifest.json").write_text(json.dumps(small_payload), encoding="utf-8")
    oversized = root / "oversized"
    oversized.mkdir()
    oversized_payload = {
        "snapshot_id": "oversized",
        "manifest_hash": "b" * 64,
        "created_at": "2026-08-19T00:00:00+00:00",
        "max_event_date": "2026-08-19",
        "entries": [{"padding": "x" * 128}],
    }
    (oversized / "manifest.json").write_text(json.dumps(oversized_payload), encoding="utf-8")
    monkeypatch.setattr(workflow, "_MAX_JSON_BYTES", 300)

    projection = workflow._snapshot_projection(
        root,
        runtime_snapshot_ids=frozenset({"oversized"}),
        ledger_name="selected.sqlite3",
    )

    assert projection["count"] == projection["discovered_count"] == 2
    assert projection["projected_count"] == 1
    assert projection["blocked_count"] == 1
    assert len(projection["items"]) == 2
    blocked = next(item for item in projection["items"] if item["directory_id"] == "oversized")
    assert blocked["projection_status"] == "BLOCKED_OVERSIZED"
    assert blocked["snapshot_id"] == "oversized"
    assert blocked["runtime_compatible"] is True
    assert blocked["selectable"] is True
    assert projection["runtime_compatible_count"] == 1
    assert projection["runtime_ledger"] == "selected.sqlite3"


def test_m7_projection_accepts_only_verified_new_bundle(tmp_path) -> None:
    root = tmp_path / "m7"
    run = root / "run-1"
    run.mkdir(parents=True)
    result = {
        "credibility": "EXPERIMENTAL",
        "run_id": "authorization-1",
        "replay_hash": "a" * 64,
        "data_session": {"snapshot_id": "sealed-dev"},
        "m7_gate": {
            "status": "BLOCKED",
            "research_ready": False,
            "candidate_id": "b" * 64,
            "report_hash": "c" * 64,
            "blockers": ["locked_oos_not_evaluated"],
        },
    }
    result_path = run / "m7_result.json"
    result_path.write_text(json.dumps(result), encoding="utf-8")
    evidence = seal_evidence_bundle(
        run,
        run_id="authorization-1",
        credibility="EXPERIMENTAL",
        run_config={"operation": "m7"},
        data_snapshot={"snapshot_id": "sealed-dev"},
        strategy={"candidate_id": "b" * 64},
        environment={"python": "test"},
        metrics={},
        blockers=("locked_oos_not_evaluated",),
    )

    projection = workflow._m7_projection(root)

    assert projection["available"] is True
    assert projection["integrity"] == "VERIFIED"
    assert projection["evidence_manifest_hash"] == evidence.manifest_hash

    result_path.write_text("{}", encoding="utf-8")
    rejected = workflow._m7_projection(root)
    assert rejected["available"] is False
    assert rejected["invalid_evidence_count"] == 1


def test_m6_projection_verifies_aggregates_and_redacts_private_payloads(tmp_path) -> None:
    registry_path = tmp_path / "registry.sqlite3"
    writer = ExperimentRegistry(registry_path)
    context = {
        "run_id": "run-1",
        "actor": "secret-actor",
        "plane": "dev",
        "purpose": "demo",
        "snapshot_id": "snapshot-1",
    }
    family = writer.register_family(
        context=context,
        experiment_type="bounded_parameter_code_optimization",
        definition={"private_prompt": "secret prompt"},
    )
    writer.record_attempt(
        context=context,
        family_id=family.family_id,
        attempt_number=0,
        stage="candidate",
        status="success",
        payload={"raw_response": "secret model response"},
    )
    writer.record_attempt(
        context=context,
        family_id=family.family_id,
        attempt_number=0,
        stage="selection",
        status="accepted",
        payload={"private_metrics": "secret metric"},
    )

    projection = workflow._m6_projection(registry_path)
    serialized = json.dumps(projection, ensure_ascii=False)

    assert projection["integrity"] == "VERIFIED"
    assert projection["family_count"] == 1
    assert projection["event_count"] == 3
    assert projection["attempt_stage_count"] == 2
    assert projection["candidate_execution_count"] == 1
    assert projection["recommendation_event_count"] == 1
    assert projection["frozen_event_count"] == 0
    assert projection["credibility"] == "DEMO"
    assert projection["promotion_allowed"] is False
    for secret in ("secret-actor", "secret prompt", "secret model response", "secret metric"):
        assert secret not in serialized


def test_m6_projection_fails_closed_without_partial_counts_after_tamper(tmp_path) -> None:
    registry_path = tmp_path / "registry.sqlite3"
    writer = ExperimentRegistry(registry_path)
    writer.register_family(
        context={"run_id": "run-1"},
        experiment_type="parameter_optimization",
        definition={"search": "bounded"},
    )
    registry_path.write_bytes(b"not a sqlite database")

    projection = workflow._m6_projection(registry_path)

    assert projection["integrity"] == "BLOCKED"
    assert projection["family_count"] == 0
    assert projection["event_count"] == 0
    assert projection["families"] == []
    assert projection["recent_events"] == []
