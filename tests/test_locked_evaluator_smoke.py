from __future__ import annotations

from scripts.locked_evaluator_smoke import run_smoke


def test_locked_evaluator_smoke_proves_one_successful_at_most_once_access() -> None:
    report = run_smoke()

    assert report["status"] == "ENGINEERING_VALID"
    assert report["research_ready"] is False
    assert report["outcome_status"] == "PASSED"
    assert report["eval_access_count"] == 1
    assert report["wrong_credential_blocked"] is True
    assert report["retry_blocked"] is True
    assert report["audit_deny_count"] >= 2
    for field in (
        "request_hash",
        "manifest_hash",
        "evaluator_identity_hash",
        "evaluator_environment_hash",
        "receipt_hash",
    ):
        assert len(report[field]) == 64
    assert all(
        forbidden not in report for forbidden in ("vault_root", "path", "credential", "token")
    )
