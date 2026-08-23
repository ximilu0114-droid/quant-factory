from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import tarfile
import zipfile
from itertools import pairwise
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.evaluation.evidence import seal_evidence_bundle
from src.productization import (
    ApprovalRole,
    CandidateLifecycleRegistry,
    CandidateStage,
    CleanReplayReport,
    EvidenceLocator,
    ExportPackageError,
    ExportRevocationRequest,
    ExternalExecutionContract,
    KnownLimitation,
    KnownLimitations,
    LifecycleError,
    LifecycleTransitionRequest,
    LifecycleTrustPolicy,
    seal_export_candidate_package,
    sign_export_revocation_request,
    sign_transition_request,
    verify_export_approval,
    verify_export_candidate_package,
)
from src.productization.export_package import _parse_lifecycle_evidence, _scan_payload
from src.strategy_factory.artifact import build_strategy_artifact

ROLE_FOR_STAGE = {
    CandidateStage.ENGINEERING_VALID: ApprovalRole.ENGINEERING_REVIEWER,
    CandidateStage.RESEARCH_CANDIDATE: ApprovalRole.RESEARCH_OWNER,
    CandidateStage.LOCKED_OOS_PASS: ApprovalRole.INDEPENDENT_EVALUATOR,
    CandidateStage.FORWARD_OBSERVED: ApprovalRole.FORWARD_REVIEWER,
    CandidateStage.EXPORT_APPROVED: ApprovalRole.EXPORT_OWNER,
}


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _raw_public(private: Ed25519PrivateKey) -> bytes:
    return private.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


def _artifact():
    response = json.dumps(
        {
            "schema_version": 1,
            "form": "expr",
            "code": "Mean($close, 5) / $close - 1",
            "contract": {
                "required_fields": ["$close"],
                "max_signal_lookback_sessions": 5,
                "signal_time": "close",
                "execution_time": "next_open",
                "rebalance_every_sessions": 5,
                "max_holding_sessions": 20,
                "selection_count": 5,
                "parameter_constraints": {},
            },
        }
    )
    return build_strategy_artifact(
        response,
        expected_form="expr",
        backend="minimax",
        model="MiniMax-M3",
        prompt="test prompt",
        selection_limit=10,
    )


def _keys():
    private = {role: Ed25519PrivateKey.generate() for role in ApprovalRole}
    policy = LifecycleTrustPolicy(
        {f"key-{role.value.lower()}": (role, _raw_public(key)) for role, key in private.items()}
    )
    return private, policy


def _stage_evidence(artifact_hash: str) -> dict[CandidateStage, dict[str, str]]:
    return {
        CandidateStage.ENGINEERING_VALID: {
            "m2_engineering_report_hash": _sha("m2"),
            "m3_evidence_manifest_hash": "0" * 64,
            "m4_engineering_report_hash": _sha("m4"),
            "m5_strategy_artifact_hash": artifact_hash,
            "m6_optimization_result_hash": _sha("m6"),
            "m7_engineering_report_hash": _sha("m7"),
        },
        CandidateStage.RESEARCH_CANDIDATE: {
            "sealed_protocol_hash": _sha("protocol"),
            "candidate_freeze_hash": _sha("freeze"),
            "external_evaluator_identity_hash": _sha("evaluator"),
            "locked_vault_reservation_hash": _sha("reservation"),
        },
        CandidateStage.LOCKED_OOS_PASS: {
            "locked_oos_result_hash": _sha("locked-result"),
            "one_time_credential_consumption_hash": _sha("credential"),
            "locked_vault_audit_head_hash": _sha("vault-audit"),
            "independent_evaluator_environment_hash": _sha("evaluator-env"),
        },
        CandidateStage.FORWARD_OBSERVED: {
            "forward_report_hash": _sha("forward-report"),
            "forward_ledger_head_hash": _sha("forward-ledger"),
            "forward_campaign_id": _sha("campaign"),
        },
    }


def _evidence_bundle(root: Path, claims: dict[str, str]):
    root.mkdir()
    (root / "claims.json").write_text(
        json.dumps({"claims": claims}, sort_keys=True),
        encoding="utf-8",
    )
    return seal_evidence_bundle(
        root,
        run_id="m3-run",
        credibility="RESEARCH-CANDIDATE",
        run_config={"family_id": _sha("family")},
        data_snapshot={"snapshot_id": "sealed-dev", "manifest_hash": _sha("snapshot")},
        strategy={"artifact_hash": claims["m5_strategy_artifact_hash"]},
        environment={"python": "3.11"},
        metrics={"total_return": 0.01},
        blockers=(),
    )


def _write_replay_artifacts(root: Path) -> dict[str, Path]:
    root.mkdir()
    wheel = root / "package.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("quant_factory/__init__.py", "__version__ = '0.1.0'\n")
    source = root / "source.tar.gz"
    payload = b"print('replay')\n"
    info = tarfile.TarInfo("quant_factory/replay.py")
    info.size = len(payload)
    with tarfile.open(source, "w:gz") as archive:
        archive.addfile(info, io.BytesIO(payload))
    dependency_lock = root / "dependency-lock.txt"
    dependency_lock.write_text("quant-factory==0.1.0 --hash=sha256:" + "a" * 64, encoding="utf-8")
    install_log = root / "install.log"
    install_log.write_text("installed clean wheel\n", encoding="utf-8")
    replay_log = root / "replay.log"
    replay_log.write_text("reconstruction matched\n", encoding="utf-8")
    return {
        "wheel": wheel,
        "dependency_lock": dependency_lock,
        "source_archive": source,
        "install_log": install_log,
        "replay_log": replay_log,
    }


def _replay_report(artifacts: dict[str, Path], *, bundle, artifact_hash: str):
    return CleanReplayReport.create(
        wheel_hash=_file_hash(artifacts["wheel"]),
        dependency_lock_hash=_file_hash(artifacts["dependency_lock"]),
        source_archive_hash=_file_hash(artifacts["source_archive"]),
        python_implementation="CPython",
        python_version="3.11.15",
        platform_tag="manylinux_2_28_x86_64",
        evidence_manifest_hash=bundle.manifest_hash,
        evidence_replay_hash=bundle.replay_hash,
        reconstruction_hash=_sha("reconstruction"),
        strategy_artifact_hash=artifact_hash,
        install_command_hash=_sha("pip install wheel"),
        replay_command_hash=_sha("python -m cli.evidence reconstruct bundle"),
        install_log_hash=_file_hash(artifacts["install_log"]),
        replay_log_hash=_file_hash(artifacts["replay_log"]),
        install_exit_code=0,
        replay_exit_code=0,
        deterministic_result_match=True,
    )


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _contract(artifact):
    return ExternalExecutionContract.for_strategy(
        artifact,
        target_position_semantics="long-only target NAV fractions; omitted symbol means zero",
        universe_contract_hash=_sha("universe"),
        calendar_contract_hash=_sha("calendar"),
        market_state_contract_hash=_sha("market-state"),
        corporate_action_contract_hash=_sha("actions"),
        cost_contract_hash=_sha("costs"),
        benchmark_contract_hash=_sha("benchmark"),
        lot_size_policy="A-share buy orders rounded down to 100-share lots",
        cash_residual_policy="residual cash remains uninvested",
        price_rounding_policy="prices follow external venue tick rules",
        order_validity_policy="next-open theoretical order valid for one execution session",
        exception_policy={
            "missing_market_state": "block and require human review",
            "suspension": "do not trade; retain existing position",
            "unknown_corporate_action": "block and require evidence repair",
        },
    )


def _limitations():
    return KnownLimitations(
        (
            KnownLimitation(
                code="no_broker_observation",
                description="QuantFactory provides no broker execution observations.",
                consequence="External framework must independently validate backtest fidelity.",
            ),
            KnownLimitation(
                code="daily_frequency_only",
                description="Strategy contract is close signal to next-open execution.",
                consequence="Any intraday timing change invalidates approval.",
            ),
        )
    )


def _locators(evidence: dict[CandidateStage, dict[str, str]]) -> dict[str, EvidenceLocator]:
    return {
        key: EvidenceLocator(
            bundle_label="research",
            relative_path="claims.json",
            json_path=("claims", key),
        )
        for stage, claims in evidence.items()
        for key in claims
        if key != "m5_strategy_artifact_hash"
    }


def _m9_context_claims(replay_artifacts: dict[str, Path]) -> dict[str, str]:
    return {
        "data_snapshot_manifest_hash": _sha("snapshot"),
        "universe_contract_hash": _sha("universe"),
        "benchmark_contract_hash": _sha("benchmark"),
        "calendar_contract_hash": _sha("calendar"),
        "market_state_contract_hash": _sha("market-state"),
        "corporate_action_contract_hash": _sha("actions"),
        "cost_contract_hash": _sha("costs"),
        "experiment_lineage_hash": _sha("experiment-lineage"),
        "simulation_ledger_hash": _sha("simulation-ledger"),
        "order_fill_summary_hash": _sha("order-fill-summary"),
        "capacity_report_hash": _sha("capacity-report"),
        "stress_report_hash": _sha("stress-report"),
        "dependency_manifest_hash": _file_hash(replay_artifacts["dependency_lock"]),
    }


def _advance(
    registry,
    private,
    candidate_id,
    evidence,
    *,
    through: CandidateStage = CandidateStage.FORWARD_OBSERVED,
):
    stages = tuple(CandidateStage)
    for index, (from_stage, to_stage) in enumerate(pairwise(stages)):
        if to_stage is CandidateStage.EXPORT_APPROVED or from_stage is through:
            break
        role = ROLE_FOR_STAGE[to_stage]
        request = LifecycleTransitionRequest(
            candidate_id=candidate_id,
            from_stage=from_stage,
            to_stage=to_stage,
            evidence_hashes=evidence[to_stage],
            actor=f"actor-{role.value.lower()}",
            reason=f"reviewed {to_stage.value}",
            nonce=f"nonce-{index}",
        )
        registry.transition(
            sign_transition_request(
                request,
                key_id=f"key-{role.value.lower()}",
                private_key=private[role],
            )
        )


def _fixture(tmp_path: Path, *, include_forward: bool = True):
    artifact = _artifact()
    candidate_id = artifact.artifact_hash
    evidence = _stage_evidence(artifact.artifact_hash)
    replay_artifacts = _write_replay_artifacts(tmp_path / "replay")
    context_claims = _m9_context_claims(replay_artifacts)
    lifecycle_evidence = dict(evidence)
    if not include_forward:
        lifecycle_evidence.pop(CandidateStage.FORWARD_OBSERVED)
    claims = {
        key: value
        for stage_claims in lifecycle_evidence.values()
        for key, value in stage_claims.items()
    }
    claims.update(context_claims)
    bundle = _evidence_bundle(tmp_path / "bundle", claims)
    evidence[CandidateStage.ENGINEERING_VALID]["m3_evidence_manifest_hash"] = bundle.manifest_hash
    claims["m3_evidence_manifest_hash"] = bundle.manifest_hash
    claims_path = bundle.root / "claims.json"
    # Re-seal with the now-known self reference is impossible by design.  Point the M3
    # manifest claim at the bundle manifest itself, and keep other claims in claims.json.
    locators = _locators(lifecycle_evidence)
    locators.update(
        {
            key: EvidenceLocator(
                bundle_label="research",
                relative_path="claims.json",
                json_path=("claims", key),
            )
            for key in context_claims
        }
    )
    locators["m3_evidence_manifest_hash"] = EvidenceLocator(
        bundle_label="research",
        relative_path=None,
        json_path=("manifest_hash",),
    )
    assert (
        json.loads(claims_path.read_text(encoding="utf-8"))["claims"]["m3_evidence_manifest_hash"]
        == "0" * 64
    )
    private, policy = _keys()
    registry = CandidateLifecycleRegistry(tmp_path / "lifecycle.sqlite3", trust_policy=policy)
    _advance(
        registry,
        private,
        candidate_id,
        evidence,
        through=(
            CandidateStage.FORWARD_OBSERVED if include_forward else CandidateStage.LOCKED_OOS_PASS
        ),
    )
    replay_report = _replay_report(
        replay_artifacts,
        bundle=bundle,
        artifact_hash=artifact.artifact_hash,
    )
    return {
        "artifact": artifact,
        "candidate_id": candidate_id,
        "evidence": evidence,
        "bundle": bundle,
        "locators": locators,
        "private": private,
        "registry": registry,
        "replay_artifacts": replay_artifacts,
        "replay_report": replay_report,
        "contract": _contract(artifact),
        "limitations": _limitations(),
    }


def _seal(tmp_path: Path, fixture):
    return seal_export_candidate_package(
        tmp_path / "exports",
        lifecycle_registry=fixture["registry"],
        candidate_id=fixture["candidate_id"],
        strategy_artifact=fixture["artifact"],
        execution_contract=fixture["contract"],
        known_limitations=fixture["limitations"],
        clean_replay_report=fixture["replay_report"],
        clean_replay_artifacts=fixture["replay_artifacts"],
        evidence_bundles={"research": fixture["bundle"].root},
        evidence_claims=fixture["locators"],
    )


def test_seal_verify_and_signed_approval_receipt_without_mutating_package(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    package = _seal(tmp_path, fixture)

    assert package.status == "EXPORT_CANDIDATE"
    assert package.export_approved is False
    assert verify_export_candidate_package(package.root).manifest_hash == package.manifest_hash
    assert os.stat(package.root, follow_symlinks=False).st_mode & 0o777 == 0o500
    with pytest.raises(ExportPackageError, match="尚未"):
        verify_export_approval(package, lifecycle_registry=fixture["registry"])

    request = LifecycleTransitionRequest(
        candidate_id=fixture["candidate_id"],
        from_stage=CandidateStage.FORWARD_OBSERVED,
        to_stage=CandidateStage.EXPORT_APPROVED,
        evidence_hashes={
            "export_candidate_manifest_hash": package.manifest_hash,
            "clean_replay_report_hash": package.clean_replay_report_hash,
            "external_execution_contract_hash": package.execution_contract_hash,
            "known_limitations_hash": package.known_limitations_hash,
        },
        actor="export-owner",
        reason="independently reviewed immutable export candidate",
        nonce="export-approval",
    )
    fixture["registry"].transition(
        sign_transition_request(
            request,
            key_id="key-export_owner",
            private_key=fixture["private"][ApprovalRole.EXPORT_OWNER],
        )
    )
    receipt = verify_export_approval(package, lifecycle_registry=fixture["registry"])
    assert receipt.to_dict()["status"] == "EXPORT_APPROVED"
    assert receipt.to_dict()["quantfactory_order_submission"] == "NONE"
    assert receipt.export_manifest_hash == package.manifest_hash
    assert verify_export_candidate_package(package.root).export_approved is False


def test_seal_and_approve_directly_after_locked_oos_without_forward_wait(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path, include_forward=False)
    package = _seal(tmp_path, fixture)
    verified = verify_export_candidate_package(package.root)

    assert CandidateStage.FORWARD_OBSERVED.value not in verified.manifest["lifecycle_evidence"]
    request = LifecycleTransitionRequest(
        candidate_id=fixture["candidate_id"],
        from_stage=CandidateStage.LOCKED_OOS_PASS,
        to_stage=CandidateStage.EXPORT_APPROVED,
        evidence_hashes={
            "export_candidate_manifest_hash": package.manifest_hash,
            "clean_replay_report_hash": package.clean_replay_report_hash,
            "external_execution_contract_hash": package.execution_contract_hash,
            "known_limitations_hash": package.known_limitations_hash,
        },
        actor="export-owner",
        reason="export is the QuantFactory project endpoint",
        nonce="direct-export-approval",
    )
    fixture["registry"].transition(
        sign_transition_request(
            request,
            key_id="key-export_owner",
            private_key=fixture["private"][ApprovalRole.EXPORT_OWNER],
        )
    )

    receipt = verify_export_approval(package, lifecycle_registry=fixture["registry"])
    assert receipt.to_dict()["status"] == "EXPORT_APPROVED"


def test_signed_revocation_permanently_invalidates_export_approval(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    package = _seal(tmp_path, fixture)
    approval_request = LifecycleTransitionRequest(
        candidate_id=fixture["candidate_id"],
        from_stage=CandidateStage.FORWARD_OBSERVED,
        to_stage=CandidateStage.EXPORT_APPROVED,
        evidence_hashes={
            "export_candidate_manifest_hash": package.manifest_hash,
            "clean_replay_report_hash": package.clean_replay_report_hash,
            "external_execution_contract_hash": package.execution_contract_hash,
            "known_limitations_hash": package.known_limitations_hash,
        },
        actor="export-owner",
        reason="approve exact immutable package",
        nonce="approval-before-revocation",
    )
    fixture["registry"].transition(
        sign_transition_request(
            approval_request,
            key_id="key-export_owner",
            private_key=fixture["private"][ApprovalRole.EXPORT_OWNER],
        )
    )
    approval_event = fixture["registry"].events(fixture["candidate_id"])[-1]
    assert (
        verify_export_approval(
            package,
            lifecycle_registry=fixture["registry"],
        ).export_manifest_hash
        == package.manifest_hash
    )

    revocation_request = ExportRevocationRequest(
        candidate_id=fixture["candidate_id"],
        export_candidate_manifest_hash=package.manifest_hash,
        approval_event_hash=approval_event.event_hash,
        actor="export-owner",
        reason="external execution assumptions changed",
        nonce="permanent-export-revocation",
    )
    signed = sign_export_revocation_request(
        revocation_request,
        key_id="key-export_owner",
        private_key=fixture["private"][ApprovalRole.EXPORT_OWNER],
    )
    state = fixture["registry"].revoke_export(signed)

    assert state.stage is CandidateStage.EXPORT_APPROVED
    assert state.export_approved is False
    assert state.export_revoked is True
    assert state.revocation_event_hash == fixture["registry"].revocations()[-1].event_hash
    assert fixture["registry"].verify() == 5
    with pytest.raises(ExportPackageError, match="撤销"):
        verify_export_approval(package, lifecycle_registry=fixture["registry"])
    with pytest.raises(LifecycleError, match="已撤销"):
        fixture["registry"].revoke_export(signed)


def test_stage_or_claim_mismatch_and_unpassed_replay_fail_before_store(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    bad_locators = dict(fixture["locators"])
    bad_locators.pop("locked_oos_result_hash")
    with pytest.raises(ExportPackageError, match="精确覆盖"):
        seal_export_candidate_package(
            tmp_path / "never-created",
            lifecycle_registry=fixture["registry"],
            candidate_id=fixture["candidate_id"],
            strategy_artifact=fixture["artifact"],
            execution_contract=fixture["contract"],
            known_limitations=fixture["limitations"],
            clean_replay_report=fixture["replay_report"],
            clean_replay_artifacts=fixture["replay_artifacts"],
            evidence_bundles={"research": fixture["bundle"].root},
            evidence_claims=bad_locators,
        )
    assert not (tmp_path / "never-created").exists()

    blocked = CleanReplayReport.create(
        **{
            key: value
            for key, value in fixture["replay_report"].to_dict().items()
            if key
            not in {
                "schema_version",
                "isolation",
                "replay_scope",
                "strategy_reexecution",
                "status",
                "report_hash",
                "replay_exit_code",
            }
        },
        replay_exit_code=1,
    )
    with pytest.raises(ExportPackageError, match="未通过"):
        seal_export_candidate_package(
            tmp_path / "blocked-store",
            lifecycle_registry=fixture["registry"],
            candidate_id=fixture["candidate_id"],
            strategy_artifact=fixture["artifact"],
            execution_contract=fixture["contract"],
            known_limitations=fixture["limitations"],
            clean_replay_report=blocked,
            clean_replay_artifacts=fixture["replay_artifacts"],
            evidence_bundles={"research": fixture["bundle"].root},
            evidence_claims=fixture["locators"],
        )
    assert not (tmp_path / "blocked-store").exists()


def test_export_manifest_lifecycle_evidence_requires_exact_stage_contract(tmp_path: Path) -> None:
    evidence = _fixture(tmp_path)["evidence"]
    tampered = {stage.value: dict(values) for stage, values in evidence.items()}
    tampered[CandidateStage.FORWARD_OBSERVED.value]["invented_claim"] = "a" * 64
    with pytest.raises(ExportPackageError, match="必须精确包含"):
        _parse_lifecycle_evidence(tampered)


def test_package_tamper_duplicate_publish_and_wrong_approval_binding_fail(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    package = _seal(tmp_path, fixture)
    with pytest.raises(ExportPackageError, match="已封存"):
        _seal(tmp_path, fixture)

    strategy_path = package.root / "strategy_artifact.json"
    strategy_path.chmod(0o600)
    strategy_path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ExportPackageError, match="inventory|hash"):
        verify_export_candidate_package(package.root)


def test_secret_absolute_path_or_unsafe_archive_member_is_rejected(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    install_log = fixture["replay_artifacts"]["install_log"]
    install_log.write_text("token=super-secret-token-value\n", encoding="utf-8")
    fixture["replay_report"] = _replay_report(
        fixture["replay_artifacts"],
        bundle=fixture["bundle"],
        artifact_hash=fixture["artifact"].artifact_hash,
    )
    with pytest.raises(ExportPackageError, match="token"):
        _seal(tmp_path, fixture)

    install_log.write_text("installed from /Users/example/private/project\n", encoding="utf-8")
    fixture["replay_report"] = _replay_report(
        fixture["replay_artifacts"],
        bundle=fixture["bundle"],
        artifact_hash=fixture["artifact"].artifact_hash,
    )
    with pytest.raises(ExportPackageError, match="绝对路径"):
        _seal(tmp_path, fixture)

    install_log.write_text("clean\n", encoding="utf-8")
    source = fixture["replay_artifacts"]["source_archive"]
    payload = b"secret"
    info = tarfile.TarInfo("../escape.py")
    info.size = len(payload)
    with tarfile.open(source, "w:gz") as archive:
        archive.addfile(info, io.BytesIO(payload))
    fixture["replay_report"] = _replay_report(
        fixture["replay_artifacts"],
        bundle=fixture["bundle"],
        artifact_hash=fixture["artifact"].artifact_hash,
    )
    with pytest.raises(ExportPackageError, match="逃逸路径"):
        _seal(tmp_path, fixture)


def test_python_archive_scan_distinguishes_env_lookup_from_hardcoded_secret() -> None:
    _scan_payload(
        b"import os\ntoken = os.getenv('TUSHARE_TOKEN')\n",
        label="safe.py",
        text_file=True,
        python_source=True,
        known_secrets=set(),
    )
    with pytest.raises(ExportPackageError, match="硬编码敏感字符串"):
        _scan_payload(
            b"token = '0123456789abcdef0123456789abcdef01234567'\n",
            label="unsafe.py",
            text_file=True,
            python_source=True,
            known_secrets=set(),
        )
    with pytest.raises(ExportPackageError, match="疑似密钥"):
        _scan_payload(
            b"token=plain-text-secret-value\n",
            label="install.log",
            text_file=True,
            known_secrets=set(),
        )


def test_lifecycle_database_tamper_invalidates_approval_projection(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    package = _seal(tmp_path, fixture)
    request = LifecycleTransitionRequest(
        candidate_id=fixture["candidate_id"],
        from_stage=CandidateStage.FORWARD_OBSERVED,
        to_stage=CandidateStage.EXPORT_APPROVED,
        evidence_hashes={
            "export_candidate_manifest_hash": package.manifest_hash,
            "clean_replay_report_hash": package.clean_replay_report_hash,
            "external_execution_contract_hash": package.execution_contract_hash,
            "known_limitations_hash": package.known_limitations_hash,
        },
        actor="export-owner",
        reason="approve",
        nonce="approve-tamper-test",
    )
    fixture["registry"].transition(
        sign_transition_request(
            request,
            key_id="key-export_owner",
            private_key=fixture["private"][ApprovalRole.EXPORT_OWNER],
        )
    )
    connection = sqlite3.connect(fixture["registry"].path)
    try:
        connection.execute("DROP TRIGGER candidate_lifecycle_events_no_update")
        connection.execute(
            "UPDATE candidate_lifecycle_events SET reason='tampered' WHERE to_stage='EXPORT_APPROVED'"
        )
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(Exception, match="request_hash|signature|event_hash"):
        verify_export_approval(package, lifecycle_registry=fixture["registry"])
