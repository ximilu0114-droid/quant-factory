"""Local, public-key-only research evidence and authorization diagnostics."""

from __future__ import annotations

import argparse
import json
import stat
import sys
from pathlib import Path
from uuid import uuid4

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_access.audit import AuditLedger
from src.data_access.snapshot import ImmutableDevSnapshotStore
from src.data_access.types import AccessPurpose, DataPlane, DateWindow, RunDataContext
from src.research_certification import (
    certification_request_from_dict,
    trust_policy_from_dict,
    verify_research_data_certification,
)
from src.research_protocol.io import from_yaml
from src.research_protocol.operator_io import (
    ResearchOperatorInputError,
    lifecycle_public_policy_from_dict,
    read_operator_json,
    write_operator_json,
)
from src.research_protocol.research_authorization import (
    ResearchRunRequest,
    authorize_research_run,
    signed_research_run_request_from_dict,
    verify_signed_research_run_request,
)
from src.research_protocol.validation import assert_research_ready
from src.utils.redaction import redact_secrets


class _DiagnosticArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ResearchOperatorInputError(message)


def _approval_policy(args: argparse.Namespace):
    return lifecycle_public_policy_from_dict(
        read_operator_json(args.approval_trust_policy, label="approval trust policy")
    )


def _verify_data(args: argparse.Namespace, *, signed_request=None):
    """Orchestrate the existing source verifier after checking all public scope bindings."""
    protocol = from_yaml(args.protocol)
    assert_research_ready(protocol)
    evidence_request = certification_request_from_dict(
        read_operator_json(args.evidence_request, label="data evidence request")
    )
    policy = trust_policy_from_dict(
        read_operator_json(args.data_trust_policy, label="data trust policy")
    )
    approved_policy_hash = (
        signed_request.data_trust_policy_hash
        if signed_request is not None
        else args.approved_data_trust_policy_hash
    )
    if approved_policy_hash != policy.policy_hash:
        raise ResearchOperatorInputError("data trust policy 与独立批准的 hash 不一致")
    scope = evidence_request.scope
    if scope["protocol_hash"] != protocol.content_hash:
        raise ResearchOperatorInputError("data evidence request 与封存协议 hash 不一致")
    if signed_request is not None and (
        signed_request.protocol_hash != protocol.content_hash
        or signed_request.snapshot_id != scope["snapshot_id"]
        or signed_request.manifest_hash != scope["manifest_hash"]
    ):
        raise ResearchOperatorInputError("已签 run request 与数据 scope/协议不一致")
    window = DateWindow(**dict(scope["window"]))
    if (
        signed_request is not None
        and DateWindow(signed_request.start, signed_request.end) != window
    ):
        raise ResearchOperatorInputError("已签请求必须覆盖证书完整 snapshot 日期，禁止子窗开放全根")
    dev_window = DateWindow(
        protocol.locked_oos_window.train_start, protocol.locked_oos_window.valid_end
    )
    if not dev_window.contains(window):
        raise ResearchOperatorInputError("证据完整范围必须位于协议 train/valid，禁止触及 locked")
    # The publication ledger is a required existing input. Do not silently
    # create a fresh ledger when the original publication evidence is missing.
    ledger_path = Path(args.data_audit_ledger).expanduser().absolute()
    try:
        ledger_stat = ledger_path.lstat()
    except OSError as exc:
        raise ResearchOperatorInputError("缺少 snapshot 发布时使用的原始 audit ledger") from exc
    if not stat.S_ISREG(ledger_stat.st_mode) or ledger_stat.st_nlink != 1:
        raise ResearchOperatorInputError("原始 audit ledger 必须是单链接普通文件")
    audit = AuditLedger(ledger_path)
    context = RunDataContext(
        run_id=signed_request.run_id if signed_request else f"certify-{uuid4().hex}",
        actor=signed_request.actor if signed_request else args.actor,
        protocol_hash=protocol.content_hash,
        snapshot_id=scope["snapshot_id"],
        plane=DataPlane.DEV,
        purpose=AccessPurpose.RESEARCH,
    )
    published = ImmutableDevSnapshotStore(args.snapshot_store, audit=audit).load(
        context=context,
        window=window,
        locked_oos_start=protocol.locked_oos_window.locked_oos_start,
    )
    certificate = verify_research_data_certification(
        request=evidence_request,
        evidence_root=args.evidence_root,
        trust_policy=policy,
        expected_trust_policy_hash=approved_policy_hash,
        expected_protocol_hash=protocol.content_hash,
        expected_snapshot_id=scope["snapshot_id"],
        expected_manifest_hash=scope["manifest_hash"],
        snapshot_manifest=published.manifest,
        snapshot_roots=published.roots,
    )
    return certificate, protocol, audit


def _certificate_identity(certificate) -> dict[str, object]:
    return {
        "certificate_hash": certificate.certificate_hash,
        "evidence_class": certificate.evidence_class,
        "scope_hash": certificate.scope_hash,
        "snapshot_id": certificate.snapshot_id,
        "manifest_hash": certificate.manifest_hash,
        "protocol_hash": certificate.protocol_hash,
        "data_trust_policy_hash": certificate.trust_policy_hash,
        "window": certificate.window.to_dict(),
        "verifier_version": certificate.verifier_version,
    }


def cmd_data_verify(args: argparse.Namespace) -> dict[str, object]:
    certificate, _, _ = _verify_data(args)
    return {
        "status": "VERIFIED",
        "operation": "data.verify",
        "certificate": _certificate_identity(certificate),
        "research_authorized": False,
        "capability_exported": False,
    }


def cmd_request_prepare(args: argparse.Namespace) -> dict[str, object]:
    approval_policy = _approval_policy(args)
    certificate, protocol, _ = _verify_data(args)
    request = ResearchRunRequest(
        run_id=args.run_id,
        nonce=args.nonce,
        purpose=args.purpose,
        start=args.start,
        end=args.end,
        protocol_hash=protocol.content_hash,
        snapshot_id=certificate.snapshot_id,
        manifest_hash=certificate.manifest_hash,
        certificate_hash=certificate.certificate_hash,
        data_trust_policy_hash=certificate.trust_policy_hash,
        approval_trust_policy_hash=approval_policy.policy_hash,
        actor=args.actor,
        expires_at=args.expires_at,
    )
    if certificate.window != DateWindow(request.start, request.end):
        raise ResearchOperatorInputError("待签请求日期必须等于证书完整范围，禁止自动裁切或扩展")
    write_operator_json(args.output, request.to_dict())
    return {
        "status": "UNSIGNED_REQUEST_PREPARED",
        "operation": "request.prepare",
        "request_hash": request.request_hash,
        "request": request.to_dict(),
        "evidence_class": certificate.evidence_class,
        "research_authorized": False,
        "capability_exported": False,
    }


def cmd_request_verify(args: argparse.Namespace) -> dict[str, object]:
    signed = signed_research_run_request_from_dict(
        read_operator_json(args.signed_request, label="signed run request")
    )
    request = verify_signed_research_run_request(
        signed, approval_trust_policy=_approval_policy(args)
    )
    return {
        "status": "SIGNATURE_VERIFIED",
        "operation": "request.verify",
        "request_hash": request.request_hash,
        "run_id": request.run_id,
        "key_id": signed.key_id,
        "research_authorized": False,
        "capability_exported": False,
    }


def cmd_authorize_diagnostic(args: argparse.Namespace) -> dict[str, object]:
    signed = signed_research_run_request_from_dict(
        read_operator_json(args.signed_request, label="signed run request")
    )
    approval_policy = _approval_policy(args)
    # An invalid/expired owner signature is rejected before snapshot metadata,
    # audit-ledger opening, or raw source evidence acquisition.
    request = verify_signed_research_run_request(signed, approval_trust_policy=approval_policy)
    certificate, _, audit = _verify_data(args, signed_request=request)
    authorization = authorize_research_run(
        signed_request=signed,
        protocol_path=args.protocol,
        certificate=certificate,
        approval_trust_policy=approval_policy,
        audit=audit,
    )
    diagnostic = authorization.to_dict()
    return {
        "status": "AUTHORIZED_DIAGNOSTIC",
        "operation": "authorize-diagnostic",
        "run_id": authorization.run_id,
        "request_hash": request.request_hash,
        "purpose": authorization.purpose,
        "authorized_window": {"start": request.start, "end": request.end},
        "certificate": _certificate_identity(certificate),
        "authorization_scope": diagnostic["authorization_scope"],
        "promotion_blockers": diagnostic["promotion_blockers"],
        "research_authorized_in_this_process": True,
        "capability_exported": False,
        "execution_started": False,
        "existing_cli_web_research_paths_enabled": False,
    }


def cmd_execute_backtest(args: argparse.Namespace) -> dict[str, object]:
    """Reverify public approvals and source evidence, then invoke the closed executor."""
    from cli.campaign import open_campaign_registry
    from src.data_access.session import open_sealed_dev_session
    from src.research_protocol.execution import run_certified_backtest
    from src.research_protocol.execution_contract import signed_research_execution_request_from_dict
    from src.strategy_factory.artifact import strategy_artifact_from_dict

    if Path(args.output).exists() or Path(args.output).is_symlink():
        raise ResearchOperatorInputError("execution output already exists; refusing to overwrite")
    signed_data = signed_research_run_request_from_dict(
        read_operator_json(args.signed_request, label="signed data request")
    )
    approval_policy = _approval_policy(args)
    request = verify_signed_research_run_request(signed_data, approval_trust_policy=approval_policy)
    signed_execution = signed_research_execution_request_from_dict(
        read_operator_json(args.signed_execution_request, label="signed execution request")
    )
    artifact = strategy_artifact_from_dict(
        read_operator_json(args.artifact, label="strategy artifact")
    )
    certificate, protocol, audit = _verify_data(args, signed_request=request)
    authorization = authorize_research_run(
        signed_request=signed_data,
        protocol_path=args.protocol,
        certificate=certificate,
        approval_trust_policy=approval_policy,
        audit=audit,
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=ImmutableDevSnapshotStore(args.snapshot_store, audit=audit),
        snapshot_id=certificate.snapshot_id,
        start=request.start,
        end=request.end,
        actor=request.actor,
    )
    registry = open_campaign_registry(
        ledger=args.campaign_ledger,
        authority=args.campaign_authority,
        trust_policy=args.campaign_trust_policy,
    )
    result, evidence = run_certified_backtest(
        signed_execution_request=signed_execution,
        data_authorization=authorization,
        certificate=certificate,
        protocol=protocol,
        session=session,
        registry=registry,
        approval_trust_policy=approval_policy,
        artifact=artifact,
    )
    output = write_operator_json(args.output, {**evidence, "ledger": result.ledger_payload})
    return {
        "status": "RESEARCH_DEV_EXECUTION_COMPLETED",
        "operation": "execute-backtest",
        "output": str(output),
        "ledger_hash": result.ledger_hash,
        "report_hash": evidence["report"]["report_hash"],
        "execution_started": True,
        "capability_exported": False,
        "research_ready": False,
        "promotion_allowed": False,
    }


def _add_data_arguments(parser: argparse.ArgumentParser, *, approved_hash: bool = True) -> None:
    parser.add_argument("--protocol", required=True, help="完整、已封存的研究协议 YAML")
    parser.add_argument("--evidence-request", required=True, help="七类数据证据的严格 request JSON")
    parser.add_argument("--evidence-root", required=True, help="来源签名原始证据文件所在目录")
    parser.add_argument(
        "--data-trust-policy", required=True, help="独立配置的数据来源公钥策略 JSON"
    )
    if approved_hash:
        parser.add_argument(
            "--approved-data-trust-policy-hash", required=True, help="独立批准并固定的数据策略 hash"
        )
        parser.add_argument("--actor", required=True, help="操作人标识；记录入审计链")
    parser.add_argument("--snapshot-store", required=True, help="已发布不可变 DEV snapshot store")
    parser.add_argument("--data-audit-ledger", required=True, help="snapshot 发布时的原始审计账本")


def cmd_execute_batch(args: argparse.Namespace) -> dict[str, object]:
    """Reverify one fixed batch grant and persist each bounded ledger separately."""
    from cli.campaign import open_campaign_registry
    from src.data_access.fs_safety import assert_trusted_creation_boundary
    from src.data_access.session import open_sealed_dev_session
    from src.research_protocol.batch_evidence import verify_certified_batch_evidence
    from src.research_protocol.batch_execution import run_certified_batch
    from src.research_protocol.batch_execution_contract import (
        signed_research_batch_execution_request_from_dict,
    )

    output = Path(args.output_directory).expanduser().absolute()
    assert_trusted_creation_boundary(output.parent, label="batch execution output")
    if output.exists() or output.is_symlink():
        raise ResearchOperatorInputError("batch output already exists; refusing to overwrite")
    signed_data = signed_research_run_request_from_dict(
        read_operator_json(args.signed_request, label="signed data request")
    )
    approval_policy = _approval_policy(args)
    request = verify_signed_research_run_request(signed_data, approval_trust_policy=approval_policy)
    signed_batch = signed_research_batch_execution_request_from_dict(
        read_operator_json(args.signed_batch_request, label="signed batch execution request")
    )
    certificate, protocol, audit = _verify_data(args, signed_request=request)
    authorization = authorize_research_run(
        signed_request=signed_data,
        protocol_path=args.protocol,
        certificate=certificate,
        approval_trust_policy=approval_policy,
        audit=audit,
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=ImmutableDevSnapshotStore(args.snapshot_store, audit=audit),
        snapshot_id=certificate.snapshot_id,
        start=request.start,
        end=request.end,
        actor=request.actor,
    )
    registry = open_campaign_registry(
        ledger=args.campaign_ledger,
        authority=args.campaign_authority,
        trust_policy=args.campaign_trust_policy,
    )
    source = None
    if signed_batch.request.stress_plan is not None:
        if not getattr(args, "source_batch_directory", None):
            raise ResearchOperatorInputError(
                "signed stress execution requires --source-batch-directory"
            )
        source = verify_certified_batch_evidence(
            evidence_directory=args.source_batch_directory,
            registry=registry,
            approval_trust_policy=approval_policy,
            certificate=certificate,
            protocol=protocol,
            market_session=session,
        )
    evidence = run_certified_batch(
        signed_batch_request=signed_batch,
        data_authorization=authorization,
        certificate=certificate,
        protocol=protocol,
        session=session,
        registry=registry,
        approval_trust_policy=approval_policy,
        evidence_directory=output,
        source_batch_evidence=source,
    )
    return {
        "status": "RESEARCH_DEV_BATCH_COMPLETED",
        "operation": "execute-batch",
        "output": str(output),
        "manifest_hash": evidence["manifest"]["manifest_hash"],
        "execution_count": evidence["manifest"]["execution_count"],
        "selected_dev_candidate_id": evidence["manifest"]["selected_dev_candidate_id"],
        "execution_started": True,
        "capability_exported": False,
        "research_ready": False,
        "promotion_allowed": False,
    }


def cmd_prepare_stress_batch(args: argparse.Namespace) -> dict[str, object]:
    """Prepare the complete stress catalogue from independently reverified source files."""
    from cli.campaign import open_campaign_registry
    from src.anti_overfit.m7_artifact_replay import M7ReplayPolicy
    from src.data_access.fs_safety import assert_trusted_creation_boundary
    from src.research_protocol.batch_evidence import verify_certified_batch_evidence
    from src.research_protocol.execution_contract import research_execution_request_from_dict
    from src.research_protocol.stress_batch import build_stress_batch_request

    output = Path(args.output).expanduser().absolute()
    assert_trusted_creation_boundary(output.parent, label="unsigned stress batch")
    if output.exists() or output.is_symlink():
        raise ResearchOperatorInputError("stress batch output already exists")
    certificate, protocol, _ = _verify_data(args)
    registry = open_campaign_registry(
        ledger=args.campaign_ledger,
        authority=args.campaign_authority,
        trust_policy=args.campaign_trust_policy,
        read_only=True,
    )
    source = verify_certified_batch_evidence(
        evidence_directory=args.source_batch_directory,
        registry=registry,
        approval_trust_policy=_approval_policy(args),
        certificate=certificate,
        protocol=protocol,
    )
    template = research_execution_request_from_dict(
        read_operator_json(args.execution_template, label="explicit stress execution template")
    )
    policy = M7ReplayPolicy(**read_operator_json(args.policy, label="precommitted M7 policy"))
    request = build_stress_batch_request(
        batch_id=args.batch_id,
        source_evidence=source,
        execution_template=template,
        policy=policy,
        evaluation_policy=source.to_dict()["signed_catalogue"]["request"]["evaluation_policy"],
    )
    write_operator_json(output, request.to_dict())
    return {
        "status": "UNSIGNED_STRESS_BATCH_PREPARED",
        "operation": "prepare-stress-batch",
        "output": str(output),
        "request_hash": request.request_hash,
        "execution_count": request.total_execution_budget,
        "execution_started": False,
        "capability_exported": False,
        "research_ready": False,
        "promotion_allowed": False,
    }


def _add_approval_policy(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--approval-trust-policy", required=True, help="已有五角色 lifecycle 公钥策略 JSON"
    )


def cmd_verify_batch(args: argparse.Namespace) -> dict[str, object]:
    """Reconstruct completed batch facts without granting new execution authority."""
    from cli.campaign import open_campaign_registry
    from src.data_access.fs_safety import assert_trusted_creation_boundary
    from src.research_protocol.batch_evidence import verify_certified_batch_evidence

    output = Path(args.output).expanduser().absolute()
    assert_trusted_creation_boundary(output.parent, label="batch verification output")
    if output.exists() or output.is_symlink():
        raise ResearchOperatorInputError("batch verification output already exists")
    certificate, protocol, _ = _verify_data(args)
    market_session = (
        _open_batch_read_session(args, certificate, protocol)
        if getattr(args, "recompute_market_risk", False)
        else None
    )
    evidence = verify_certified_batch_evidence(
        evidence_directory=args.batch_directory,
        registry=open_campaign_registry(
            ledger=args.campaign_ledger,
            authority=args.campaign_authority,
            trust_policy=args.campaign_trust_policy,
            read_only=True,
        ),
        approval_trust_policy=_approval_policy(args),
        certificate=certificate,
        protocol=protocol,
        market_session=market_session,
    )
    report = evidence.to_dict()
    write_operator_json(output, report)
    return {
        "status": report["status"],
        "operation": "verify-batch",
        "output": str(output),
        "evidence_hash": report["evidence_hash"],
        "market_risk_recomputed": report.get("market_risk_recomputed", False),
        "execution_started": False,
        "capability_exported": False,
        "research_ready": False,
        "promotion_allowed": False,
    }


def cmd_prepare_batch(args: argparse.Namespace) -> dict[str, object]:
    """Expand explicit M6 inputs into an unsigned catalogue, without data authorization."""
    from src.optimization.certified_batch import (
        build_m6_research_batch_request,
        m6_batch_window_from_dict,
    )
    from src.research_protocol.execution_contract import research_execution_request_from_dict
    from src.strategy_factory.artifact import strategy_artifact_from_dict

    output = Path(args.output)
    if output.exists() or output.is_symlink():
        raise ResearchOperatorInputError("output already exists; preserve earlier batch requests")
    plan = read_operator_json(args.plan, label="complete M6 batch plan")
    required = {
        "batch_id",
        "artifacts",
        "parameter_sets",
        "execution_template",
        "windows",
        "total_execution_budget",
        "evaluation_policy",
    }
    if (
        set(plan) != required
        or not isinstance(plan["artifacts"], list)
        or not isinstance(plan["windows"], list)
    ):
        raise ResearchOperatorInputError("batch plan requires exactly the complete declared inputs")
    request = build_m6_research_batch_request(
        batch_id=plan["batch_id"],
        candidates=tuple(strategy_artifact_from_dict(item) for item in plan["artifacts"]),
        parameter_sets=plan["parameter_sets"],
        execution_template=research_execution_request_from_dict(plan["execution_template"]),
        windows=tuple(m6_batch_window_from_dict(item) for item in plan["windows"]),
        protocol=from_yaml(args.protocol),
        total_execution_budget=plan["total_execution_budget"],
        evaluation_policy=plan["evaluation_policy"],
    )
    write_operator_json(output, request.to_dict())
    return {
        "status": "UNSIGNED_FIXED_BATCH_PREPARED",
        "operation": "prepare-batch",
        "request_hash": request.request_hash,
        "execution_count": len(request.items),
        "execution_started": False,
        "data_certified": False,
        "research_ready": False,
        "promotion_allowed": False,
        "capability_exported": False,
    }


def _open_batch_read_session(args, certificate, protocol):
    from src.data_access.session import open_runtime_dev_session
    from src.research_protocol.runtime import authorize_run

    authorization = authorize_run(
        mode="demo",
        purpose="anti_overfit",
        protocol_path=args.protocol,
        start=certificate.window.start,
        end=certificate.window.end,
        protocol_loader=lambda _path: protocol,
    )
    return open_runtime_dev_session(
        authorization,
        start=certificate.window.start,
        end=certificate.window.end,
        actor=args.actor,
        snapshot_id=certificate.snapshot_id,
        snapshot_store_dir=args.snapshot_store,
        audit_path=args.data_audit_ledger,
    )


def cmd_batch_statistics(args: argparse.Namespace) -> dict[str, object]:
    """Reverify original files and compute campaign statistics, without strategy execution."""
    from cli.campaign import open_campaign_registry
    from src.anti_overfit.certified_batch import evaluate_certified_batch_campaign
    from src.anti_overfit.m7_artifact_replay import M7ReplayPolicy
    from src.data_access.fs_safety import assert_trusted_creation_boundary
    from src.research_protocol.batch_evidence import verify_certified_batch_evidence

    output = Path(args.output).expanduser().absolute()
    assert_trusted_creation_boundary(output.parent, label="batch statistics output")
    if output.exists() or output.is_symlink():
        raise ResearchOperatorInputError("batch statistics output already exists")
    certificate, protocol, _ = _verify_data(args)
    registry = open_campaign_registry(
        ledger=args.campaign_ledger,
        authority=args.campaign_authority,
        trust_policy=args.campaign_trust_policy,
        read_only=True,
    )
    approval = _approval_policy(args)
    evidences = tuple(
        verify_certified_batch_evidence(
            evidence_directory=directory,
            registry=registry,
            approval_trust_policy=approval,
            certificate=certificate,
            protocol=protocol,
        )
        for directory in args.batch_directory
    )
    policy = M7ReplayPolicy(**read_operator_json(args.policy, label="signed campaign M7 policy"))
    # Check complete campaign coverage and policy before even opening benchmark data.
    evaluate_certified_batch_campaign(
        registry=registry,
        campaign_id=args.campaign_id,
        evidences=evidences,
        policy=policy,
        benchmark_session=None,
    )
    session = _open_batch_read_session(args, certificate, protocol)
    evidences = tuple(
        verify_certified_batch_evidence(
            evidence_directory=directory,
            registry=registry,
            approval_trust_policy=approval,
            certificate=certificate,
            protocol=protocol,
            market_session=session,
        )
        for directory in args.batch_directory
    )
    report = evaluate_certified_batch_campaign(
        registry=registry,
        campaign_id=args.campaign_id,
        evidences=evidences,
        policy=policy,
        benchmark_session=session,
        independence_evidence=(
            _verify_independence_inputs(args, certificate, registry)
            if getattr(args, "signed_independence", None)
            else None
        ),
    )
    write_operator_json(output, report)
    return {
        "status": report["status"],
        "operation": "batch-statistics",
        "output": str(output),
        "evidence_hash": report["evidence_hash"],
        "execution_trial_count": report["execution_trial_count"],
        "statistical_hypothesis_count": report["statistical_hypothesis_count"],
        "execution_started": False,
        "capability_exported": False,
        "research_ready": False,
        "promotion_allowed": False,
    }


def _independence_inputs(args, certificate, registry):
    ledgers = read_operator_json(args.audit_ledgers, label="complete named audit ledgers")
    if not ledgers or any(
        not isinstance(name, str) or not isinstance(path, str) for name, path in ledgers.items()
    ):
        raise ResearchOperatorInputError("named existing audit ledgers required")
    audits = {}
    for name, path in ledgers.items():
        candidate = Path(path).expanduser().absolute()
        if not candidate.is_file() or candidate.is_symlink():
            raise ResearchOperatorInputError("original audit ledger missing or symlinked")
        audits[name] = AuditLedger(candidate)
    return {
        "registry": registry,
        "campaign_id": args.campaign_id,
        "certificate": certificate,
        "data_audits": audits,
        "deployment": read_operator_json(
            args.deployment, label="independently pinned evaluator deployment"
        ),
    }


def _verify_independence_inputs(args, certificate, registry):
    from src.experiments.independence import verify_campaign_independence

    return verify_campaign_independence(
        **_independence_inputs(args, certificate, registry),
        signed_attestation=read_operator_json(
            args.signed_independence, label="independent evaluator signed attestation"
        ),
        trust_policy=_approval_policy(args),
    )


def cmd_independence(args: argparse.Namespace) -> dict[str, object]:
    from cli.campaign import open_campaign_registry
    from src.experiments.independence import build_campaign_independence_challenge

    certificate, _, _ = _verify_data(args)
    registry = open_campaign_registry(
        ledger=args.campaign_ledger,
        authority=args.campaign_authority,
        trust_policy=args.campaign_trust_policy,
        read_only=True,
    )
    if args.command == "prepare-independence":
        body = build_campaign_independence_challenge(
            **_independence_inputs(args, certificate, registry),
            nonce=args.nonce,
            expires_at=args.expires_at,
        )
        status = "UNSIGNED_INDEPENDENT_EVALUATOR_REVIEW_REQUIRED"
    else:
        body = _verify_independence_inputs(args, certificate, registry).to_dict()
        status = "INDEPENDENT_ATTESTATION_AND_AUDITS_VERIFIED"
    write_operator_json(args.output, body)
    return {
        "status": status,
        "output": str(Path(args.output).absolute()),
        "execution_started": False,
        "capability_exported": False,
        "research_ready": False,
        "promotion_allowed": False,
    }


def cmd_prepare_promotion(args: argparse.Namespace) -> dict[str, object]:
    """Prepare a frozen winner review and complete original archives; never sign or unlock."""
    from cli.campaign import open_campaign_registry
    from src.anti_overfit.m7_artifact_replay import M7ReplayPolicy
    from src.data_access.fs_safety import assert_trusted_creation_boundary
    from src.productization.certified_batch import (
        review_certified_batch_promotion,
        seal_certified_batch_archives,
    )

    for value in (args.output, args.archive_root):
        path = Path(value).expanduser().absolute()
        assert_trusted_creation_boundary(path.parent, label="promotion output")
        if path.exists() or path.is_symlink():
            raise ResearchOperatorInputError("promotion output already exists")
    certificate, protocol, _ = _verify_data(args)
    registry = open_campaign_registry(
        ledger=args.campaign_ledger,
        authority=args.campaign_authority,
        trust_policy=args.campaign_trust_policy,
        read_only=True,
    )
    approval = _approval_policy(args)
    review = review_certified_batch_promotion(
        **_independence_inputs(args, certificate, registry),
        protocol=protocol,
        batch_directories=tuple(args.batch_directory),
        approval_trust_policy=approval,
        independence_trust_policy=approval,
        benchmark_session=_open_batch_read_session(args, certificate, protocol),
        policy=M7ReplayPolicy(**read_operator_json(args.policy, label="signed M7 policy")),
        signed_independence=read_operator_json(
            args.signed_independence, label="signed independence"
        ),
        source_batch_request_hash=args.source_batch_request_hash,
    )
    bundles = seal_certified_batch_archives(review, args.archive_root)
    write_operator_json(args.output, review.to_dict())
    return {
        "status": review.to_dict()["status"],
        "output": str(Path(args.output).absolute()),
        "review_hash": review.review_hash,
        "archive_count": len(bundles),
        "owner_freeze_required": True,
        "execution_started": False,
        "capability_exported": False,
        "locked_access_granted": False,
        "promotion_allowed": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = _DiagnosticArgumentParser(
        description="研究来源认证、公开签名诊断与单候选/固定目录批次 DEV 回测"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    batch_prepare = sub.add_parser(
        "prepare-batch", help="将固定M6策略与显式窗口展开为待签名目录；不执行"
    )
    batch_prepare.add_argument("--protocol", required=True)
    batch_prepare.add_argument("--plan", required=True)
    batch_prepare.add_argument("--output", required=True)
    batch_prepare.set_defaults(func=cmd_prepare_batch)
    data = sub.add_parser("data", help="核验数据源证据")
    data_sub = data.add_subparsers(dest="data_command", required=True)
    verify = data_sub.add_parser("verify", help="重放源签名与七类事实检查；不授予研究权限")
    _add_data_arguments(verify)
    verify.set_defaults(func=cmd_data_verify)
    request = sub.add_parser("request", help="准备待签请求或核验既有 owner 签名")
    request_sub = request.add_subparsers(dest="request_command", required=True)
    prepare = request_sub.add_parser("prepare", help="核验数据后创建待人工审阅的未签名请求")
    _add_data_arguments(prepare)
    _add_approval_policy(prepare)
    prepare.add_argument("--run-id", required=True)
    prepare.add_argument("--nonce", required=True)
    prepare.add_argument(
        "--purpose", required=True, choices=["backtest", "generate", "optimize", "anti_overfit"]
    )
    prepare.add_argument("--start", required=True, help="明确的运行起日 YYYY-MM-DD")
    prepare.add_argument("--end", required=True, help="明确的运行止日 YYYY-MM-DD")
    prepare.add_argument("--expires-at", required=True, help="明确的带时区失效时间")
    prepare.add_argument("--output", required=True, help="新建 unsigned request JSON；拒绝覆盖")
    prepare.set_defaults(func=cmd_request_prepare)
    verify_request = request_sub.add_parser(
        "verify", help="只验证请求内容、owner角色签名及失效时间"
    )
    verify_request.add_argument("--signed-request", required=True)
    _add_approval_policy(verify_request)
    verify_request.set_defaults(func=cmd_request_verify)
    diagnostic = sub.add_parser("authorize-diagnostic", help="完整重验后诊断本进程 DEV 数据权限")
    diagnostic.add_argument("--signed-request", required=True)
    _add_approval_policy(diagnostic)
    _add_data_arguments(diagnostic, approved_hash=False)
    diagnostic.set_defaults(func=cmd_authorize_diagnostic)
    execute = sub.add_parser(
        "execute-backtest", help="双重 owner 签名、源认证、campaign预算及严格隔离下的DEV回测"
    )
    _add_data_arguments(execute, approved_hash=False)
    _add_approval_policy(execute)
    execute.add_argument("--signed-request", required=True)
    execute.add_argument("--signed-execution-request", required=True)
    execute.add_argument("--campaign-ledger", required=True)
    execute.add_argument("--campaign-authority", required=True)
    execute.add_argument("--campaign-trust-policy", required=True)
    execute.add_argument("--artifact", required=True)
    execute.add_argument("--output", required=True, help="新建完整回测证据JSON；拒绝覆盖")
    execute.set_defaults(func=cmd_execute_backtest)
    batch = sub.add_parser("execute-batch", help="单次批次签名下逐项执行固定候选和训练/验证窗口")
    _add_data_arguments(batch, approved_hash=False)
    _add_approval_policy(batch)
    batch.add_argument("--signed-request", required=True)
    batch.add_argument("--signed-batch-request", required=True)
    batch.add_argument("--source-batch-directory", help="压力批次必须提供原始完整候选批次目录")
    batch.add_argument("--campaign-ledger", required=True)
    batch.add_argument("--campaign-authority", required=True)
    batch.add_argument("--campaign-trust-policy", required=True)
    batch.add_argument("--output-directory", required=True, help="新建目录；各执行账本分开保存")
    batch.set_defaults(func=cmd_execute_batch)
    stress_prepare = sub.add_parser(
        "prepare-stress-batch", help="从已验真冻结候选准备完整待签压力测试目录"
    )
    _add_data_arguments(stress_prepare)
    _add_approval_policy(stress_prepare)
    for name in (
        "source-batch-directory",
        "campaign-ledger",
        "campaign-authority",
        "campaign-trust-policy",
        "execution-template",
        "policy",
        "batch-id",
        "output",
    ):
        stress_prepare.add_argument("--" + name, required=True)
    stress_prepare.set_defaults(func=cmd_prepare_stress_batch)
    batch_verify = sub.add_parser(
        "verify-batch", help="复核已完成批次的签名、完整账本、排序和真实试验历史；不执行策略"
    )
    _add_data_arguments(batch_verify)
    _add_approval_policy(batch_verify)
    batch_verify.add_argument("--batch-directory", required=True)
    batch_verify.add_argument("--campaign-ledger", required=True)
    batch_verify.add_argument("--campaign-authority", required=True)
    batch_verify.add_argument("--campaign-trust-policy", required=True)
    batch_verify.add_argument("--output", required=True, help="新建证据复核报告；拒绝覆盖")
    batch_verify.add_argument(
        "--recompute-market-risk", action="store_true", help="从同一认证快照重算全部成交风险"
    )
    batch_verify.set_defaults(func=cmd_verify_batch)
    statistics = sub.add_parser(
        "batch-statistics", help="从全部已验真批次账本和封存基准计算 M7 统计；不重跑策略"
    )
    _add_data_arguments(statistics)
    _add_approval_policy(statistics)
    statistics.add_argument("--batch-directory", required=True, action="append")
    statistics.add_argument("--campaign-id", required=True)
    statistics.add_argument("--campaign-ledger", required=True)
    statistics.add_argument("--campaign-authority", required=True)
    statistics.add_argument("--campaign-trust-policy", required=True)
    statistics.add_argument("--policy", required=True)
    statistics.add_argument("--output", required=True)
    statistics.set_defaults(func=cmd_batch_statistics)
    statistics.add_argument("--signed-independence")
    statistics.add_argument("--audit-ledgers")
    statistics.add_argument("--deployment")
    promotion = sub.add_parser(
        "prepare-promotion", help="验真完整批次、独立性与 M7 后准备冻结材料和全部原始账本归档"
    )
    _add_data_arguments(promotion)
    _add_approval_policy(promotion)
    promotion.add_argument("--batch-directory", required=True, action="append")
    for name in (
        "campaign-id",
        "campaign-ledger",
        "campaign-authority",
        "campaign-trust-policy",
        "policy",
        "signed-independence",
        "audit-ledgers",
        "deployment",
        "source-batch-request-hash",
        "output",
        "archive-root",
    ):
        promotion.add_argument("--" + name, required=True)
    promotion.set_defaults(func=cmd_prepare_promotion)
    for command in ("prepare-independence", "verify-independence"):
        independent = sub.add_parser(
            command, help="完整研究总账与数据审计，加独立评价器的签名隔离证据"
        )
        _add_data_arguments(independent)
        _add_approval_policy(independent)
        for name in (
            "campaign-id",
            "campaign-ledger",
            "campaign-authority",
            "campaign-trust-policy",
            "audit-ledgers",
            "deployment",
            "output",
        ):
            independent.add_argument("--" + name, required=True)
        if command == "prepare-independence":
            independent.add_argument("--nonce", required=True)
            independent.add_argument("--expires-at", required=True)
        else:
            independent.add_argument("--signed-independence", required=True)
        independent.set_defaults(func=cmd_independence)
    return parser


def _redacted_diagnostic(value):
    if isinstance(value, dict):
        return {key: _redacted_diagnostic(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redacted_diagnostic(item) for item in value]
    return redact_secrets(value) if isinstance(value, str) else value


def main(argv: list[str] | None = None) -> int:
    args = None
    try:
        args = build_parser().parse_args(argv)
        result = args.func(args)
    except Exception as exc:  # noqa: BLE001 - expose only redacted diagnostics.
        print(
            json.dumps(
                {
                    "status": "BLOCKED",
                    "error_type": type(exc).__name__,
                    "reason": redact_secrets(exc),
                    "capability_exported": False,
                    "execution_started": (
                        None
                        if args is not None
                        and args.command in {"execute-backtest", "execute-batch"}
                        else False
                    ),
                    **(
                        {
                            "execution_status": "CHECK_PERSISTENT_CAMPAIGN_LEDGER; claims are never refunded"
                        }
                        if args is not None
                        and args.command in {"execute-backtest", "execute-batch"}
                        else {}
                    ),
                },
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
        )
        return 2
    print(
        json.dumps(
            _redacted_diagnostic(result), ensure_ascii=False, sort_keys=True, allow_nan=False
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
