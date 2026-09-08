"""Public-document campaign preparation, verification and append-only ledger review."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.experiments import ExperimentRegistry
from src.experiments.campaign import (
    CampaignLedgerAuthority,
    CampaignRevision,
    campaign_document_from_dict,
    signed_campaign_document_from_dict,
    verify_signed_campaign_document,
)
from src.research_protocol.operator_io import (
    ResearchOperatorInputError,
    lifecycle_public_policy_from_dict,
    read_operator_json,
    write_operator_json,
)
from src.utils.redaction import redact_secrets


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ResearchOperatorInputError(message)


def _public_policy(path):
    return lifecycle_public_policy_from_dict(
        read_operator_json(path, label="campaign trust policy")
    )


def _signed_document(path):
    return signed_campaign_document_from_dict(
        read_operator_json(path, label="signed campaign document")
    )


def open_campaign_registry(*, ledger, authority, trust_policy, read_only=False):
    """Use only owner-signed authority and public policy; never accept private key material."""
    policy = _public_policy(trust_policy)
    signed = _signed_document(authority)
    document = verify_signed_campaign_document(signed, trust_policy=policy)
    if not isinstance(document, CampaignLedgerAuthority):
        raise ResearchOperatorInputError("--authority must be a signed CampaignLedgerAuthority")
    return ExperimentRegistry(
        ledger,
        read_only=read_only,
        campaign_authority=signed,
        campaign_trust_policy=policy,
    )


def _registry(args, *, read_only):
    return open_campaign_registry(
        ledger=args.ledger,
        authority=args.authority,
        trust_policy=args.trust_policy,
        read_only=read_only,
    )


def cmd_prepare(args):
    document = campaign_document_from_dict(
        read_operator_json(args.document, label="unsigned campaign document")
    )
    output = write_operator_json(args.out, document.to_dict())
    return {
        "status": "UNSIGNED",
        "document_hash": document.content_hash,
        "output": str(output),
        "promotion_allowed": False,
    }


def cmd_verify(args):
    signed = _signed_document(args.signed_document)
    document = verify_signed_campaign_document(
        signed, trust_policy=_public_policy(args.trust_policy)
    )
    return {
        "status": "SIGNATURE_VERIFIED",
        "document_hash": document.content_hash,
        "schema_version": document.to_dict()["schema_version"],
        "promotion_allowed": False,
    }


def cmd_register(args):
    signed = _signed_document(args.signed_revision)
    # Verify before opening/creating a ledger, so malformed requests have no write effects.
    document = verify_signed_campaign_document(
        signed, trust_policy=_public_policy(args.trust_policy)
    )
    if not isinstance(document, CampaignRevision):
        raise ResearchOperatorInputError("--signed-revision must contain a CampaignRevision")
    registry = _registry(args, read_only=False)
    revision = registry.register_campaign(signed)
    snapshot = registry.campaign_snapshot(revision.campaign.campaign_id)
    return {
        "status": "REGISTERED",
        "campaign_id": revision.campaign.campaign_id,
        "revision_hash": revision.content_hash,
        "trial_count": snapshot.trial_count,
        "history_hash": snapshot.history_hash,
        "promotion_allowed": False,
        "promotion_blockers": list(snapshot.promotion_blockers),
    }


def cmd_status(args):
    snapshot = _registry(args, read_only=True).campaign_snapshot(args.campaign_id)
    return {
        "status": "REVIEW_ONLY",
        "campaign": snapshot.campaign.to_dict(),
        "revision_hashes": [revision.content_hash for revision in snapshot.revisions],
        "family_ids": [family.family_id for family in snapshot.families],
        "claims": [claim.to_dict() for claim in snapshot.claims],
        "events": [event.to_dict() for event in snapshot.events],
        "history_hash": snapshot.history_hash,
        "ledger_head_hash": snapshot.ledger_head_hash,
        "trial_count": snapshot.trial_count,
        "remaining_trials": snapshot.campaign.total_trial_budget - snapshot.trial_count,
        "promotion_allowed": False,
        "promotion_blockers": list(snapshot.promotion_blockers),
    }


def _load_m7_evidence(args):
    from src.experiments.campaign_evidence import load_campaign_m6_evidence
    from src.strategy_factory.artifact import strategy_artifact_from_dict

    artifacts = tuple(
        strategy_artifact_from_dict(read_operator_json(path, label="strategy artifact"))
        for path in args.artifact
    )
    registry = _registry(args, read_only=True)
    evidence = load_campaign_m6_evidence(
        registry=registry,
        campaign_id=args.campaign_id,
        bundle_paths=tuple(Path(path) for path in args.bundle),
        artifacts=artifacts,
    )
    return registry, artifacts, evidence


def cmd_m7_inspect(args):
    _registry_instance, _artifacts, evidence = _load_m7_evidence(args)
    return {
        "status": "EVIDENCE_VERIFIED",
        "evidence": evidence.public_dict(),
        "promotion_allowed": False,
    }


def cmd_m7_run(args):
    from cli._research_gate import preflight
    from src.anti_overfit.campaign_replay import open_campaign_replay_inputs, run_campaign_m7_replay
    from src.anti_overfit.m7_artifact_replay import M7ReplayPolicy
    from src.research_protocol import RunPurpose

    if Path(args.out).exists() or Path(args.out).is_symlink():
        raise ResearchOperatorInputError("M7 output already exists")
    policy = M7ReplayPolicy(**read_operator_json(args.policy, label="complete campaign M7 policy"))
    registry, artifacts, evidence = _load_m7_evidence(args)
    window = evidence.data_snapshot["authorized_window"]
    try:
        with contextlib.redirect_stdout(sys.stderr):
            authorization = preflight(
                args,
                RunPurpose.ANTI_OVERFIT,
                start=window["start"],
                end=window["end"],
                research_capable=False,
            )
    except SystemExit as exc:
        raise ResearchOperatorInputError(str(exc)) from exc
    context, benchmark = open_campaign_replay_inputs(
        evidence=evidence,
        authorization=authorization,
        policy=policy,
        snapshot_store_dir=args.snapshot_store,
        audit_path=args.data_audit_ledger,
    )
    report = run_campaign_m7_replay(
        registry=registry,
        campaign_id=args.campaign_id,
        bundle_paths=tuple(Path(path) for path in args.bundle),
        artifacts=artifacts,
        selected_trial_id=args.selected_trial_id,
        context=context,
        benchmark=benchmark,
        policy=policy,
    )
    output = write_operator_json(args.out, report)
    return {
        "status": "EXPERIMENTAL",
        "output": str(output),
        "report_hash": report["report_hash"],
        "promotion_allowed": False,
        "research_ready": False,
    }


def _ledger_arguments(parser):
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--authority", required=True)
    parser.add_argument("--trust-policy", required=True)


def build_parser():
    parser = _ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Validate and copy a complete unsigned document")
    prepare.add_argument("--document", required=True)
    prepare.add_argument("--out", required=True)
    prepare.set_defaults(handler=cmd_prepare)
    verify = commands.add_parser("verify", help="Verify a public document's existing signature")
    verify.add_argument("--signed-document", required=True)
    verify.add_argument("--trust-policy", required=True)
    verify.set_defaults(handler=cmd_verify)
    register = commands.add_parser("register", help="Append an owner-signed campaign revision")
    _ledger_arguments(register)
    register.add_argument("--signed-revision", required=True)
    register.set_defaults(handler=cmd_register)
    status = commands.add_parser("status", help="Read the complete authenticated campaign history")
    _ledger_arguments(status)
    status.add_argument("--campaign-id", required=True)
    status.set_defaults(handler=cmd_status)
    for name, handler in (("m7-inspect", cmd_m7_inspect), ("m7-run", cmd_m7_run)):
        command = commands.add_parser(
            name,
            help=(
                "Verify all campaign trials"
                if name == "m7-inspect"
                else "Replay the exact sealed campaign inputs"
            ),
        )
        _ledger_arguments(command)
        command.add_argument("--campaign-id", required=True)
        command.add_argument(
            "--bundle", action="append", required=True, help="Each sealed M6 evidence directory"
        )
        command.add_argument(
            "--artifact", action="append", required=True, help="Each original StrategyArtifact JSON"
        )
        command.set_defaults(handler=handler)
        if name == "m7-run":
            for argument in (
                "protocol",
                "snapshot-store",
                "data-audit-ledger",
                "policy",
                "selected-trial-id",
                "out",
            ):
                command.add_argument(f"--{argument}", required=True)
            command.set_defaults(run_mode="demo")
    return parser


def main(argv=None):
    try:
        args = build_parser().parse_args(argv)
        result = args.handler(args)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(
            json.dumps(
                {
                    "status": "BLOCKED",
                    "error": redact_secrets(str(exc)),
                    "promotion_allowed": False,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
