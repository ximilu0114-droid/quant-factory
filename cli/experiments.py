"""Inspect the local append-only experiment registry without exposing prompts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_access import AuditIntegrityError, AuditLedger, default_audit_path
from src.experiments import (
    ExperimentIntegrityError,
    ExperimentRegistry,
    IsolationProofError,
    build_prefreeze_isolation_proof,
)
from src.utils.paths import EXPERIMENT_REGISTRY_PATH


def cmd_verify(args: argparse.Namespace) -> None:
    try:
        registry = ExperimentRegistry(Path(args.registry))
        event_count = registry.verify()
        families = registry.families()
    except (ExperimentIntegrityError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] experiment registry 校验失败: {exc}") from None
    print(
        json.dumps(
            {
                "status": "VERIFIED",
                "event_count": event_count,
                "family_count": len(families),
                "families": [
                    {
                        "family_id": family.family_id,
                        "experiment_type": family.experiment_type,
                        "candidate_count": registry.candidate_count(family.family_id),
                        "attempt_stage_count": registry.attempt_count(family.family_id),
                    }
                    for family in families
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


def cmd_prefreeze_proof(args: argparse.Namespace) -> None:
    """Emit a logical zero-LOCKED proof without exposing experiment payloads."""
    registry_path = Path(args.registry)
    audit_path = Path(args.audit)
    if not registry_path.is_file():
        raise SystemExit("[BLOCKED] experiment registry 不存在")
    if not audit_path.is_file():
        raise SystemExit("[BLOCKED] data access audit 不存在")
    try:
        proof = build_prefreeze_isolation_proof(
            experiment_registry=ExperimentRegistry(registry_path),
            data_audit=AuditLedger(audit_path),
            family_id=args.family_id,
            protocol_hash=args.protocol_hash,
            snapshot_id=args.snapshot_id,
        )
    except (
        AuditIntegrityError,
        ExperimentIntegrityError,
        IsolationProofError,
        TypeError,
        ValueError,
    ) as exc:
        raise SystemExit(f"[BLOCKED] pre-freeze isolation proof 失败: {exc}") from None
    print(
        json.dumps(
            proof.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="QuantFactory 实验注册表")
    sub = parser.add_subparsers(dest="command", required=True)
    verify_parser = sub.add_parser("verify", help="校验哈希链并输出脱敏摘要")
    verify_parser.add_argument(
        "--registry",
        default=str(EXPERIMENT_REGISTRY_PATH),
        help="本地 registry.sqlite3 路径",
    )
    verify_parser.set_defaults(func=cmd_verify)
    proof_parser = sub.add_parser(
        "prefreeze-proof",
        help="校验候选冻结前的逻辑零 LOCKED 访问证明",
    )
    proof_parser.add_argument("--family-id", required=True)
    proof_parser.add_argument("--protocol-hash", required=True)
    proof_parser.add_argument("--snapshot-id", required=True)
    proof_parser.add_argument(
        "--registry",
        default=str(EXPERIMENT_REGISTRY_PATH),
        help="本地 registry.sqlite3 路径",
    )
    proof_parser.add_argument(
        "--audit",
        default=str(default_audit_path()),
        help="本地 data_access.sqlite3 路径",
    )
    proof_parser.set_defaults(func=cmd_prefreeze_proof)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
