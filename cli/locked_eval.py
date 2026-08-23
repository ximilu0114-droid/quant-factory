"""Path-free verification of an owner request and independent-evaluator receipt."""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.locked_evaluator import (
    LockedEvaluationContractError,
    LockedEvaluationTrustPolicy,
    locked_evaluation_receipt_from_dict,
    signed_locked_evaluation_request_from_dict,
    verify_locked_evaluation_receipt,
    verify_signed_locked_evaluation_request,
)

_MAX_CONTRACT_BYTES = 8 * 1024 * 1024


def _read_regular(path: str | Path, *, label: str, maximum: int) -> bytes:
    candidate = Path(path).expanduser().absolute()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(candidate, flags)
    except OSError as exc:
        raise LockedEvaluationContractError(f"{label} 无法安全读取") from exc
    payload = bytearray()
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise LockedEvaluationContractError(f"{label} 必须是单链接普通文件")
        if before.st_size > maximum:
            raise LockedEvaluationContractError(f"{label} 超过大小上限")
        while True:
            chunk = os.read(descriptor, min(1024 * 1024, maximum + 1 - len(payload)))
            if not chunk:
                break
            payload.extend(chunk)
            if len(payload) > maximum:
                raise LockedEvaluationContractError(f"{label} 超过大小上限")
        after = os.fstat(descriptor)
        identity = lambda item: (
            item.st_dev,
            item.st_ino,
            item.st_size,
            item.st_mtime_ns,
            stat.S_IMODE(item.st_mode),
        )
        if identity(before) != identity(after) or len(payload) != after.st_size:
            raise LockedEvaluationContractError(f"{label} 读取期间发生变化")
        return bytes(payload)
    finally:
        os.close(descriptor)


def _json_object(path: str | Path, *, label: str) -> dict[str, object]:
    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise LockedEvaluationContractError(f"{label} JSON 含重复 key")
            result[key] = value
        return result

    try:
        value = json.loads(
            _read_regular(path, label=label, maximum=_MAX_CONTRACT_BYTES),
            object_pairs_hook=unique_object,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LockedEvaluationContractError(f"{label} 不是规范 JSON") from exc
    if not isinstance(value, dict):
        raise LockedEvaluationContractError(f"{label} 必须是 JSON object")
    return value


def cmd_verify_chain(args: argparse.Namespace) -> None:
    signed = signed_locked_evaluation_request_from_dict(
        _json_object(args.signed_request, label="signed request")
    )
    owner_key = _read_regular(
        args.owner_public_key,
        label="owner public key",
        maximum=32,
    )
    if len(owner_key) != 32:
        raise LockedEvaluationContractError("owner public key 必须是 32-byte raw Ed25519")
    request = verify_signed_locked_evaluation_request(
        signed,
        trust_policy=LockedEvaluationTrustPolicy({args.owner_key_id: owner_key}),
    )
    receipt = locked_evaluation_receipt_from_dict(
        _json_object(args.receipt, label="evaluator receipt")
    )
    evaluator_key = _read_regular(
        args.evaluator_public_key,
        label="evaluator public key",
        maximum=32,
    )
    if len(evaluator_key) != 32:
        raise LockedEvaluationContractError("evaluator public key 必须是 32-byte raw Ed25519")
    verify_locked_evaluation_receipt(
        receipt,
        evaluator_public_key=evaluator_key,
        expected_request=request,
    )
    print(
        json.dumps(
            {
                "status": "VERIFIED",
                "request_hash": request.request_hash,
                "reservation_id": request.reservation_id,
                "candidate_id": request.candidate_id,
                "protocol_hash": request.protocol_hash,
                "snapshot_id": request.snapshot_id,
                "locked_manifest_hash": request.locked_manifest_hash,
                "candidate_package_hash": receipt.candidate_package_hash,
                "decision_policy_hash": receipt.decision_policy_hash,
                "evaluator_identity_hash": receipt.evaluator_identity_hash,
                "evaluator_environment_hash": receipt.evaluator_environment_hash,
                "outcome_status": receipt.outcome.status.value,
                "outcome_hash": receipt.outcome.outcome_hash,
                "credential_consumption_hash": receipt.credential_consumption_hash,
                "locked_vault_audit_head_hash": receipt.locked_vault_audit_head_hash,
                "receipt_hash": receipt.receipt_hash,
            },
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QuantFactory locked-OOS 签名链只读复验")
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify = subparsers.add_parser(
        "verify-chain",
        help="同时复验 owner request、evaluator receipt 及它们的身份绑定",
    )
    verify.add_argument("--signed-request", required=True)
    verify.add_argument("--owner-key-id", required=True)
    verify.add_argument("--owner-public-key", required=True, help="32-byte raw Ed25519 公钥")
    verify.add_argument("--receipt", required=True)
    verify.add_argument(
        "--evaluator-public-key",
        required=True,
        help="32-byte raw Ed25519 公钥",
    )
    verify.set_defaults(func=cmd_verify_chain)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        args.func(args)
    except (LockedEvaluationContractError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] locked evaluator 链校验失败: {exc}") from None


if __name__ == "__main__":
    main()
