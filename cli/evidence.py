"""Verify a local QuantFactory evidence bundle without executing its strategy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.evaluation.evidence import EvidenceIntegrityError, verify_evidence_bundle
from src.evaluation.reconstruction import reconstruct_backtest_evidence


def cmd_verify(args: argparse.Namespace) -> None:
    try:
        bundle = verify_evidence_bundle(Path(args.path))
    except EvidenceIntegrityError as exc:
        raise SystemExit(f"[BLOCKED] evidence 校验失败: {exc}") from None
    print(
        json.dumps(
            {
                "status": "VERIFIED",
                "run_id": bundle.run_id,
                "manifest_hash": bundle.manifest_hash,
                "replay_hash": bundle.replay_hash,
                "artifact_count": len(bundle.artifacts),
                "credibility": bundle.manifest["credibility"],
                "blockers": bundle.manifest["blockers"],
            },
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


def cmd_reconstruct(args: argparse.Namespace) -> None:
    try:
        result = reconstruct_backtest_evidence(Path(args.path))
    except EvidenceIntegrityError as exc:
        raise SystemExit(f"[BLOCKED] backtest evidence 重建失败: {exc}") from None
    print(
        json.dumps(
            result.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="QuantFactory 证据包校验")
    sub = parser.add_subparsers(dest="command", required=True)
    verify_parser = sub.add_parser("verify", help="复核 manifest 和全部产物哈希")
    verify_parser.add_argument("path", help="证据包目录")
    verify_parser.set_defaults(func=cmd_verify)
    reconstruct_parser = sub.add_parser(
        "reconstruct",
        help="独立重建账户、指标、费用与账本 hash",
    )
    reconstruct_parser.add_argument("path", help="backtest 证据包目录")
    reconstruct_parser.set_defaults(func=cmd_reconstruct)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
