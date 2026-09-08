"""Read-only verification of M9 export candidates and signed approval receipts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.productization import (
    CleanReplayError,
    CleanStrategyReplayError,
    ExportPackageError,
    verify_clean_replay_artifacts,
    verify_clean_strategy_replay_artifacts,
    verify_export_candidate_package,
)


def cmd_verify(args: argparse.Namespace) -> None:
    try:
        package = verify_export_candidate_package(Path(args.path))
    except ExportPackageError as exc:
        raise SystemExit(f"[BLOCKED] export candidate 校验失败: {exc}") from None
    print(
        json.dumps(
            {
                "status": package.status,
                "export_approved": package.export_approved,
                "candidate_id": package.candidate_id,
                "package_id": package.package_id,
                "manifest_hash": package.manifest_hash,
                "strategy_artifact_hash": package.strategy_artifact_hash,
                "campaign_binding_hash": package.manifest["lifecycle_evidence"][
                    "ENGINEERING_VALID"
                ].get("campaign_binding_hash"),
                "execution_contract_hash": package.execution_contract_hash,
                "known_limitations_hash": package.known_limitations_hash,
                "clean_replay_report_hash": package.clean_replay_report_hash,
                "evidence_bundle_count": len(package.evidence_bundles),
                "file_count": len(package.files),
                "approval_note": (
                    "EXPORT_CANDIDATE 不等于 EXPORT_APPROVED；"
                    "批准必须在外部复核签名的 lifecycle receipt 中另行校验"
                ),
                "order_submission": "NONE",
            },
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


def cmd_verify_clean_replay(args: argparse.Namespace) -> None:
    try:
        result = verify_clean_replay_artifacts(Path(args.path))
    except CleanReplayError as exc:
        raise SystemExit(f"[BLOCKED] clean replay 校验失败: {exc}") from None
    print(
        json.dumps(
            {
                "status": result.report.status,
                "report_hash": result.report.report_hash,
                "evidence_manifest_hash": result.report.evidence_manifest_hash,
                "reconstruction_hash": result.report.reconstruction_hash,
                "replay_scope": result.report.to_dict()["replay_scope"],
                "strategy_reexecution": result.report.to_dict()["strategy_reexecution"],
                "promotion_note": (
                    "该记录只证明 clean venv 中的证据重建；"
                    "完整策略重执行及上游研究门禁仍必须独立通过"
                ),
            },
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


def cmd_verify_clean_strategy_replay(args: argparse.Namespace) -> None:
    try:
        result = verify_clean_strategy_replay_artifacts(Path(args.path))
    except CleanStrategyReplayError as exc:
        raise SystemExit(f"[BLOCKED] full strategy clean replay 校验失败: {exc}") from None
    print(
        json.dumps(
            {
                "status": result.report.status,
                "report_hash": result.report.report_hash,
                "original_evidence_manifest_hash": (result.report.original_evidence_manifest_hash),
                "replayed_evidence_manifest_hash": (result.report.replayed_evidence_manifest_hash),
                "execution_recipe_hash": result.report.execution_recipe_hash,
                "strategy_artifact_hash": result.report.strategy_artifact_hash,
                "data_snapshot_manifest_hash": result.report.data_snapshot_manifest_hash,
                "deterministic_result_match": result.report.deterministic_result_match,
                "replay_scope": "FULL_STRATEGY_REEXECUTION",
                "strategy_reexecution": "PERFORMED",
                "promotion_note": (
                    "该记录证明 clean venv 内安装态全策略重执行；"
                    "具体封存批次的协议/数据证据和 locked OOS 仍须独立通过；"
                    "实盘、前向表现和外部忠实度验证不在项目范围内"
                ),
            },
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="QuantFactory M9 产品化证据校验")
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify_parser = subparsers.add_parser(
        "verify-candidate",
        help="复核导出候选 manifest、嵌套证据、干净复验产物与内容扫描",
    )
    verify_parser.add_argument("path", help="不可变 export candidate 目录")
    verify_parser.set_defaults(func=cmd_verify)
    clean_parser = subparsers.add_parser(
        "verify-clean-replay",
        help="复核 clean venv 安装/证据重建产物；不把它解释为策略重执行",
    )
    clean_parser.add_argument("path", help="不可变 clean replay 目录")
    clean_parser.set_defaults(func=cmd_verify_clean_replay)
    strategy_parser = subparsers.add_parser(
        "verify-clean-strategy-replay",
        help="复核 clean venv 中完整策略重执行与结果指纹比较",
    )
    strategy_parser.add_argument("path", help="不可变 full strategy clean replay 目录")
    strategy_parser.set_defaults(func=cmd_verify_clean_strategy_replay)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
