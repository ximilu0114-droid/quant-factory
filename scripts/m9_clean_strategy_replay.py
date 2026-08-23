"""Build/install the project and fully re-execute one frozen strategy evidence bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.productization import CleanStrategyReplayError, run_clean_strategy_replay


def main() -> None:
    parser = argparse.ArgumentParser(
        description="M9 clean venv 完整 StrategyArtifact 重执行和确定性对比",
    )
    parser.add_argument("--source-root", default=str(_PROJECT_ROOT), help="待构建的源码根")
    parser.add_argument(
        "--evidence", required=True, help="含 execution recipe 的原始 evidence 目录"
    )
    parser.add_argument("--snapshot-store", required=True, help="原始 immutable DEV snapshot store")
    parser.add_argument("--data-audit-ledger", required=True, help="snapshot 发布时的 audit ledger")
    parser.add_argument("--output", required=True, help="create-only full strategy replay 输出目录")
    parser.add_argument("--python", default="3.11", help="clean venv Python 主次版本")
    args = parser.parse_args()
    try:
        result = run_clean_strategy_replay(
            source_root=args.source_root,
            evidence_bundle=args.evidence,
            snapshot_store=args.snapshot_store,
            data_audit_ledger=args.data_audit_ledger,
            output_dir=args.output,
            python_spec=args.python,
        )
    except CleanStrategyReplayError as exc:
        raise SystemExit(f"[BLOCKED] M9 full strategy clean replay 失败: {exc}") from None
    print(
        json.dumps(
            {
                "status": result.report.status,
                "report_hash": result.report.report_hash,
                "execution_recipe_hash": result.report.execution_recipe_hash,
                "strategy_artifact_hash": result.report.strategy_artifact_hash,
                "data_snapshot_manifest_hash": result.report.data_snapshot_manifest_hash,
                "deterministic_result_match": result.report.deterministic_result_match,
                "output": str(result.root),
                "scope": "FULL_STRATEGY_REEXECUTION",
            },
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
