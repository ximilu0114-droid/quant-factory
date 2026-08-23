"""Create an immutable M9 wheel-install/evidence-reconstruction record."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.productization import CleanReplayError, run_clean_evidence_replay


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "从当前源码构建 wheel/sdist，在新虚拟环境按 uv.lock 安装，并独立重建证据包。"
            "该命令不执行策略，不替代 M3 的完整策略重跑门禁。"
        )
    )
    parser.add_argument("--evidence-bundle", required=True, help="已封存 backtest evidence 目录")
    parser.add_argument(
        "--strategy-artifact", required=True, help="证据绑定的 StrategyArtifact JSON"
    )
    parser.add_argument("--output", required=True, help="create-only clean replay 输出目录")
    parser.add_argument("--python", default="3.11", help="clean venv Python 主次版本，默认 3.11")
    args = parser.parse_args()
    try:
        result = run_clean_evidence_replay(
            source_root=_PROJECT_ROOT,
            evidence_bundle=args.evidence_bundle,
            strategy_artifact=args.strategy_artifact,
            output_dir=args.output,
            python_spec=args.python,
        )
    except CleanReplayError as exc:
        raise SystemExit(f"[BLOCKED] M9 clean replay 失败: {exc}") from None
    print(
        json.dumps(
            {
                "status": result.report.status,
                "scope": "WHEEL_INSTALL_AND_EVIDENCE_RECONSTRUCTION",
                "strategy_reexecution": "NOT_PERFORMED",
                "report_hash": result.report.report_hash,
                "evidence_manifest_hash": result.report.evidence_manifest_hash,
                "reconstruction_hash": result.report.reconstruction_hash,
                "output": str(result.root),
            },
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
