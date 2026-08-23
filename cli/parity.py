"""Compare a sealed local daily account with an independent-platform export."""

from __future__ import annotations

import argparse
import json

from src.evaluation.parity import ParityComparisonError, compare_daily_account_parity


def main() -> None:
    parser = argparse.ArgumentParser(description="QuantFactory 独立平台逐日账户对账")
    parser.add_argument("--evidence", required=True, help="本地已封存 evidence bundle 目录")
    parser.add_argument(
        "--reference-daily",
        required=True,
        help=(
            "独立平台 CSV，字段精确为 date,nav,cash；" "可选第四列 position_value 用于首差异归因"
        ),
    )
    parser.add_argument(
        "--absolute-tolerance",
        required=True,
        type=float,
        help="由用户明确给出的绝对误差上限；平台不设默认值",
    )
    parser.add_argument(
        "--relative-tolerance",
        required=True,
        type=float,
        help="由用户明确给出的相对误差上限；平台不设默认值",
    )
    args = parser.parse_args()
    try:
        result = compare_daily_account_parity(
            args.evidence,
            args.reference_daily,
            absolute_tolerance=args.absolute_tolerance,
            relative_tolerance=args.relative_tolerance,
        )
    except ParityComparisonError as exc:
        raise SystemExit(f"[BLOCKED] parity 输入不可比较: {exc}") from None
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    if result["status"] != "MATCH":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
