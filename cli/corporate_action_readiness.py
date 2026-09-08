"""Inspect a sealed DEV event window without API or strategy execution."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.data_access import DateWindow, open_runtime_dev_session
from src.data_layer.corporate_action_readiness import (
    DEV_PROVIDER_REPORTED_NET,
    prepare_dev_corporate_actions,
)
from src.data_layer.corporate_action_references import load_reviewed_corporate_references
from src.research_protocol.runtime import authorize_run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-id", required=True)
    parser.add_argument("--snapshot-store", type=Path, required=True)
    parser.add_argument("--audit-ledger", type=Path, required=True)
    parser.add_argument("--history-start", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--index-code", required=True)
    parser.add_argument(
        "--cash-policy", choices=["UNRESOLVED", DEV_PROVIDER_REPORTED_NET], required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviewed-reference-directory", type=Path, action="append", default=[])
    parser.add_argument("--reviewed-reference-manifest", default="references.json")
    parser.add_argument("--reviewed-correction-directory", type=Path)
    parser.add_argument("--reviewed-correction-manifest", default="corrections.json")
    parser.add_argument("--account-class")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; preserve the earlier diagnostic")
    authorization = authorize_run(
        mode="demo", purpose="data_pull", start=args.history_start, end=args.end
    )
    session = open_runtime_dev_session(
        authorization,
        start=args.history_start,
        end=args.end,
        actor="corporate_action_readiness_cli",
        snapshot_id=args.snapshot_id,
        snapshot_store_dir=args.snapshot_store,
        audit_path=args.audit_ledger,
    )
    corrections = ()
    if args.reviewed_correction_directory is not None:
        from src.data_layer.corporate_action_corrections import load_reviewed_corporate_corrections

        corrections = load_reviewed_corporate_corrections(
            args.reviewed_correction_directory, manifest_name=args.reviewed_correction_manifest
        )
    preparation = prepare_dev_corporate_actions(
        session,
        window=DateWindow(args.start, args.end),
        index_code=args.index_code,
        cash_policy=args.cash_policy,
        reviewed_references=tuple(
            item
            for directory in args.reviewed_reference_directory
            for item in load_reviewed_corporate_references(
                directory, manifest_name=args.reviewed_reference_manifest
            )
        ),
        reviewed_corrections=corrections,
        account_class=args.account_class,
    )
    report = preparation.to_dict()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "report_hash",
                    "event_count",
                    "supported_instruction_count",
                    "event_blocker_counts",
                    "complete_dev_schedule",
                    "execution_blockers",
                    "research_ready",
                )
            },
            ensure_ascii=False,
        )
    )
    return 0 if report["complete_dev_schedule"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
