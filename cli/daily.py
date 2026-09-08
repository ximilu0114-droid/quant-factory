"""Run one daily paper update using the same stored scenario as the Web workbench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.simulation.daily import DailySimulation
from src.simulation.daily_store import DailyStore
from src.utils.paths import FORWARD_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description="每日模拟盘：检查、更新与回放")
    parser.add_argument("--store", type=Path, default=FORWARD_DIR / "daily-paper.sqlite3")
    parser.add_argument("--data-audit-ledger", type=Path, required=True)
    parser.add_argument("--manual", action="store_true")
    parser.add_argument("--tracking-id", required=True)
    args = parser.parse_args()
    result = DailySimulation(DailyStore(args.store), args.data_audit_ledger).run(
        manual=args.manual,
        log=lambda message: print(message, flush=True),
        expected_tracking_id=args.tracking_id,
    )
    print(
        json.dumps(
            {"status": result["status"], "message": result.get("message", "")}, ensure_ascii=False
        )
    )
    return 2 if result["status"] == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
