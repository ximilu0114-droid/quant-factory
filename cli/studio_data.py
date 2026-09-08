"""Automatic historical-universe discovery followed by atomic data publication."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date, timedelta

from src.utils.paths import UNIVERSE_DIR


def commands(snapshot_id: str, end: date, start: date | None = None) -> list[list[str]]:
    """Use the existing scoped ingestion CLI; never replace a current snapshot."""
    start = start or end - timedelta(days=1095)
    common = ["--run-mode", "demo", "--start", start.isoformat(), "--end", end.isoformat()]
    discovery = UNIVERSE_DIR / f"index-discovery-{snapshot_id}.json"
    base = [sys.executable, "-B", "-m", "cli.data"]
    return [
        [
            *base,
            "discover-index-pool",
            *common,
            "--discovery-id",
            snapshot_id,
            "--index-codes",
            "000300.SH",
            "--output",
            str(discovery),
        ],
        [
            *base,
            "publish-snapshot",
            *common,
            "--snapshot-id",
            snapshot_id,
            "--index-discovery",
            str(discovery),
            "--index-codes",
            "000300.SH",
            "--benchmark-codes",
            "000300.SH",
            "--tables",
            "stock_basic,trade_cal,daily,adj_factor,daily_basic,stk_limit,suspend_d,dividend,index_daily,index_weight",
            "--fields",
            "open,high,low,close,pre_close,volume,amount,adj_factor,up_limit,down_limit",
        ],
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="自动准备沪深 300 历史行情")
    parser.add_argument("--snapshot-id", required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--start", type=date.fromisoformat)
    args = parser.parse_args()
    for command in commands(args.snapshot_id, args.end, args.start):
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
