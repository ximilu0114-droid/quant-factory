"""Full-market daily history ingestion entry point."""

import argparse

from src.data_layer.market_ingest import run_market_ingest


def main() -> None:
    parser = argparse.ArgumentParser(description="整理全市场 A 股日频行情")
    parser.add_argument("--snapshot-id", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    run_market_ingest(args.snapshot_id, args.start, args.end)


if __name__ == "__main__":
    main()
