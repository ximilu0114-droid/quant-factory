"""Capture a small real TuShare sample without granting research authority."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data_access import DateWindow
from src.research_certification.source_readiness import (
    capture_tushare_readiness,
    sanitized_transport_failure,
)


def main(argv: list[str] | None = None) -> int:
    """Run one explicit route and scope; do not fall back or retry providers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--ts-code", required=True)
    parser.add_argument("--proxy-mode", choices=("system", "direct"), required=True)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args(argv)
    try:
        report = capture_tushare_readiness(
            output_root=args.output_root,
            window=DateWindow(args.start, args.end),
            ts_code=args.ts_code,
            proxy_mode=args.proxy_mode,
            protocol_path=args.protocol,
        )
    except Exception as exc:  # noqa: BLE001 - diagnostic failures must not leak raw payloads
        print(json.dumps(sanitized_transport_failure(exc), ensure_ascii=False))
        return 2
    print(
        json.dumps(
            {
                "status": report["status"],
                "requests_attempted": report["requests_attempted"],
                "proxy_mode": report["proxy_mode"],
                "research_ready": False,
                "report": str((args.output_root / "readiness.json").resolve()),
            },
            ensure_ascii=False,
        )
    )
    return 0 if report["status"] == "LIVE_SAMPLE_CAPTURED_UNCERTIFIED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
