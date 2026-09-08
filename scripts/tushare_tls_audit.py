"""One no-token TLS probe and one explicitly authorized safe-adapter calendar retry."""

from __future__ import annotations

import argparse
import json
import ssl
import sys
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, build_opener

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.live_api_audit import _safe_json, _tushare_smoke
from src.data_layer.staged_ingest import _NoRedirectHandler, _normalize_tushare_api_url


def _exception_summary(exc: BaseException) -> dict[str, object]:
    """Keep only diagnostic types and SSL reason codes, never exception payloads."""
    chain = []
    seen = set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        record = {"exception_type": type(current).__name__}
        if isinstance(current, ssl.SSLError):
            record["ssl_reason"] = str(getattr(current, "reason", "UNAVAILABLE"))
        chain.append(record)
        reason = getattr(current, "reason", None)
        current = reason if isinstance(reason, BaseException) else current.__cause__
    return {"status": "BLOCKED", "exception_chain": chain}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=False)
    probe_url = "https://api.tushare.pro/"
    report = {
        "schema_version": "quantfactory.tushare-tls-audit.v1",
        "created_at": datetime.now(UTC).isoformat(),
        "no_token_probe_url": probe_url,
        "certificate_verification": True,
        "proxy_configuration_changed": False,
        "redirects_allowed": False,
        "http_downgrade": False,
        "minimax_calls": 0,
        "locked_access": False,
        "snapshot_published": False,
    }
    try:
        opener = build_opener(_NoRedirectHandler())
        with opener.open(Request(probe_url, method="HEAD"), timeout=10) as response:
            report["no_token_probe"] = {
                "status": "TLS_ESTABLISHED",
                "http_status": int(response.getcode()),
            }
    except HTTPError as exc:
        # An HTTP rejection still proves a verified TLS connection was established.
        report["no_token_probe"] = {
            "status": "TLS_ESTABLISHED_HTTP_REJECTED",
            "http_status": int(exc.code),
        }
        exc.close()
    except Exception as exc:  # noqa: BLE001 - preserve sanitized failed connectivity evidence
        report["no_token_probe"] = _exception_summary(exc)
    _safe_json(args.output_root / "no-token-tls.json", report["no_token_probe"])

    from tushare.pro.client import DataApi

    report["configured_safe_https_base"] = _normalize_tushare_api_url(
        getattr(DataApi, "_DataApi__http_url", None)
    )[0]
    report["calendar_adapter_attempts"] = 1
    try:
        report["trade_cal_retry"] = _tushare_smoke()
    except Exception as exc:  # noqa: BLE001 - never output credentials or HTTP payloads
        report["trade_cal_retry"] = _exception_summary(exc)
    _safe_json(args.output_root / "trade-cal-retry.json", report["trade_cal_retry"])
    report["completed_at"] = datetime.now(UTC).isoformat()
    _safe_json(args.output_root / "summary.json", report)
    print(json.dumps({key: report[key] for key in ("no_token_probe", "trade_cal_retry")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
