"""One authorized live API smoke and one fixed DEMO replay; never optimize or seal data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

from loguru import logger

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from cli.generate import _backtest_strategy, _open_backtest_session
from src.backtest.core_contract import CORE_EXECUTION_CONTRACT
from src.data_layer.staged_ingest import _open_environment_client
from src.data_layer.tushare_policy import TushareEndpoint, assert_tushare_endpoint_allowed
from src.data_layer.universe import load_universe_from_csv
from src.evaluation.metrics import compute_metrics
from src.evaluation.reports.html_report import render_html_report
from src.research_protocol.runtime import authorize_run
from src.strategy_factory.generator import generate_strategy, save_strategy_artifact
from src.strategy_factory.llm_client import LLMClient, create_client
from src.utils.redaction import redact_secrets
from src.web.services.data_admin import _token

REQUEST = (
    "这是固定的工程连通性测试，不进行寻优。请生成20交易日动量因子表达式，"
    "只使用$close与Ref($close,20)，因子为20会话价格变化率。"
    "max_signal_lookback_sessions=20，信号close、执行next_open，"
    "每5会话调仓，selection_count=5，max_holding_sessions=null。"
    "不读取文件、网络、未来数据，不根据任何回测表现修改策略。"
)
START = "2024-01-02"
END = "2024-01-31"
INITIAL_CASH = 1_000_000.0  # Existing CLI smoke/default scenario, not a research risk decision.


def _safe_json(path: Path, payload: object) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    # Generated code/ids are not allowed to contain any configured credential.
    if redact_secrets(encoded) != encoded:
        raise RuntimeError("Output contains a credential-like value; refused to persist")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


class _OneRequestClient(LLMClient):
    """Use the real configured client; forbid generator validation-repair API calls."""

    def __init__(self, client):
        self.client = client
        self.backend = client.backend
        self.model = client.model
        self.requests = 0
        self.response_summary = {}

    def is_available(self):
        return self.client.is_available()

    def chat(self, *args, **kwargs):
        if self.requests:
            raise RuntimeError("Single-initial-request audit forbids a repair API call")
        self.requests += 1
        response = self.client.chat(*args, **kwargs)
        self.response_summary = {
            "backend": response.backend,
            "model": response.model,
            "response_sha256": hashlib.sha256(response.content.encode("utf-8")).hexdigest(),
            "response_characters": len(response.content),
            "usage": response.usage,
            "sdk_response_received": True,
        }
        return response


def _tushare_smoke() -> dict[str, object]:
    token = _token()  # Reuse the existing env/.env loader, without printing its return value.
    if not token:
        return {"status": "BLOCKED", "TUSHARE_TOKEN": False}
    # Only this audit process receives the secret; no .env/settings file is written.
    os.environ.setdefault("TUSHARE_TOKEN", token)
    token = ""
    endpoint = TushareEndpoint.TRADE_CAL
    permission = assert_tushare_endpoint_allowed(endpoint)
    params = {
        "exchange": "SSE",
        "start_date": "20240102",
        "end_date": "20240103",
        "is_open": "1",
        "fields": "exchange,cal_date,is_open,pretrade_date",
    }
    captured = _open_environment_client().request(endpoint, params=params)
    expected = {"20240102", "20240103"}
    observed = set(captured.frame["cal_date"].astype(str))
    if observed != expected or len(captured.frame) != 2:
        raise RuntimeError("trade_cal returned an unexpected fixed smoke calendar")
    return {
        "status": "LIVE_RESPONSE_VALIDATED",
        "provider": "Tushare",
        "endpoint": endpoint.value,
        "permission": str(permission),
        "params": params,
        "http_status": captured.status_code,
        "rows": len(captured.frame),
        "calendar": sorted(observed),
        "response_sha256": hashlib.sha256(captured.body).hexdigest(),
        "request_sha256": captured.request_hash,
        "https_only": True,
        "redirects_allowed": False,
        "project_rate_limiter": True,
        "snapshot_published": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--snapshot-id", required=True)
    parser.add_argument("--snapshot-store", required=True, type=Path)
    parser.add_argument("--data-audit-ledger", required=True, type=Path)
    parser.add_argument("--pool", required=True, type=Path)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=False)
    logger.remove()
    log = (args.output_root / "run.log").open("x", encoding="utf-8")
    logger.add(lambda message: log.write(redact_secrets(str(message))), level="INFO")
    report = {
        "schema_version": "quantfactory.authorized-live-api-audit.v1",
        "started_at": datetime.now(UTC).isoformat(),
        "research_ready": False,
        "credibility": "DEMO_UNVERIFIED",
        "optimization_performed": False,
        "source_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "primary_sources": [
            "https://platform.minimaxi.com/docs/api-reference/text-openai-api",
            "https://tushare.pro/document/2?doc_id=26",
        ],
    }
    authorization = authorize_run(mode="demo", purpose="generate", start=START, end=END)
    report["authorization"] = authorization.to_dict()
    _safe_json(
        args.output_root / "initial-request.json",
        {
            "request": REQUEST,
            "form": "expr",
            "selection_limit": 5,
            "scenario": {
                "start": START,
                "end": END,
                "initial_cash": INITIAL_CASH,
                "pool_sha256": hashlib.sha256(args.pool.read_bytes()).hexdigest(),
                "execution_contract": CORE_EXECUTION_CONTRACT.to_dict(),
            },
            "one_initial_client_request_only": True,
            "no_generation_repair_api_calls": True,
        },
    )
    try:
        report["tushare"] = _tushare_smoke()
    except Exception as exc:  # noqa: BLE001 - provider types vary, secrets must stay hidden.
        report["tushare"] = {"status": "BLOCKED", "reason": redact_secrets(exc)}
    _safe_json(args.output_root / "tushare.json", report["tushare"])

    client = None
    try:
        real_client = create_client("minimax")
        base = urlparse(real_client.base_url)
        if base.scheme != "https" or base.hostname not in {"api.minimaxi.com", "api.minimax.cn"}:
            raise RuntimeError("Configured MiniMax endpoint is outside the official HTTPS hosts")
        client = _OneRequestClient(real_client)
        generated = generate_strategy(
            REQUEST, form="expr", backend="minimax", top_n=5, client=client
        )
        report["minimax"] = {
            "status": "VALIDATED_ARTIFACT" if generated.validation.ok else "BLOCKED",
            "backend": generated.backend,
            "model": generated.model,
            "initial_client_requests": client.requests,
            "sdk_transport_retries": "existing SDK default; no strategy-repair network call",
            "validation_ok": generated.validation.ok,
            "validation_reason": redact_secrets(generated.error),
            **client.response_summary,
        }
        if generated.artifact is None or generated.strategy is None or not generated.validation.ok:
            report["backtest"] = {"status": "NOT_STARTED", "reason": "artifact_validation_failed"}
        else:
            # Validate secret absence before invoking the existing immutable artifact writer.
            _safe_json(args.output_root / "artifact-identity.json", generated.artifact.to_dict())
            artifact_dir = save_strategy_artifact(generated, args.output_root / "artifacts")
            report["minimax"]["artifact_hash"] = generated.artifact.artifact_hash
            report["minimax"]["artifact_directory"] = str(
                artifact_dir.relative_to(args.output_root)
            )
            report["minimax"]["contract"] = generated.artifact.contract.to_dict()
            _safe_json(args.output_root / "minimax.json", report["minimax"])
            try:
                session = _open_backtest_session(
                    authorization,
                    start=START,
                    end=END,
                    actor="audit.live_api",
                    snapshot_id=args.snapshot_id,
                    snapshot_store_dir=args.snapshot_store,
                    audit_path=args.data_audit_ledger,
                )
                pool = load_universe_from_csv(args.pool)
                result = _backtest_strategy(
                    generated.strategy,
                    pool,
                    START,
                    END,
                    INITIAL_CASH,
                    CORE_EXECUTION_CONTRACT.slippage_rate,
                    data_session=session,
                )
                result.daily.to_csv(args.output_root / "daily.csv", index_label="date")
                _safe_json(args.output_root / "ledger.json", result.ledger_payload)
                html = render_html_report(
                    result.daily["nav"],
                    result.trades,
                    result.holdings,
                    compute_metrics(result.daily["nav"], trades=result.trades),
                    strategy_name="LIVE MiniMax single-request DEMO audit",
                    start_date=START,
                    end_date=END,
                    orders=result.orders,
                    corporate_actions=result.corporate_actions,
                    assumptions={"credibility": "DEMO_UNVERIFIED", "research_ready": False},
                )
                with (args.output_root / "backtest.html").open("x", encoding="utf-8") as stream:
                    stream.write(redact_secrets(html))
                report["backtest"] = {
                    "status": "EXECUTED_DEMO",
                    "snapshot_id": args.snapshot_id,
                    "data_session": session.to_manifest_dict(),
                    "n_days": result.n_days,
                    "n_trades": result.n_trades,
                    "final_value": result.final_value,
                    "ledger_hash": result.ledger_hash,
                    "accounting_invariant_passed": bool(
                        result.daily["accounting_invariant_passed"].all()
                    ),
                    "limitations": [
                        "Static existing smoke pool; not a certified point-in-time universe",
                        "Existing snapshot remains uncertified; no source facts inferred",
                        "No benchmark or strategy-profitability conclusion",
                        "No optimization, campaign promotion, locked OOS or production authorization",
                    ],
                }
            except Exception as exc:  # noqa: BLE001 - preserve a failed closed DEMO as evidence.
                report["backtest"] = {"status": "BLOCKED", "reason": redact_secrets(exc)}
    except Exception as exc:  # noqa: BLE001 - one real-provider failure is a valid audit result.
        report["minimax"] = {
            "status": "BLOCKED",
            "reason": redact_secrets(exc),
            "initial_client_requests": client.requests if client else 0,
        }
        report["backtest"] = {"status": "NOT_STARTED", "reason": "generation_failed"}
    report["completed_at"] = datetime.now(UTC).isoformat()
    _safe_json(args.output_root / "summary.json", report)
    log.flush()
    log.close()
    print(
        json.dumps(
            {key: report[key]["status"] for key in ("tushare", "minimax", "backtest")},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
