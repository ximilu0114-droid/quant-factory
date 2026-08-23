"""Inspect and administer the local no-order forward-observation ledger."""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from cli._research_gate import add_data_snapshot_args, add_run_gate_args, preflight
from src.data_access import DataAccessDenied, open_runtime_dev_session
from src.forward_validation import (
    ForwardObservationError,
    ForwardObservationLedger,
)
from src.research_protocol import RunPurpose
from src.utils.paths import FORWARD_LEDGER_PATH


def cmd_verify(args: argparse.Namespace) -> None:
    try:
        ledger = ForwardObservationLedger(Path(args.ledger))
        event_count = ledger.verify()
        campaigns = ledger.campaigns()
    except (ForwardObservationError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] forward ledger 校验失败: {exc}") from None
    _print_json(
        {
            "status": "VERIFIED",
            "event_count": event_count,
            "campaign_count": len(campaigns),
            "campaigns": [item.to_dict() for item in campaigns],
        }
    )


def cmd_report(args: argparse.Namespace) -> None:
    try:
        report = ForwardObservationLedger(Path(args.ledger)).report(args.campaign_id)
    except (ForwardObservationError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] forward report 失败: {exc}") from None
    _print_json(report.to_dict())


def cmd_events(args: argparse.Namespace) -> None:
    try:
        events = ForwardObservationLedger(Path(args.ledger)).events(args.campaign_id)
    except (ForwardObservationError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] forward events 读取失败: {exc}") from None
    _print_json(
        {
            "schema_version": "quantfactory.forward-events.v1",
            "campaign_id": args.campaign_id,
            "event_count": len(events),
            "events": list(events),
        }
    )


def cmd_register(args: argparse.Namespace) -> None:
    try:
        campaign = ForwardObservationLedger(Path(args.ledger)).register_campaign(
            actor=args.actor,
            label=args.label,
            candidate_hash=args.candidate_hash,
            strategy_artifact_hash=args.strategy_artifact_hash,
            execution_contract_hash=args.execution_contract_hash,
            simulator_hash=args.simulator_hash,
            cost_config_hash=args.cost_config_hash,
            universe_contract_hash=args.universe_contract_hash,
            benchmark_contract_hash=args.benchmark_contract_hash,
            protocol_hash=args.protocol_hash,
            mode=args.mode,
        )
    except (ForwardObservationError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] forward campaign 注册失败: {exc}") from None
    _print_json(campaign.to_dict())


def cmd_review(args: argparse.Namespace) -> None:
    try:
        review = ForwardObservationLedger(Path(args.ledger)).record_review(
            campaign_id=args.campaign_id,
            target_hash=args.target_hash,
            action=args.action,
            actor=args.actor,
            reason=args.reason,
            anomaly_code=args.anomaly_code,
        )
    except (ForwardObservationError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] forward review 失败: {exc}") from None
    _print_json(review.to_dict())


def cmd_decision(args: argparse.Namespace) -> None:
    authorization = preflight(
        args,
        RunPurpose.FORWARD_VALIDATION,
        start=args.data_start,
        end=args.signal_session,
        research_capable=False,
    )
    payload = _strict_json_object(args.decision_json, label="forward decision")
    expected = {"signals", "target_weights", "theoretical_orders"}
    if set(payload) != expected:
        raise SystemExit(
            "[BLOCKED] forward decision JSON 必须精确包含 "
            "signals/target_weights/theoretical_orders"
        )
    try:
        data_session = open_runtime_dev_session(
            authorization,
            start=args.data_start,
            end=args.signal_session,
            actor=args.actor,
            snapshot_id=args.data_snapshot,
            snapshot_store_dir=args.snapshot_store,
            audit_path=args.data_audit_ledger,
        )
        decision = ForwardObservationLedger(Path(args.ledger)).record_decision(
            campaign_id=args.campaign_id,
            actor=args.actor,
            data_session=data_session,
            signal_session=args.signal_session,
            execution_session=args.execution_session,
            strategy_artifact_hash=args.strategy_artifact_hash,
            signals=payload["signals"],
            target_weights=payload["target_weights"],
            theoretical_orders=payload["theoretical_orders"],
        )
    except (DataAccessDenied, ForwardObservationError, TypeError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] forward decision 固化失败: {exc}") from None
    _print_json(decision.to_dict())


def cmd_replay(args: argparse.Namespace) -> None:
    try:
        ledger = ForwardObservationLedger(Path(args.ledger))
        decision = ledger.decision(args.campaign_id, args.decision_hash)
    except (ForwardObservationError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] forward replay 决策查找失败: {exc}") from None
    m2_ledger = _strict_json_object(args.m2_ledger_json, label="M2 ledger")
    replay_preflight_start = decision.signal_session.isoformat()
    replay_session_start = decision.signal_session
    if m2_ledger.get("schema_version") == "quantfactory.runner-forward-replay.v1":
        snapshot = m2_ledger.get("data_snapshot")
        window = snapshot.get("authorized_window") if isinstance(snapshot, dict) else None
        candidate_start = window.get("start") if isinstance(window, dict) else None
        if not isinstance(candidate_start, str) or not candidate_start:
            raise SystemExit("[BLOCKED] Runner replay 缺少 data_snapshot.authorized_window.start")
        replay_preflight_start = candidate_start
        replay_session_start = candidate_start
    authorization = preflight(
        args,
        RunPurpose.FORWARD_VALIDATION,
        start=replay_preflight_start,
        end=decision.execution_session.isoformat(),
        research_capable=False,
    )
    monitoring = _strict_json_object(args.monitoring_json, label="forward monitoring")
    try:
        data_session = open_runtime_dev_session(
            authorization,
            start=replay_session_start,
            end=decision.execution_session,
            actor=args.actor,
            snapshot_id=args.data_snapshot,
            snapshot_store_dir=args.snapshot_store,
            audit_path=args.data_audit_ledger,
        )
        replay = ledger.record_replay(
            campaign_id=args.campaign_id,
            decision_hash=args.decision_hash,
            actor=args.actor,
            data_session=data_session,
            m2_ledger_payload=m2_ledger,
            monitoring=monitoring,
            anomaly_codes=args.anomaly_code,
            unexplained_ledger_difference_codes=args.unexplained_ledger_difference_code,
        )
    except (DataAccessDenied, ForwardObservationError, TypeError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] forward replay 记录失败: {exc}") from None
    _print_json(replay.to_dict())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QuantFactory 不下单前向观察账本")
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify", help="校验 append-only hash chain")
    verify.add_argument("--ledger", default=str(FORWARD_LEDGER_PATH))
    verify.set_defaults(func=cmd_verify)

    report = sub.add_parser("report", help="输出可选前向观察诊断状态")
    report.add_argument("--campaign-id", required=True)
    report.add_argument("--ledger", default=str(FORWARD_LEDGER_PATH))
    report.set_defaults(func=cmd_report)

    events = sub.add_parser("events", help="输出 campaign 的已校验完整时间线")
    events.add_argument("--campaign-id", required=True)
    events.add_argument("--ledger", default=str(FORWARD_LEDGER_PATH))
    events.set_defaults(func=cmd_events)

    register = sub.add_parser("register", help="注册不可变前向候选 campaign")
    register.add_argument("--actor", required=True)
    register.add_argument("--label", required=True)
    register.add_argument("--candidate-hash", required=True)
    register.add_argument("--strategy-artifact-hash", required=True)
    register.add_argument("--execution-contract-hash", required=True)
    register.add_argument("--simulator-hash", required=True)
    register.add_argument("--cost-config-hash", required=True)
    register.add_argument("--universe-contract-hash", required=True)
    register.add_argument("--benchmark-contract-hash")
    register.add_argument("--protocol-hash", required=True)
    register.add_argument(
        "--mode",
        required=True,
        choices=["LIVE_FORWARD", "HISTORICAL_DRILL"],
    )
    register.add_argument("--ledger", default=str(FORWARD_LEDGER_PATH))
    register.set_defaults(func=cmd_register)

    decision = sub.add_parser("decision", help="用 sealed 数据固化当日信号和次日理论订单")
    decision.add_argument("--campaign-id", required=True)
    decision.add_argument("--actor", required=True)
    decision.add_argument("--data-start", required=True, help="决策输入数据窗口起点")
    decision.add_argument("--signal-session", required=True)
    decision.add_argument("--execution-session", required=True)
    decision.add_argument("--strategy-artifact-hash", required=True)
    decision.add_argument(
        "--decision-json",
        required=True,
        help="精确包含 signals/target_weights/theoretical_orders 的 JSON object",
    )
    decision.add_argument("--ledger", default=str(FORWARD_LEDGER_PATH))
    add_run_gate_args(decision)
    add_data_snapshot_args(decision, required=True)
    decision.set_defaults(func=cmd_decision)

    replay = sub.add_parser("replay", help="用次交易日 sealed 数据绑定 M2 理论成交回放")
    replay.add_argument("--campaign-id", required=True)
    replay.add_argument("--decision-hash", required=True)
    replay.add_argument("--actor", required=True)
    replay.add_argument("--m2-ledger-json", required=True)
    replay.add_argument("--monitoring-json", required=True)
    replay.add_argument("--anomaly-code", action="append", default=[])
    replay.add_argument(
        "--unexplained-ledger-difference-code",
        action="append",
        default=[],
    )
    replay.add_argument("--ledger", default=str(FORWARD_LEDGER_PATH))
    add_run_gate_args(replay)
    add_data_snapshot_args(replay, required=True)
    replay.set_defaults(func=cmd_replay)

    review = sub.add_parser("review", help="追加人工批注/审批/解释")
    review.add_argument("--campaign-id", required=True)
    review.add_argument("--target-hash", required=True)
    review.add_argument(
        "--action",
        required=True,
        choices=["COMMENT", "APPROVE", "REJECT", "FREEZE", "EXPLAIN"],
    )
    review.add_argument("--actor", required=True)
    review.add_argument("--reason", required=True)
    review.add_argument("--anomaly-code")
    review.add_argument("--ledger", default=str(FORWARD_LEDGER_PATH))
    review.set_defaults(func=cmd_review)
    return parser


def _print_json(payload: object) -> None:
    print(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


def _strict_json_object(path: str | Path, *, label: str) -> dict[str, object]:
    """Read one stable, single-link JSON object and reject ambiguous values."""

    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} JSON 含重复 key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise ValueError(f"{label} JSON 禁止非有限数: {value}")

    candidate = Path(path).expanduser().absolute()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(candidate, flags)
    except OSError as exc:
        raise SystemExit(f"[BLOCKED] {label} 无法安全读取") from exc
    try:
        chunks: list[bytes] = []
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise SystemExit(f"[BLOCKED] {label} 必须是单链接普通文件")
            while True:
                chunk = os.read(descriptor, 1024 * 1024)
                if not chunk:
                    break
                chunks.append(chunk)
            after = os.fstat(descriptor)
            identity = lambda item: (
                item.st_dev,
                item.st_ino,
                item.st_size,
                item.st_mtime_ns,
                item.st_ctime_ns,
            )
            payload = b"".join(chunks)
            if identity(before) != identity(after) or len(payload) != after.st_size:
                raise SystemExit(f"[BLOCKED] {label} 读取期间发生变化")
        finally:
            os.close(descriptor)
    except SystemExit:
        raise
    except OSError:
        raise SystemExit(f"[BLOCKED] {label} 无法稳定读取") from None
    try:
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] {label} 不是严格 JSON object: {exc}") from None
    if not isinstance(value, dict):
        raise SystemExit(f"[BLOCKED] {label} 顶层必须是 JSON object")
    return value


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
