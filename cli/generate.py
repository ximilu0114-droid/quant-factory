"""AI 策略生成 CLI。

用法:
    # 单个生成
    python -m cli.generate one --request "动量策略" --form func

    # 批量生成 + 回测
    python -m cli.generate batch --requests-json prompts.json --backend mock --top 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 让 `from src.xxx import ...` 能工作
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from loguru import logger

from cli._research_gate import (
    add_data_snapshot_args,
    add_run_gate_args,
    manifest_payload,
    preflight,
)
from src.backtest.core_contract import CORE_EXECUTION_CONTRACT
from src.backtest.costs import CostConfig
from src.backtest.file_exchange import FileFeatureExchange
from src.backtest.runner import DailyBacktestRunner
from src.data_access import DevDataSession, open_runtime_dev_session
from src.data_layer.index_universe import (
    PointInTimeIndexUniverse,
    load_point_in_time_index_universe,
)
from src.data_layer.universe import (
    get_default_universe,
    load_universe_from_csv,
)
from src.research_protocol import RunAuthorization, RunPurpose
from src.strategy_factory.generator import (
    generate_batch,
    generate_strategy,
    save_strategy_artifact,
)
from src.utils.paths import DEV_SNAPSHOTS_DIR, REPORTS_DIR


def _setup_logger():
    logger.remove()
    logger.add(
        sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | {level} | {message}"
    )


def _open_backtest_session(
    authorization: RunAuthorization,
    *,
    start: str,
    end: str,
    actor: str,
    snapshot_id: str | None = None,
    snapshot_store_dir: str | Path = DEV_SNAPSHOTS_DIR,
    audit_path: str | Path | None = None,
) -> DevDataSession:
    """Open one run-scoped session covering the established 365-day warm-up."""
    import pandas as pd

    history_start = (pd.Timestamp(start) - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    return open_runtime_dev_session(
        authorization,
        start=history_start,
        end=end,
        actor=actor,
        snapshot_id=snapshot_id,
        snapshot_store_dir=snapshot_store_dir,
        audit_path=audit_path,
    )


def _backtest_strategy(
    strategy,
    pool,
    start,
    end,
    init_cash,
    slippage,
    *,
    data_session,
    point_in_time_universe: PointInTimeIndexUniverse | None = None,
):
    """跑一次回测，返回 result。参数与 cli/backtest.py 的默认值保持一致。"""
    import pandas as pd

    history_start = (pd.Timestamp(start) - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    ex = FileFeatureExchange(
        codes=pool,
        start_time=start,
        end_time=end,
        data_session=data_session,
        history_start_time=history_start,
        deal_price=("$open", "$open"),
        # open_cost/close_cost 是 Qlib Exchange 遗留参数，实际成本由 CostConfig 计算。
        open_cost=0.0003,
        close_cost=0.0013,
        unknown_st_policy=CORE_EXECUTION_CONTRACT.unknown_st_policy,
    )
    cost_cfg = CostConfig(
        commission_rate=0.00015,
        commission_min=5.0,
        stamp_tax_mode="historical",
        stamp_tax_rate=0.001,
        transfer_fee_mode="historical",
        transfer_fee_rate=0.00001,
        slippage_rate=slippage,
        trade_unit=100,
        volume_participation=0.10,
    )
    runner = DailyBacktestRunner(
        exchange=ex,
        strategy=strategy,
        init_cash=init_cash,
        cost_cfg=cost_cfg,
        start_date=start,
        end_date=end,
        use_adjusted_signal_prices=True,
        corporate_action_mode=CORE_EXECUTION_CONTRACT.corporate_action_mode,
        point_in_time_universe=point_in_time_universe,
    )
    return runner.run()


def _validate_backtest_universe_args(args) -> None:
    index_code = getattr(args, "index_universe", None)
    pool_path = getattr(args, "pool", None)
    if index_code and pool_path:
        raise SystemExit("--pool 与 --index-universe 不能同时使用")
    if (index_code or pool_path) and not args.backtest:
        raise SystemExit("--pool/--index-universe 仅在同时使用 --backtest 时生效")
    if index_code and not getattr(args, "data_snapshot", None):
        raise SystemExit("--index-universe 必须同时指定 --data-snapshot")


def _resolve_backtest_universe(
    args,
    data_session: DevDataSession,
) -> tuple[list[str], PointInTimeIndexUniverse | None]:
    index_code = getattr(args, "index_universe", None)
    if index_code:
        universe = load_point_in_time_index_universe(data_session, index_code)
        return sorted(universe.members_between(args.start, args.end)), universe
    pool_path = getattr(args, "pool", None)
    return (load_universe_from_csv(pool_path) if pool_path else get_default_universe()), None


def cmd_one(args):
    authorization = preflight(
        args,
        RunPurpose.GENERATE,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    _setup_logger()
    _validate_backtest_universe_args(args)
    if getattr(args, "data_snapshot", None) and not args.backtest:
        raise SystemExit("--data-snapshot 仅在同时使用 --backtest 时生效")
    pool = None
    data_session = None
    point_in_time_universe = None
    if args.backtest:
        data_session = _open_backtest_session(
            authorization,
            start=args.start,
            end=args.end,
            actor="cli.generate.one",
            snapshot_id=getattr(args, "data_snapshot", None),
            snapshot_store_dir=getattr(args, "snapshot_store", DEV_SNAPSHOTS_DIR),
            audit_path=getattr(args, "data_audit_ledger", None),
        )
        pool, point_in_time_universe = _resolve_backtest_universe(args, data_session)
    r = generate_strategy(args.request, form=args.form, backend=args.backend, top_n=args.top_n)
    print("\n=== 生成的策略 ===")
    print(f"形态: {r.form}")
    print(f"Backend: {r.backend} / {r.model}")
    print(f"校验: {'✅ OK' if r.validation.ok else '❌ ' + r.error}")
    if r.artifact is not None:
        print(f"Artifact: {r.artifact.artifact_hash} " f"[{r.artifact.credibility}]")
        print(
            "策略契约: "
            + json.dumps(r.artifact.contract.to_dict(), ensure_ascii=False, sort_keys=True)
        )
    print(f"\n代码:\n{r.code[:1000]}{'...' if len(r.code) > 1000 else ''}")
    if r.strategy is None:
        return

    if args.save:
        artifact_dir = save_strategy_artifact(r, REPORTS_DIR / "generate" / "artifacts")
        print(f"\n📁 StrategyArtifact: {artifact_dir}")

    if args.backtest:
        assert pool is not None and data_session is not None
        result = _backtest_strategy(
            r.strategy,
            pool,
            args.start,
            args.end,
            args.cash,
            args.slippage,
            data_session=data_session,
            point_in_time_universe=point_in_time_universe,
        )
        print("\n=== 回测结果 ===")
        print(
            f"区间: {result.start_date.strftime('%Y-%m-%d')} ~ {result.end_date.strftime('%Y-%m-%d')}"
        )
        print(f"初始资金: {result.init_cash:,.0f}")
        print(f"终值: {result.final_value:,.0f}")
        print(f"总收益: {result.total_return*100:.2f}%")
        print(f"年化: {result.annual_return*100:.2f}%")
        print(f"最大回撤: {result.max_drawdown*100:.2f}%")
        print(f"夏普: {result.sharpe:.2f}")
        print(f"交易: {result.n_trades} 笔")
        print(f"账户流水哈希: {result.ledger_hash}")


def cmd_batch(args):
    authorization = preflight(
        args,
        RunPurpose.GENERATE,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    _setup_logger()
    _validate_backtest_universe_args(args)
    if getattr(args, "data_snapshot", None) and not args.backtest:
        raise SystemExit("--data-snapshot 仅在同时使用 --backtest 时生效")
    pool = None
    data_session = None
    point_in_time_universe = None
    if args.backtest:
        data_session = _open_backtest_session(
            authorization,
            start=args.start,
            end=args.end,
            actor="cli.generate.batch",
            snapshot_id=getattr(args, "data_snapshot", None),
            snapshot_store_dir=getattr(args, "snapshot_store", DEV_SNAPSHOTS_DIR),
            audit_path=getattr(args, "data_audit_ledger", None),
        )
        pool, point_in_time_universe = _resolve_backtest_universe(args, data_session)
    # 加载请求
    if args.requests_json:
        data = json.loads(Path(args.requests_json).read_text(encoding="utf-8"))
        # 期望格式：list of {request, form}
        user_requests = [(item["request"], item.get("form", "func")) for item in data]
    else:
        user_requests = [(r, f) for r, f in zip(args.requests, args.forms or [])]
        # 补全 form
        if not args.forms or len(args.forms) < len(args.requests):
            user_requests = [(r, "func") for r in args.requests]

    logger.info(f"批量生成 {len(user_requests)} 个策略")
    results = generate_batch(user_requests, backend=args.backend, top_n=args.top_n)

    print("\n=== 批量结果 ===")
    summary = []
    for i, r in enumerate(results):
        status = "✅" if r.strategy is not None else "❌"
        print(f"  [{i+1}] {status} [{r.form}] {r.user_request[:40]}")
        if r.error:
            print(f"      错误: {r.error[:100]}")
        summary.append(
            {
                "idx": i,
                "form": r.form,
                "request": r.user_request,
                "ok": r.strategy is not None,
                "error": r.error,
                "code_preview": r.code[:200],
                "strategy_artifact": r.artifact.to_dict() if r.artifact is not None else None,
            }
        )

    # 跑回测
    if args.backtest:
        assert pool is not None and data_session is not None
        print("\n=== 批量回测 ===")
        for i, r in enumerate(results):
            if r.strategy is None:
                continue
            logger.info(f"回测 #{i+1}: {r.user_request[:40]}")
            try:
                result = _backtest_strategy(
                    r.strategy,
                    pool,
                    args.start,
                    args.end,
                    args.cash,
                    args.slippage,
                    data_session=data_session,
                    point_in_time_universe=point_in_time_universe,
                )
                print(
                    f"  [{i+1}] 总收益 {result.total_return*100:+.2f}%  "
                    f"回撤 {result.max_drawdown*100:.2f}%  "
                    f"夏普 {result.sharpe:.2f}  "
                    f"交易 {result.n_trades}"
                )
                summary[i]["backtest"] = {
                    "total_return": result.total_return,
                    "max_drawdown": result.max_drawdown,
                    "sharpe": result.sharpe,
                    "n_trades": result.n_trades,
                }
            except Exception as e:  # noqa: BLE001 - batch generation isolates failures
                print(f"  [{i+1}] 回测失败: {e}")

    # 保存 summary
    if args.save:
        filename = (
            f"generate_{Path(args.requests_json).stem if args.requests_json else 'batch'}.json"
        )
        out = REPORTS_DIR / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_context": manifest_payload(
                authorization,
                extra=(
                    {
                        "data_snapshot": data_session.to_manifest_dict(),
                        "universe": (
                            point_in_time_universe.diagnostics()
                            if point_in_time_universe is not None
                            else {"mode": "static_pool"}
                        ),
                    }
                    if data_session is not None
                    else None
                ),
            ),
            "results": summary,
        }
        out.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        print(f"\n📁 摘要: {out}")


def main():
    parser = argparse.ArgumentParser(description="AI 策略生成 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_one = sub.add_parser("one", help="生成单个策略")
    add_run_gate_args(p_one)
    add_data_snapshot_args(p_one)
    p_one.add_argument("--request", required=True, help="策略需求（中文）")
    p_one.add_argument("--form", default="func", choices=["expr", "func", "class"])
    p_one.add_argument("--backend", default="mock")
    p_one.add_argument("--top-n", type=int, default=5)
    p_one.add_argument("--backtest", action="store_true")
    one_universe = p_one.add_mutually_exclusive_group()
    one_universe.add_argument("--pool", default=None, help="固定股票池 CSV")
    one_universe.add_argument(
        "--index-universe",
        default=None,
        help="sealed snapshot 中的历史指数成分（如 000300.SH）",
    )
    p_one.add_argument("--start", default="2024-01-02")
    p_one.add_argument("--end", default="2024-12-31")
    p_one.add_argument("--cash", type=float, default=1_000_000)
    p_one.add_argument("--slippage", type=float, default=0.001)
    p_one.add_argument("--save", action="store_true", help="原子保存不可变 StrategyArtifact")
    p_one.set_defaults(func=cmd_one)

    p_batch = sub.add_parser("batch", help="批量生成 + 回测")
    add_run_gate_args(p_batch)
    add_data_snapshot_args(p_batch)
    p_batch.add_argument("--requests-json", help="JSON 文件路径（list of {request, form}）")
    p_batch.add_argument("--requests", nargs="*", help="多个需求（--forms 对应）")
    p_batch.add_argument("--forms", nargs="*", choices=["expr", "func", "class"])
    p_batch.add_argument("--backend", default="mock")
    p_batch.add_argument("--top-n", type=int, default=5)
    p_batch.add_argument("--backtest", action="store_true")
    batch_universe = p_batch.add_mutually_exclusive_group()
    batch_universe.add_argument("--pool", default=None, help="固定股票池 CSV")
    batch_universe.add_argument(
        "--index-universe",
        default=None,
        help="sealed snapshot 中的历史指数成分（如 000300.SH）",
    )
    p_batch.add_argument("--start", default="2024-01-02")
    p_batch.add_argument("--end", default="2024-12-31")
    p_batch.add_argument("--cash", type=float, default=1_000_000)
    p_batch.add_argument("--slippage", type=float, default=0.001)
    p_batch.add_argument("--save", action="store_true")
    p_batch.set_defaults(func=cmd_batch)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
