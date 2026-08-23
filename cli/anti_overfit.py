"""P5 反过拟合 CLI。

用法:
    # Quick 模式：只跑 P5.1 + P5.2（快，~2 分钟）
    python -m cli.anti_overfit run \\
        --strategy double_ma \\
        --pool data/universe/default.csv \\
        --start 2023-01-02 --end 2025-12-31 \\
        --quick

    # Full 模式：跑 6 道防线（~5-10 分钟）
    python -m cli.anti_overfit run \\
        --strategy double_ma \\
        --pool data/universe/default.csv \\
        --start 2023-01-02 --end 2025-12-31 \\
        --full

    # 跑多策略家族 Holm 检验
    python -m cli.anti_overfit holm \\
        --input reports/anti_overfit/multi/results.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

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
from src.anti_overfit.capacity import PoolLiquidity
from src.anti_overfit.orchestrator import run_full_anti_overfit
from src.anti_overfit.robustness import ParamSpec
from src.anti_overfit.stats_test import holm_bonferroni
from src.data_access import DevDataSession, open_runtime_dev_session
from src.data_layer.index_universe import (
    PointInTimeIndexUniverse,
    load_point_in_time_index_universe,
)
from src.data_layer.universe import get_default_universe, load_universe_from_csv
from src.research_protocol import RunAuthorization, RunPurpose
from src.strategy_factory.registry.baselines.double_ma import DoubleMAStrategy
from src.utils.paths import BACKTEST_REPORTS_DIR, DEV_SNAPSHOTS_DIR

_STRATEGY_REGISTRY = {
    "double_ma": (DoubleMAStrategy, {"short_window": 5, "long_window": 20}),
}
_ANTI_OVERFIT_WARMUP_DAYS = 120


def _setup_logger():
    logger.remove()
    logger.add(
        sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | {level} | {message}"
    )


def _resolve_pool(args) -> list[str]:
    if args.pool:
        return load_universe_from_csv(args.pool)
    return get_default_universe()


def _validate_universe_args(args) -> None:
    index_code = getattr(args, "index_universe", None)
    if index_code and getattr(args, "pool", None):
        raise SystemExit("--pool 与 --index-universe 不能同时使用")
    if index_code and not getattr(args, "data_snapshot", None):
        raise SystemExit("--index-universe 必须同时指定 --data-snapshot")


def _resolve_anti_overfit_universe(
    args,
    data_session: DevDataSession,
) -> tuple[list[str], PointInTimeIndexUniverse | None]:
    index_code = getattr(args, "index_universe", None)
    if index_code:
        universe = load_point_in_time_index_universe(data_session, index_code)
        return sorted(universe.members_between(args.start, args.end)), universe
    return _resolve_pool(args), None


def _resolve_strategy_factory(args):
    """根据 args.strategy 返回 (factory, default_params) 元组。"""
    if args.strategy not in _STRATEGY_REGISTRY:
        raise SystemExit(f"未知策略: {args.strategy}, 可选: {list(_STRATEGY_REGISTRY.keys())}")
    cls, default_params = _STRATEGY_REGISTRY[args.strategy]
    return cls, default_params


def _parse_params(specs: list[str]) -> dict:
    """解析 --params k1=v1,k2=v2 形式。"""
    out: dict = {}
    for spec in specs:
        for kv in spec.split(","):
            kv = kv.strip()
            if not kv:
                continue
            k, _, v = kv.partition("=")
            if not k or not v:
                raise SystemExit(f"--params 格式错误: {kv!r}, 应为 key=value")
            try:
                v_num: float | int = float(v)
                if v_num.is_integer() and "." not in v:
                    v_num = int(v_num)
            except ValueError:
                v_num = v  # type: ignore[assignment]
            out[k] = v_num
    return out


def _parse_specs(spec_args: list[str]) -> list[ParamSpec]:
    """解析 --spec name=base:low:high[:is_int] 列表。"""
    specs: list[ParamSpec] = []
    for s in spec_args:
        parts = s.split(":")
        if len(parts) < 3:
            raise SystemExit(f"--spec 格式错误: {s!r}, 应为 name=base:low:high[:is_int]")
        name_val = parts[0]
        if "=" not in name_val:
            raise SystemExit(f"--spec 格式错误: {name_val}, 应为 name=value")
        name, _, base_str = name_val.partition("=")
        try:
            base = float(base_str)
            low = float(parts[1])
            high = float(parts[2])
        except ValueError as exc:
            raise SystemExit(f"--spec 数值解析失败: {s!r} ({exc})")
        is_int = len(parts) >= 4 and parts[3].lower() in ("int", "1", "true")
        specs.append(
            ParamSpec(name=name, base_value=base, low_pct=low, high_pct=high, is_int=is_int)
        )
    return specs


def _parse_liquidity(args) -> list[PoolLiquidity] | None:
    """从 --liquidity-csv 读取 pool 流动性。None 表示跳过 P5.5。"""
    if not args.liquidity_csv:
        return None
    csv_path = Path(args.liquidity_csv)
    if not csv_path.exists():
        raise SystemExit(f"--liquidity-csv 文件不存在: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"code", "avg_daily_amount"}
    if not required.issubset(df.columns):
        raise SystemExit(f"--liquidity-csv 需要列 {required}, 实际: {list(df.columns)}")
    return [
        PoolLiquidity(code=row["code"], avg_daily_amount=float(row["avg_daily_amount"]))
        for _, row in df.iterrows()
    ]


def _open_data_session(
    authorization: RunAuthorization,
    *,
    start: str,
    end: str,
    snapshot_id: str | None = None,
    snapshot_store_dir: str | Path = DEV_SNAPSHOTS_DIR,
    audit_path: str | Path | None = None,
) -> DevDataSession:
    """Cover the same fixed history window used by the P5 backtest wrapper."""
    history_start = (pd.Timestamp(start) - pd.Timedelta(days=_ANTI_OVERFIT_WARMUP_DAYS)).strftime(
        "%Y-%m-%d"
    )
    return open_runtime_dev_session(
        authorization,
        start=history_start,
        end=end,
        actor="cli.anti_overfit",
        snapshot_id=snapshot_id,
        snapshot_store_dir=snapshot_store_dir,
        audit_path=audit_path,
    )


async def cmd_run(args):
    """跑一站式反过拟合。"""
    authorization = preflight(
        args,
        RunPurpose.ANTI_OVERFIT,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    _setup_logger()
    import pandas as _pd

    if _pd.Timestamp(args.start) > _pd.Timestamp(args.end):
        raise SystemExit("--start 不能晚于 --end")
    _validate_universe_args(args)

    data_session = _open_data_session(
        authorization,
        start=args.start,
        end=args.end,
        snapshot_id=getattr(args, "data_snapshot", None),
        snapshot_store_dir=getattr(args, "snapshot_store", DEV_SNAPSHOTS_DIR),
        audit_path=getattr(args, "data_audit_ledger", None),
    )

    codes, point_in_time_universe = _resolve_anti_overfit_universe(args, data_session)
    cls, default_params = _resolve_strategy_factory(args)
    user_params = _parse_params(args.params or [])
    base_params = {**default_params, **user_params}
    specs = _parse_specs(args.spec or [])
    pool_liq = _parse_liquidity(args)

    skip_p53 = args.quick
    skip_p55 = (pool_liq is None) or args.quick
    skip_p56 = (not specs) or args.quick
    if args.full:
        skip_p53 = False
        skip_p55 = pool_liq is None
        skip_p56 = not specs

    logger.info(f"股票池: {len(codes)} 只 ({codes[:3]}...)")
    logger.info(f"策略: {args.strategy}, 参数: {base_params}")
    logger.info(f"区间: {args.start} ~ {args.end}")
    logger.info(f"模式: {'full' if args.full else ('quick' if args.quick else 'default')}")
    logger.info(f"  P5.3 CPCV: {'skip' if skip_p53 else 'run'}")
    logger.info(f"  P5.5 Capacity: {'skip' if skip_p55 else 'run'}")
    logger.info(f"  P5.6 Plateau: {'skip' if skip_p56 else 'run'}")

    last_phase = {"name": ""}

    def on_progress(phase: str, info: dict):
        status = info.get("status", "?")
        if status == "running":
            logger.info(f"[{phase}] running ...")
            last_phase["name"] = phase
        elif status == "done":
            extra = ", ".join(f"{k}={v}" for k, v in info.items() if k != "status")
            logger.info(f"[{phase}] done ({extra})")
        elif status == "error":
            logger.error(f"[{phase}] error: {info.get('error')}")

    report = await run_full_anti_overfit(
        strategy_factory=cls,
        strategy_name=args.strategy,
        base_params=base_params,
        pool=codes,
        start=args.start,
        end=args.end,
        data_session=data_session,
        point_in_time_universe=point_in_time_universe,
        pool_liquidity=pool_liq,
        daily_turnover=args.daily_turnover,
        annual_volatility=args.annual_volatility,
        specs=specs if not skip_p56 else None,
        skip_p53=skip_p53,
        skip_p55=skip_p55,
        skip_p56=skip_p56,
        n_windows=args.n_windows,
        n_cpcv_blocks=args.n_cpcv_blocks,
        n_cpcv_k=args.n_cpcv_k,
        n_plateau_samples=args.n_plateau_samples,
        on_progress=on_progress,
    )

    # 输出 JSON
    out_dir = BACKTEST_REPORTS_DIR / "anti_overfit" / args.strategy
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    out_file = out_dir / f"{ts}_{args.start}_{args.end}.json"
    payload = report.to_dict()
    payload["run_context"] = manifest_payload(
        authorization,
        credibility="EXPERIMENTAL",
        extra={
            "data_snapshot": data_session.to_manifest_dict(),
            "universe": (
                point_in_time_universe.diagnostics()
                if point_in_time_universe is not None
                else {"mode": "static_pool"}
            ),
        },
    )
    await asyncio.to_thread(
        out_file.write_text,
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    logger.info(f"报告已保存: {out_file}")

    # 文本摘要
    _print_text_summary(report)


def _print_text_summary(report):
    # PLAN §10 P1：当前 P5 输出必须打 EXPERIMENTAL 标签并禁止晋级。
    # 这条 banner 必须在头部最显眼位置，避免"risk_level=low ⇒ 可实盘"的误读。
    print()
    print("!" * 70)
    print("!  ⚠  EXPERIMENTAL — 当前 P5 反过拟合输出禁止晋级 (PLAN §10 P1)")
    print(f"!  credibility: {report.credibility}  |  promotion_allowed: {report.promotion_allowed}")
    print(f"!  can_promote(): {report.can_promote()}")
    print("!" * 70)
    print("\n" + "=" * 70)
    print(f"  策略: {report.strategy_name}")
    print(f"  区间: {report.start} ~ {report.end}")
    print("=" * 70)
    print(f"  P5.1 三段切分 test 段夏普:   {fmt(report.p51_test_sharpe)}")
    print(f"  P5.2 walk-forward 稳健性:    {fmt(report.p52_robustness)} (n={report.p52_n_windows})")
    print(
        f"  P5.3 CPCV mean / CI_low:    {fmt(report.p53_cpcv_mean)} / {fmt(report.p53_cpcv_ci_low)}"
    )
    print(f"  P5.4 Holm p_adjusted:       {fmt(report.p54_holm_p_adjusted)}")
    if report.p55_recommended_aum is not None:
        print(
            f"  P5.5 推荐 AUM:              {report.p55_recommended_aum/1e6:.1f}M (level={report.p55_risk_level})"
        )
    else:
        print("  P5.5 推荐 AUM:              跳过")
    if report.p56_plateau_ratio is not None:
        print(
            f"  P5.6 参数高原比:            {fmt(report.p56_plateau_ratio)} (rating={report.p56_rating})"
        )
    else:
        print("  P5.6 参数高原比:            跳过")
    print("-" * 70)
    score_emoji = {"low": "✅", "medium": "🟡", "high": "❌"}
    print(
        f"  综合过拟合风险: {report.risk_score:.2f}  "
        f"{score_emoji.get(report.risk_level, '?')}  {report.risk_level.upper()}"
    )
    print("=" * 70)
    if report.risk_notes:
        print("\n  提示:")
        for note in report.risk_notes:
            print(f"    {note}")
    # 尾部再次提醒：不要把 low/medium 当作可实盘结论
    print()
    print("!" * 70)
    print("!  再次提醒：以上所有指标仅供方法调试，禁止据此晋级或实盘")
    print(f"!  credibility={report.credibility}  promotion_allowed={report.promotion_allowed}")
    print("!  具体批次逐项通过 M0–M4 研究证据前 (PLAN §10)，本输出永久标记为实验性")
    print("!" * 70)
    print()


def fmt(x):
    if x is None:
        return "跳过"
    if isinstance(x, float):
        if math.isnan(x):
            return "NaN"
        return f"{x:.3f}"
    return str(x)


def cmd_holm(args):
    """跑多策略家族 Holm 检验。

    输入 JSON 文件应包含 ``strategies: [{name, sharpe, n_obs}, ...]``。
    """
    authorization = preflight(
        args,
        RunPurpose.ANTI_OVERFIT,
        research_capable=False,
    )
    _setup_logger()
    in_path = Path(args.input)
    if not in_path.exists():
        raise SystemExit(f"--input 文件不存在: {in_path}")
    with open(in_path, encoding="utf-8") as f:
        data = json.load(f)
    if "strategies" not in data:
        raise SystemExit("--input 缺少 'strategies' 字段")
    triples = [(s["name"], float(s["sharpe"]), int(s["n_obs"])) for s in data["strategies"]]
    result = holm_bonferroni(triples, alpha=args.alpha)
    logger.info(f"家族内 {result.m} 个策略, alpha={args.alpha}")
    logger.info(f"拒绝 H0 的策略数: {result.n_rejected}")
    print()
    print(
        f"  {'rank':>4}  {'strategy':<20}  {'sharpe':>8}  {'p_raw':>10}  {'p_adj':>10}  {'rejected':>9}"
    )
    print("  " + "-" * 75)
    for t in sorted(result.tests, key=lambda x: x.rank):
        marker = "✓" if t.rejected else " "
        print(
            f"  {t.rank:>4}  {t.strategy_name:<20}  {t.sharpe:>8.3f}  "
            f"{t.p_value_raw:>10.4f}  {t.p_value_adjusted:>10.4f}  {marker:>9}"
        )
    # 输出 JSON
    out_dir = BACKTEST_REPORTS_DIR / "anti_overfit" / "holm"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    out_file = out_dir / f"{ts}.json"
    payload = result.to_dict()
    payload["run_context"] = manifest_payload(
        authorization,
        credibility="EXPERIMENTAL",
    )
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"Holm 报告已保存: {out_file}")


def main():
    parser = argparse.ArgumentParser(description="P5 反过拟合 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # run
    p_run = sub.add_parser("run", help="一站式反过拟合评估")
    add_run_gate_args(p_run)
    add_data_snapshot_args(p_run)
    p_run.add_argument("--strategy", required=True, help="策略名（如 double_ma）")
    universe_group = p_run.add_mutually_exclusive_group()
    universe_group.add_argument(
        "--pool",
        default=None,
        help="固定股票池 CSV（默认 10 只静态龙头）",
    )
    universe_group.add_argument(
        "--index-universe",
        default=None,
        help="sealed snapshot 中的历史指数成分（如 000300.SH）",
    )
    p_run.add_argument("--start", required=True)
    p_run.add_argument("--end", required=True)
    p_run.add_argument("--params", nargs="*", default=[], help="覆盖默认参数 (k=v,k=v)")
    p_run.add_argument("--quick", action="store_true", help="只跑 P5.1 + P5.2")
    p_run.add_argument("--full", action="store_true", help="跑全部 6 道防线")
    p_run.add_argument("--liquidity-csv", default=None, help="pool 流动性 CSV（用于 P5.5）")
    p_run.add_argument("--daily-turnover", type=float, default=0.1)
    p_run.add_argument("--annual-volatility", type=float, default=0.2)
    p_run.add_argument(
        "--spec", nargs="*", default=[], help="P5.6 参数扰动规格 (name=base:low:high[:int])"
    )
    p_run.add_argument("--n-windows", type=int, default=3, help="P5.2 walk-forward 窗口数")
    p_run.add_argument("--n-cpcv-blocks", type=int, default=5)
    p_run.add_argument("--n-cpcv-k", type=int, default=2)
    p_run.add_argument("--n-plateau-samples", type=int, default=30)
    p_run.set_defaults(func=cmd_run)

    # holm
    p_holm = sub.add_parser("holm", help="多策略家族 Holm 检验")
    add_run_gate_args(p_holm)
    p_holm.add_argument("--input", required=True, help="JSON 文件（含 strategies 列表）")
    p_holm.add_argument("--alpha", type=float, default=0.05)
    p_holm.set_defaults(func=cmd_holm)

    args = parser.parse_args()
    if asyncio.iscoroutinefunction(args.func):
        asyncio.run(args.func(args))
    else:
        args.func(args)


# 用 pd.Timestamp 提前 import


if __name__ == "__main__":
    main()
