"""双重优化 CLI（参数寻优 + AI 代码迭代）。

用法:
    # 参数寻优（TPE 贝叶斯）
    python -m cli.optimize param \\
        --strategy double_ma \\
        --trials 30 \\
        --train-end 2024-09-30 \\
        --valid-end 2024-12-31

    # 参数寻优（网格）
    python -m cli.optimize param \\
        --strategy double_ma \\
        --mode grid \\
        --grid-json path/to/grid.json

    # AI 代码迭代
    python -m cli.optimize code-iter \\
        --code-file path/to/initial.py \\
        --form func \\
        --request "5 日动量" \\
        --rounds 3 \\
        --backend mock
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

# 让 `from src.xxx import ...` 能工作
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from loguru import logger  # noqa: E402

from src.backtest.costs import CostConfig  # noqa: E402
from src.data_layer.universe import get_default_universe, load_universe_from_csv  # noqa: E402
from src.optimization.code_iter import (  # noqa: E402
    CodeIterResult,
    iterate_strategy,
    save_iter_result,
    summarize as summarize_iter,
)
from src.optimization.param_opt import (  # noqa: E402
    BacktestContext,
    Categorical,
    FloatRange,
    IntRange,
    OptResult,
    StrategySpec,
    optimize,
    optimize_grid,
    save_opt_result,
    summarize as summarize_opt,
)
from src.strategy_factory.registry.baselines.double_ma import DoubleMAStrategy  # noqa: E402
from src.utils.paths import REPORTS_DIR, ensure_dirs  # noqa: E402


# ============= 策略族注册 =============

_STRATEGY_REGISTRY: dict[str, dict[str, Any]] = {
    "double_ma": {
        "spec": StrategySpec(
            name="double_ma",
            strategy_cls=DoubleMAStrategy,
            space={
                "short_window": IntRange(3, 30),
                "long_window": IntRange(10, 60),
                "top_n": IntRange(2, 8),
            },
            fixed_params={"weight_per_stock": 0.2},
        ),
    },
}


def list_strategies() -> list[str]:
    return list(_STRATEGY_REGISTRY)


def get_spec(name: str) -> StrategySpec:
    if name not in _STRATEGY_REGISTRY:
        raise SystemExit(
            f"未知策略: {name}, 可选: {list_strategies()}"
        )
    return _STRATEGY_REGISTRY[name]["spec"]


# ============= 公共工具 =============

def _setup_logger() -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format="<green>{time:HH:mm:ss}</green> | {level} | {message}",
    )


def _resolve_pool(args) -> list[str]:
    if args.pool:
        return load_universe_from_csv(args.pool)
    return get_default_universe()


def _build_cost_cfg(args) -> CostConfig:
    return CostConfig(
        commission_rate=args.commission_rate,
        commission_min=args.commission_min,
        stamp_tax_rate=args.stamp_tax_rate,
        stamp_tax_mode=args.stamp_tax_mode,
        transfer_fee_rate=args.transfer_fee_rate,
        slippage_rate=args.slippage,
        trade_unit=100,
        volume_participation=args.volume_cap,
        transfer_fee_mode=args.transfer_fee_mode,
    )


def _build_context(args) -> BacktestContext:
    pool = _resolve_pool(args)
    logger.info(f"股票池: {len(pool)} 只")
    return BacktestContext(
        pool=pool,
        start=args.start,
        end=args.end,
        warmup_days=args.warmup_days,
        cost_cfg=_build_cost_cfg(args),
        train_end=args.train_end or "",
        valid_end=args.valid_end or "",
    )


def _make_out_dir(args, sub: str) -> Path:
    ensure_dirs()
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    out = REPORTS_DIR / "optimize" / sub / f"{timestamp}"
    out.mkdir(parents=True, exist_ok=True)
    return out


# ============= 子命令：param =============

def _load_grid(args) -> dict[str, list[Any]]:
    if not args.grid_json:
        raise SystemExit("--mode grid 必须同时传 --grid-json")
    raw = Path(args.grid_json).read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise SystemExit("--grid-json 必须是 dict {参数名: [候选值列表]}")
    return {k: list(v) for k, v in data.items()}


def cmd_param(args):
    _setup_logger()
    spec = get_spec(args.strategy)
    context = _build_context(args)
    if args.train_end and not args.valid_end:
        raise SystemExit("--train-end 必须配合 --valid-end 同时使用")

    # PLAN §10 P2：把 train/valid 切分信息在启动期就打到 banner
    if args.train_end:
        train_end_eff = args.train_end
        train_ratio_note = "(显式指定)"
    else:
        from src.optimization.param_opt import make_default_train_end
        train_end_eff = make_default_train_end(
            args.start, args.end, ratio=args.train_ratio
        )
        train_ratio_note = f"(按 --train-ratio={args.train_ratio} 推导)"
    valid_end_eff = args.valid_end or args.end
    print()
    print("=" * 70)
    print(f"  [PLAN §10 P2] 训练/验证切分")
    print(f"  train: {args.start} ~ {train_end_eff}  {train_ratio_note}")
    print(f"  valid: {pd.Timestamp(train_end_eff) + pd.Timedelta(days=1):%Y-%m-%d} ~ {valid_end_eff}")
    print("=" * 70)
    print()

    out_dir = _make_out_dir(args, f"param_{args.strategy}")
    logger.info(f"输出目录: {out_dir}")

    if args.mode == "tpe":
        if args.trials <= 0:
            raise SystemExit("--trials 必须为正整数")
        result: OptResult = optimize(
            spec, context,
            n_trials=args.trials,
            objective=args.objective,
            sampler="tpe",
            seed=args.seed,
            train_end=args.train_end or None,
            valid_end=args.valid_end or None,
            default_train_ratio=args.train_ratio,
            study_path=str(out_dir / "optuna.db"),
            timeout=args.timeout,
        )
    elif args.mode == "grid":
        grid = _load_grid(args)
        result = optimize_grid(
            spec, context, grid=grid, objective=args.objective,
            train_end=args.train_end or None,
            valid_end=args.valid_end or None,
        )
    else:
        raise SystemExit(f"未知 mode: {args.mode}")

    print("\n=== 寻优结果 ===")
    print(summarize_opt(result))
    summary_path = save_opt_result(result, out_dir / "opt_result.json")
    print(f"\n📁 寻优结果: {summary_path}")
    print(f"📁 详细 trial: {out_dir}")


# ============= 子命令：code-iter =============

def cmd_code_iter(args):
    _setup_logger()
    if not args.code_file:
        raise SystemExit("--code-file 必填")
    initial_code = Path(args.code_file).read_text(encoding="utf-8")
    if not initial_code.strip():
        raise SystemExit(f"{args.code_file} 是空文件")
    if args.form not in ("expr", "func", "class"):
        raise SystemExit(f"--form 必须是 expr/func/class, 实际 {args.form}")

    pool = _resolve_pool(args)
    logger.info(f"股票池: {len(pool)} 只")

    out_dir = _make_out_dir(args, f"code_iter_{args.form}")
    logger.info(f"输出目录: {out_dir}")

    cost_cfg = _build_cost_cfg(args)
    result: CodeIterResult = iterate_strategy(
        initial_code=initial_code,
        form=args.form,
        user_request=args.request or "请改进这个策略",
        pool=pool,
        start=args.start,
        end=args.end,
        warmup_days=args.warmup_days,
        cost_cfg=cost_cfg,
        init_cash=args.cash,
        backend=args.backend,
        n_rounds=args.rounds,
        accept_criterion=args.criterion,
        min_improvement=args.min_improvement,
        top_n=args.top_n,
        signal_price=args.signal_price,
        corporate_actions=args.corporate_actions,
        unknown_st_policy=args.unknown_st_policy,
    )

    print("\n=== 代码迭代结果 ===")
    print(summarize_iter(result))
    summary_path = save_iter_result(result, out_dir / "code_iter_result.json")
    final_path = out_dir / "final_code.py"
    final_path.write_text(result.final_code, encoding="utf-8")
    initial_path = out_dir / "initial_code.py"
    initial_path.write_text(result.initial_code, encoding="utf-8")
    print(f"\n📁 迭代结果: {summary_path}")
    print(f"📁 初始代码: {initial_path}")
    print(f"📁 终版代码: {final_path}")


# ============= 主入口 =============

def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pool", default=None, help="股票池 CSV 路径")
    parser.add_argument("--start", default="2024-01-02")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--warmup-days", type=int, default=365)
    parser.add_argument("--commission-rate", type=float, default=0.00015)
    parser.add_argument("--commission-min", type=float, default=5.0)
    parser.add_argument("--stamp-tax-mode", default="historical",
                        choices=["historical", "fixed"])
    parser.add_argument("--stamp-tax-rate", type=float, default=0.001)
    parser.add_argument("--transfer-fee-rate", type=float, default=0.00001)
    parser.add_argument("--transfer-fee-mode", default="historical",
                        choices=["historical", "fixed"])
    parser.add_argument("--slippage", type=float, default=0.001)
    parser.add_argument("--volume-cap", type=float, default=0.10)


def main():
    parser = argparse.ArgumentParser(description="QuantFactory 双重优化 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_param = sub.add_parser("param", help="参数寻优（Optuna TPE / 网格）")
    _add_common_args(p_param)
    p_param.add_argument("--strategy", default="double_ma", help="策略名")
    p_param.add_argument("--mode", default="tpe", choices=["tpe", "grid"])
    p_param.add_argument("--trials", type=int, default=30, help="TPE trial 数")
    p_param.add_argument("--objective", default="sharpe",
                         choices=["sharpe", "calmar", "annual_return"])
    p_param.add_argument("--seed", type=int, default=42)
    p_param.add_argument("--train-end", default="",
                         help="train 段结束日期；不传则按 --train-ratio 推导（PLAN §10 P2）")
    p_param.add_argument("--valid-end", default="",
                         help="valid 段结束日期；不传则等于 --end")
    p_param.add_argument("--train-ratio", type=float, default=0.7,
                         help="默认 train 段占整体比例（0,1），仅在 --train-end 缺省时生效。默认 0.7。")
    p_param.add_argument("--timeout", type=float, default=None,
                         help="全局超时（秒）")
    p_param.add_argument("--grid-json", default=None,
                         help="网格搜索的候选值 JSON，--mode grid 时必填")
    p_param.set_defaults(func=cmd_param)

    p_ci = sub.add_parser("code-iter", help="AI 代码迭代")
    _add_common_args(p_ci)
    p_ci.add_argument("--code-file", required=True, help="初始代码文件路径")
    p_ci.add_argument("--form", default="func",
                      choices=["expr", "func", "class"])
    p_ci.add_argument("--request", default="", help="用户原始需求")
    p_ci.add_argument("--rounds", type=int, default=3)
    p_ci.add_argument("--criterion", default="sharpe",
                      choices=["sharpe", "calmar", "annual_return"])
    p_ci.add_argument("--min-improvement", type=float, default=0.0,
                      help="采纳新代码的最小目标提升")
    p_ci.add_argument("--top-n", type=int, default=5)
    p_ci.add_argument("--cash", type=float, default=1_000_000)
    p_ci.add_argument("--backend", default="mock",
                      choices=["mock", "openai", "anthropic", "deepseek", "qwen"])
    p_ci.add_argument("--signal-price", default="adjusted",
                      choices=["adjusted", "raw"])
    p_ci.add_argument("--corporate-actions", default="factor_receivable",
                      choices=["factor_receivable", "factor_cash", "strict", "none"])
    p_ci.add_argument("--unknown-st-policy", default="assume_non_st",
                      choices=["assume_non_st", "block", "raise"])
    p_ci.set_defaults(func=cmd_code_iter)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
