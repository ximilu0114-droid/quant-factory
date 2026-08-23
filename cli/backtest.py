"""回测 CLI。

用法:
    python -m cli.backtest run --strategy double_ma [--pool ...] [--start ...] [--end ...] [--cash 1000000]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import sys
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

# 让 `from src.xxx import ...` 能工作
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
from loguru import logger

from cli._research_gate import (
    add_data_snapshot_args,
    add_run_gate_args,
    preflight,
    write_run_manifest,
)
from src.backtest.core_contract import CORE_EXECUTION_CONTRACT
from src.backtest.costs import CostConfig
from src.backtest.file_exchange import FileFeatureExchange
from src.backtest.runner import (
    DailyBacktestRunner,
    FrozenCloseDecision,
    frozen_close_decision_from_dict,
)
from src.backtest.settlement import A_SHARE_EQUITY_T1_MODEL_ID
from src.data_access import DataAccessDenied, open_runtime_dev_session
from src.data_access.fs_safety import (
    UnsafeFilesystemBoundary,
    assert_trusted_directory_ancestors,
)
from src.data_layer.benchmark import (
    BenchmarkDataError,
    SealedBenchmarkSeries,
    attest_benchmark_semantics,
    bind_owner_benchmark_semantics_approval,
    load_sealed_benchmark_series,
)
from src.data_layer.data_quality import assess_sealed_snapshot_quality
from src.data_layer.index_universe import (
    PointInTimeIndexUniverse,
    load_point_in_time_index_universe,
)
from src.data_layer.universe import get_default_universe, load_universe_from_csv
from src.evaluation.evidence import (
    normalize_metric_mapping,
    runtime_environment_identity,
    seal_evidence_bundle,
    strategy_identity,
)
from src.evaluation.execution_recipe import seal_backtest_execution_recipe
from src.research_protocol import RunPurpose
from src.research_protocol.paths import default_protocol_path
from src.strategy_factory.adapter import instantiate_strategy_artifact
from src.strategy_factory.artifact import (
    StrategyArtifact,
    StrategyArtifactError,
    strategy_artifact_from_dict,
)
from src.strategy_factory.registry.baselines.double_ma import DoubleMAStrategy
from src.utils.paths import BACKTEST_REPORTS_DIR, DEV_SNAPSHOTS_DIR

_STRATEGY_REGISTRY = {
    "double_ma": DoubleMAStrategy,
}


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
        raise SystemExit("--index-universe 只允许配合 --data-snapshot 的 sealed DEV 数据")
    if getattr(args, "benchmark_index", None) and not getattr(args, "data_snapshot", None):
        raise SystemExit("--benchmark-index 只允许配合 --data-snapshot 的 sealed DEV 数据")
    evidence_dir = getattr(args, "benchmark_semantics_evidence", None)
    tolerance = getattr(args, "benchmark_max_absolute_error", None)
    if (evidence_dir is None) != (tolerance is None):
        raise SystemExit(
            "--benchmark-semantics-evidence 与 --benchmark-max-absolute-error 必须成对指定"
        )
    if evidence_dir is not None and not getattr(args, "benchmark_index", None):
        raise SystemExit("benchmark semantics evidence 必须同时显式指定 --benchmark-index")
    if getattr(args, "benchmark_owner_approval", None) is not None and evidence_dir is None:
        raise SystemExit("--benchmark-owner-approval 必须同时指定 semantics evidence 与容差")


def _validate_forward_close_args(
    args: argparse.Namespace,
    strategy_artifact: StrategyArtifact | None,
) -> None:
    execution_session = getattr(args, "forward_execution_session", None)
    output = getattr(args, "forward_decision_output", None)
    replay_decision = getattr(args, "forward_replay_decision", None)
    replay_output = getattr(args, "forward_replay_output", None)
    if (execution_session is None) != (output is None):
        raise SystemExit("--forward-execution-session 与 --forward-decision-output 必须成对指定")
    if (replay_decision is None) != (replay_output is None):
        raise SystemExit("--forward-replay-decision 与 --forward-replay-output 必须成对指定")
    if execution_session is not None and replay_decision is not None:
        raise SystemExit("收盘决策冻结与 forward replay 不能在同一次运行启用")
    if execution_session is None and replay_decision is None:
        return
    if strategy_artifact is None:
        raise SystemExit("收盘决策证明必须使用 --strategy-artifact")
    if not getattr(args, "data_snapshot", None):
        raise SystemExit("收盘决策/回放证明必须使用 sealed --data-snapshot")


def _load_forward_replay_decision(path: str | Path) -> FrozenCloseDecision:
    payload = _strict_json_object(path, label="forward decision")
    if set(payload) != {"signals", "target_weights", "theoretical_orders"}:
        raise SystemExit(
            "[BLOCKED] forward decision 必须精确包含 " "signals/target_weights/theoretical_orders"
        )
    signals = payload.get("signals")
    if not isinstance(signals, dict) or set(signals) != {
        "representation",
        "runner_close_decision",
    }:
        raise SystemExit("[BLOCKED] forward decision 缺少 Runner 收盘证明")
    if signals.get("representation") != "RUNNER_CLOSE_DECISION_V1":
        raise SystemExit("[BLOCKED] forward replay 只接受 Runner 收盘证明")
    proof = signals.get("runner_close_decision")
    if not isinstance(proof, dict):
        raise SystemExit("[BLOCKED] runner_close_decision 必须是 object")
    try:
        decision = frozen_close_decision_from_dict(proof)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] Runner 收盘证明非法: {exc}") from None
    if payload.get("target_weights") != dict(decision.target_weights) or payload.get(
        "theoretical_orders"
    ) != [item.to_dict() for item in decision.theoretical_orders]:
        raise SystemExit("[BLOCKED] forward decision 顶层权重/订单与 Runner 证明不一致")
    return decision


def _publish_forward_decision(path: str | Path, payload: dict[str, object]) -> Path:
    """Atomically publish one create-only, read-only forward decision JSON."""
    target = Path(path).expanduser().absolute()
    parent = target.parent
    try:
        if parent.is_symlink() or not parent.is_dir():
            raise OSError("parent 不存在或为 symlink")
        assert_trusted_directory_ancestors(parent.resolve(strict=True), label="forward decision")
    except (OSError, UnsafeFilesystemBoundary) as exc:
        raise SystemExit(f"[BLOCKED] forward decision 输出边界不安全: {exc}") from None
    if os.path.lexists(target):
        raise SystemExit("[BLOCKED] forward decision 输出已存在，禁止覆盖")
    try:
        encoded = (
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] forward decision 无法规范序列化: {exc}") from None

    descriptor: int | None = None
    staging: Path | None = None
    committed = False
    try:
        descriptor, staging_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=parent)
        staging = Path(staging_name)
        os.fchmod(descriptor, 0o400)
        view = memoryview(encoded)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = None
        os.link(staging, target, follow_symlinks=False)
        committed = True
        try:
            os.unlink(staging)
        except OSError as cleanup_error:
            try:
                os.unlink(target)
                committed = False
            except OSError as rollback_error:
                raise SystemExit(
                    "[BLOCKED] forward decision staging 清理失败且 target 回滚失败；"
                    f"必须人工核对 {target}: cleanup={cleanup_error}, rollback={rollback_error}"
                ) from None
            raise OSError(f"staging 清理失败，target 已回滚: {cleanup_error}") from cleanup_error
        staging = None
        published_stat = target.lstat()
        if (
            not stat.S_ISREG(published_stat.st_mode)
            or published_stat.st_nlink != 1
            or stat.S_IMODE(published_stat.st_mode) != 0o400
            or published_stat.st_size != len(encoded)
        ):
            try:
                os.unlink(target)
                committed = False
            except OSError as rollback_error:
                raise SystemExit(
                    "[BLOCKED] forward decision 发布后身份非法且 target 回滚失败；"
                    f"必须人工核对 {target}: {rollback_error}"
                ) from None
            raise OSError("发布后文件身份非法，target 已回滚")
        try:
            directory_descriptor = os.open(parent, os.O_RDONLY)
        except OSError as exc:
            logger.warning(
                "forward decision 已原子发布，但无法打开父目录执行 fsync；"
                f"文件当前可见且已验证，崩溃持久性未确认: {exc}"
            )
        else:
            try:
                os.fsync(directory_descriptor)
            except OSError as exc:
                logger.warning(
                    "forward decision 已原子发布，但目录 fsync 失败；"
                    f"文件当前可见且已验证，崩溃持久性未确认: {exc}"
                )
            finally:
                os.close(directory_descriptor)
    except FileExistsError:
        raise SystemExit("[BLOCKED] forward decision 输出已存在，禁止覆盖") from None
    except OSError as exc:
        if committed:
            raise SystemExit(
                "[BLOCKED] forward decision 已到达原子提交点后发生未处理错误；"
                f"必须人工核对 {target}: {exc}"
            ) from None
        raise SystemExit(f"[BLOCKED] forward decision 原子发布失败: {exc}") from None
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if staging is not None:
            try:
                os.unlink(staging)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning(f"forward decision 临时文件清理失败: {staging}: {exc}")
    return target


def _defined_metric_value(value: object) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _strict_json_object(path: str | Path, *, label: str) -> dict[str, object]:
    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in items:
            if key in result:
                raise SystemExit(f"[BLOCKED] {label} 含重复 JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise SystemExit(f"[BLOCKED] {label} 禁止非有限 JSON 数: {value}")

    try:
        target = Path(path)
        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(target, flags)
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise OSError(f"{label} 必须是单链接普通文件")
            chunks: list[bytes] = []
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
            payload_bytes = b"".join(chunks)
            if identity(before) != identity(after) or len(payload_bytes) != after.st_size:
                raise OSError(f"{label} 读取期间发生变化")
        finally:
            os.close(descriptor)
        payload = json.loads(
            payload_bytes.decode("utf-8"),
            object_pairs_hook=pairs,
            parse_constant=reject_constant,
        )
    except SystemExit:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"[BLOCKED] {label} 无法安全解析: {type(exc).__name__}") from None
    if not isinstance(payload, dict):
        raise SystemExit(f"[BLOCKED] {label} 顶层必须是 JSON object")
    return payload


def _resolve_strategy(args) -> tuple[object, str, dict[str, object], StrategyArtifact | None]:
    artifact_path = getattr(args, "strategy_artifact", None)
    artifact_params_path = getattr(args, "artifact_params_json", None)
    if artifact_path:
        if getattr(args, "params", ""):
            raise SystemExit("[BLOCKED] --strategy-artifact 不得与 --params 混用")
        raw = _strict_json_object(artifact_path, label="StrategyArtifact")
        payload = raw.get("strategy_artifact", raw)
        if not isinstance(payload, dict):
            raise SystemExit("[BLOCKED] StrategyArtifact payload 必须是 object")
        parameters = (
            _strict_json_object(artifact_params_path, label="artifact parameters")
            if artifact_params_path
            else {}
        )
        try:
            artifact = strategy_artifact_from_dict(payload)
            strategy = instantiate_strategy_artifact(artifact, parameters=parameters)
        except (StrategyArtifactError, TypeError, ValueError) as exc:
            raise SystemExit(f"[BLOCKED] StrategyArtifact 无法实例化: {exc}") from None
        normalized = dict(getattr(strategy, "strategy_parameters", {}))
        return strategy, f"artifact-{artifact.artifact_hash[:12]}", normalized, artifact
    if artifact_params_path:
        raise SystemExit("[BLOCKED] --artifact-params-json 只能配合 --strategy-artifact")

    registry_name = getattr(args, "strategy", None) or "double_ma"
    if registry_name not in _STRATEGY_REGISTRY:
        raise SystemExit(f"未知策略: {registry_name}, 可选: {list(_STRATEGY_REGISTRY.keys())}")
    params: dict[str, object] = {}
    if args.params:
        for item in args.params.split(","):
            try:
                key, raw_value = item.split("=", 1)
            except ValueError:
                raise SystemExit("[BLOCKED] --params 必须是 key=value 逗号列表") from None
            if not key or key in params:
                raise SystemExit("[BLOCKED] --params key 不得为空或重复")
            try:
                params[key] = int(raw_value)
            except ValueError:
                try:
                    params[key] = float(raw_value)
                except ValueError:
                    params[key] = raw_value
    strategy_cls = _STRATEGY_REGISTRY[registry_name]
    try:
        strategy = strategy_cls(**params)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] 策略参数非法: {exc}") from None
    return strategy, registry_name, params, None


def _resolve_backtest_universe(
    args,
    data_session,
) -> tuple[list[str], PointInTimeIndexUniverse | None, str]:
    index_code = getattr(args, "index_universe", None)
    if index_code:
        universe = load_point_in_time_index_universe(data_session, index_code)
        codes = sorted(universe.members_between(args.start, args.end))
        return codes, universe, "point_in_time_index_weight"
    codes = _resolve_pool(args)
    mode = "fixed_user_csv" if args.pool else "packaged_fixed_current_selection"
    return codes, None, mode


def _resolve_backtest_benchmark(args, data_session) -> SealedBenchmarkSeries | None:
    index_code = getattr(args, "benchmark_index", None)
    if not index_code:
        return None
    try:
        benchmark = load_sealed_benchmark_series(data_session, index_code)
        evidence_dir = getattr(args, "benchmark_semantics_evidence", None)
        if evidence_dir is not None:
            benchmark = attest_benchmark_semantics(
                benchmark,
                evidence_dir=evidence_dir,
                max_absolute_error=args.benchmark_max_absolute_error,
            )
        approval_path = getattr(args, "benchmark_owner_approval", None)
        if approval_path is not None:
            benchmark = bind_owner_benchmark_semantics_approval(
                benchmark,
                approval_path=approval_path,
            )
        return benchmark
    except BenchmarkDataError as exc:
        raise SystemExit(str(exc)) from None


def _benchmark_return_basis(benchmark: SealedBenchmarkSeries) -> str:
    diagnostics = benchmark.diagnostics()
    return str(diagnostics.get("return_basis", "UNVERIFIED_PRICE_OR_TOTAL_RETURN"))


def _benchmark_research_blockers(benchmark: SealedBenchmarkSeries) -> tuple[str, ...]:
    blockers = getattr(benchmark, "research_blockers", None)
    if blockers is not None:
        return tuple(str(item) for item in blockers)
    diagnostics = benchmark.diagnostics()
    diagnostic_blockers = diagnostics.get("research_blockers")
    if isinstance(diagnostic_blockers, list):
        return tuple(str(item) for item in diagnostic_blockers)
    return ("benchmark_return_basis_unverified",)


def _universe_research_blockers(universe: PointInTimeIndexUniverse) -> tuple[str, ...]:
    blockers = getattr(universe, "research_blockers", None)
    if blockers is not None:
        return tuple(str(item) for item in blockers)
    diagnostics = universe.diagnostics()
    if diagnostics.get("historical_availability") != "VERIFIED":
        return ("index_weight_historical_available_at_unverified",)
    return ()


def _assess_backtest_data_quality(data_session):
    """Bind every sealed run to a full manifest-verified M1 quality scan."""
    data_identity = data_session.to_manifest_dict()
    if data_identity.get("manifest_hash") is None:
        logger.warning("legacy DEMO cache 没有 sealed M1 质量报告")
        return None
    try:
        report = assess_sealed_snapshot_quality(data_session)
    except DataAccessDenied as exc:
        raise SystemExit(f"[BLOCKED] sealed snapshot M1 质量复验失败: {exc}") from None
    state_counts = dict(report.state_counts)
    logger.info(
        "M1 质量报告: "
        f"hash={report.report_hash[:12]} sessions={report.session_count} "
        f"states={state_counts} anomalies={len(report.anomalies)}"
    )
    return report


def cmd_run(args):
    """跑回测。"""
    authorization = preflight(
        args,
        RunPurpose.BACKTEST,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    _setup_logger()
    if not math.isfinite(args.cash) or args.cash <= 0:
        raise SystemExit("--cash 必须是有限正数")
    if args.warmup_days < 0:
        raise SystemExit("--warmup-days 不能为负数")
    if pd.Timestamp(args.start) > pd.Timestamp(args.end):
        raise SystemExit("--start 不能晚于 --end")
    _validate_universe_args(args)

    strategy, strategy_name, params, strategy_artifact = _resolve_strategy(args)
    _validate_forward_close_args(args, strategy_artifact)
    replay_decision = (
        _load_forward_replay_decision(args.forward_replay_decision)
        if getattr(args, "forward_replay_decision", None) is not None
        else None
    )
    if replay_decision is not None:
        if strategy_artifact.artifact_hash != replay_decision.strategy_artifact_hash:
            raise SystemExit("[BLOCKED] forward replay StrategyArtifact 与冻结决策不一致")
        if pd.Timestamp(args.end) != replay_decision.execution_session:
            raise SystemExit("[BLOCKED] forward replay --end 必须等于冻结 execution_session")

    # 1. Exchange
    history_start = (pd.Timestamp(args.start) - pd.Timedelta(days=args.warmup_days)).strftime(
        "%Y-%m-%d"
    )
    data_session = open_runtime_dev_session(
        authorization,
        start=history_start,
        end=args.end,
        actor="cli.backtest",
        snapshot_id=getattr(args, "data_snapshot", None),
        snapshot_store_dir=getattr(args, "snapshot_store", None) or DEV_SNAPSHOTS_DIR,
        audit_path=getattr(args, "data_audit_ledger", None),
    )
    data_quality_report = _assess_backtest_data_quality(data_session)
    data_quality_identity = (
        {
            "report_hash": data_quality_report.report_hash,
            "research_ready": data_quality_report.research_ready,
            "research_blockers": list(data_quality_report.research_blockers),
        }
        if data_quality_report is not None
        else None
    )
    codes, point_in_time_universe, universe_mode = _resolve_backtest_universe(
        args,
        data_session,
    )
    benchmark = _resolve_backtest_benchmark(args, data_session)
    logger.info(f"股票池: {codes}")
    logger.info(f"策略: {strategy_name}, 参数: {params}")
    logger.warning(
        "佣金按固定账户假设计算，不代表历史时期统一费率；"
        f"当前为 {args.commission_rate:.6f}、最低 {args.commission_min:.2f} 元"
    )
    if point_in_time_universe is not None:
        logger.warning(
            "index_weight.trade_date 的历史可用时点尚未独立验证；"
            "当前按生效日解释并保持 DEMO/UNVERIFIED 标记"
        )
    elif not args.pool:
        logger.warning(
            "默认股票池是当前静态龙头名单，历史回测存在存活者/事后选择偏差；"
            "正式研究应使用逐日可得的 point-in-time 成分股"
        )
    if benchmark is not None:
        if getattr(benchmark, "semantics_attestation", None) is None:
            logger.warning(
                f"benchmark {benchmark.index_code} 已与 sealed SSE 日历对齐；"
                "但价格/全收益及股息口径尚未认证，相关主动指标仅为 DEMO/UNVERIFIED"
            )
        elif getattr(benchmark, "semantics_owner_approval", None) is None:
            logger.warning(
                f"benchmark {benchmark.index_code} 已匹配显式语义证据与完整参考点位；"
                "仍待 owner 批准，且 provider 完整性/历史可得时点仍未验证，只能标记 DEMO"
            )
        else:
            logger.warning(
                f"benchmark {benchmark.index_code} 的价格指数/分红不再投资语义及点位容差"
                "已获 owner 确认；provider 完整性、历史可得时点和具体 campaign 选择"
                "仍未封存，因此仍只能标记 DEMO"
            )
    ex = FileFeatureExchange(
        codes=codes,
        start_time=args.start,
        end_time=args.end,
        history_start_time=history_start,
        data_session=data_session,
        deal_price=("$open", "$open"),
        open_cost=0.0003,
        close_cost=0.0013,
        unknown_st_policy=args.unknown_st_policy,
    )
    logger.info(f"Exchange OK, quote_df shape: {ex.quote_df.shape}")
    factor_diagnostics = ex.factor_diagnostics
    if (args.signal_price == "adjusted" or args.corporate_actions != "none") and factor_diagnostics[
        "missing_factor_rows"
    ] > 0:
        missing_codes = ", ".join(factor_diagnostics["missing_factor_codes"][:5])
        raise SystemExit(
            f"{factor_diagnostics['missing_factor_rows']} 个有效行情行缺少复权因子"
            f"（{missing_codes}）；当前模式需要 adj_factor。请先拉取并转换因子，"
            "或显式使用 --signal-price raw --corporate-actions none"
        )
    if args.volume_reference == "open_auction" and (
        "$open_volume" not in ex.quote_df.columns
        or not pd.to_numeric(
            ex.quote_df["$open_volume"],
            errors="coerce",
        )
        .gt(0)
        .any()
    ):
        raise SystemExit("选择 open_auction 需要行情库提供正数 $open_volume；当前数据不可用")
    diagnostics = ex.rule_diagnostics
    if diagnostics.get("market_state_unknown_rows", 0) > 0:
        logger.warning(
            f"{diagnostics['market_state_unknown_rows']} 个行情行的市场状态无法解释；"
            "无行情不会被自动写成停牌，相关订单将保守拒绝"
        )

    # 2. Runner
    cost_cfg = CostConfig(
        commission_rate=args.commission_rate,
        commission_min=args.commission_min,
        stamp_tax_rate=args.stamp_tax_rate,
        stamp_tax_mode=args.stamp_tax_mode,
        transfer_fee_rate=args.transfer_fee_rate,
        slippage_rate=args.slippage,
        impact_rate=args.impact_rate,
        trade_unit=100,
        volume_participation=args.volume_cap,
        volume_reference=args.volume_reference,
        transfer_fee_mode=args.transfer_fee_mode,
    )
    runner = DailyBacktestRunner(
        exchange=ex,
        strategy=strategy,
        init_cash=args.cash,
        cost_cfg=cost_cfg,
        start_date=args.start,
        end_date=args.end,
        use_adjusted_signal_prices=args.signal_price == "adjusted",
        corporate_action_mode=args.corporate_actions,
        max_stale_mark_sessions=args.max_stale_mark_sessions,
        point_in_time_universe=point_in_time_universe,
    )

    # 3. 跑
    frozen_close_decision = None
    runner_forward_replay = None
    if getattr(args, "forward_execution_session", None) is not None:
        result, frozen_close_decision = runner.run_to_close(
            execution_session=args.forward_execution_session,
            strategy_artifact_hash=strategy_artifact.artifact_hash,
        )
        decision_path = _publish_forward_decision(
            args.forward_decision_output,
            frozen_close_decision.to_forward_payload(),
        )
        print("🧊 收盘决策已冻结: " f"{decision_path} hash={frozen_close_decision.decision_hash}")
    elif replay_decision is not None:
        result, runner_forward_replay = runner.run_forward_replay(replay_decision)
        replay_path = _publish_forward_decision(
            args.forward_replay_output,
            runner_forward_replay.to_dict(),
        )
        print(
            "▶️ Runner 前向回放已冻结: " f"{replay_path} hash={runner_forward_replay.replay_hash}"
        )
    else:
        result = runner.run()
    benchmark_levels: pd.Series | None = None
    benchmark_diagnostics: dict[str, object] | None = None
    if benchmark is not None:
        benchmark_levels = benchmark.close_series().loc[
            pd.Timestamp(args.start) : pd.Timestamp(args.end)
        ]
        nav_sessions = pd.DatetimeIndex(pd.to_datetime(result.daily.index)).normalize()
        benchmark_sessions = pd.DatetimeIndex(benchmark_levels.index).normalize()
        if not nav_sessions.equals(benchmark_sessions):
            raise SystemExit("benchmark 与实际回测 NAV 交易日历不一致")
        benchmark_diagnostics = benchmark.diagnostics()
    stale_marks = pd.to_numeric(
        result.daily.get("n_stale_mark_holdings", pd.Series(dtype=float)),
        errors="coerce",
    ).dropna()
    unknown_states = pd.to_numeric(
        result.daily.get("n_unknown_market_state_holdings", pd.Series(dtype=float)),
        errors="coerce",
    ).dropna()
    max_stale_mark_holdings = int(stale_marks.max()) if not stale_marks.empty else 0
    max_unknown_market_state_holdings = int(unknown_states.max()) if not unknown_states.empty else 0

    # 4. 打印 + 保存
    print("\n=== 回测结果 ===")
    print(
        f"区间: {result.start_date.strftime('%Y-%m-%d')} ~ {result.end_date.strftime('%Y-%m-%d')} ({result.n_days} 天)"
    )
    print(f"初始资金: {result.init_cash:,.0f}")
    print(f"终值: {result.final_value:,.0f}")
    print(f"总收益: {result.total_return*100:.2f}%")
    print(f"年化: {result.annual_return*100:.2f}%")
    print(f"最大回撤: {result.max_drawdown*100:.2f}%")
    print(f"夏普: {result.sharpe:.2f}")
    print(f"交易: {result.n_trades} 笔 (买 {result.n_buy} / 卖 {result.n_sell})")
    print(f"  佣金: {result.total_commission:,.2f}")
    print(f"  印花税: {result.total_stamp_tax:,.2f}")
    print(f"  过户费: {result.total_transfer_fee:,.2f}")
    print(f"  冲击成本: {result.total_impact_cost:,.2f}")
    print(f"  公司行为可用现金调整: {result.total_corporate_action_cash:,.2f}")
    print("  公司行为应收权益近似: " f"{result.total_corporate_action_receivable:,.2f}")
    if result.corporate_actions:
        print("  ⚠ 公司行动仅为不可交易的应收权益近似；" "不能还原送转、配股、派息日或红利税")

    # HTML 报告依赖同目录下的日线、配置和审计明细，因此隐含完整保存。
    if args.save or args.html:
        universe_schedule_hash = (
            point_in_time_universe.schedule_hash
            if point_in_time_universe is not None
            else hashlib.sha256("\n".join(sorted(codes)).encode("utf-8")).hexdigest()
        )
        pool_hash = universe_schedule_hash[:12]
        universe_diagnostics = getattr(
            result,
            "universe_diagnostics",
            {"mode": universe_mode},
        )
        run_config = {
            "strategy": strategy_name,
            "strategy_artifact_hash": (
                strategy_artifact.artifact_hash if strategy_artifact is not None else None
            ),
            "params": params,
            "codes": codes,
            "pool_hash": pool_hash,
            "universe_mode": universe_mode,
            "universe_diagnostics": universe_diagnostics,
            "start": args.start,
            "end": args.end,
            "warmup_days": args.warmup_days,
            "cash": args.cash,
            "signal_price": args.signal_price,
            "corporate_actions": args.corporate_actions,
            "unknown_st_policy": args.unknown_st_policy,
            "max_stale_mark_sessions": args.max_stale_mark_sessions,
            "cost_config": asdict(cost_cfg),
            "commission_mode": "fixed_account_assumption",
            "requested_run_mode": authorization.mode,
            "protocol": authorization.to_dict()["protocol"],
            "data_snapshot": data_session.to_manifest_dict(),
            "data_quality": data_quality_identity,
            "benchmark": benchmark_diagnostics,
        }
        config_hash = hashlib.sha256(
            json.dumps(
                run_config,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()[:12]
        run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}_{config_hash}"
        out_dir = BACKTEST_REPORTS_DIR / strategy_name / f"{args.start}_{args.end}" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        write_run_manifest(
            out_dir,
            authorization,
            extra={
                "data_snapshot": data_session.to_manifest_dict(),
                "data_quality": data_quality_identity,
                "universe": universe_diagnostics,
                "benchmark": benchmark_diagnostics,
            },
        )
        execution_recipe = None
        if data_quality_report is not None:
            with (out_dir / "data_quality_report.json").open("x", encoding="utf-8") as stream:
                json.dump(
                    data_quality_report.to_dict(),
                    stream,
                    indent=2,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
                stream.write("\n")
        if strategy_artifact is not None:
            attestation = getattr(benchmark, "semantics_attestation", None)
            owner_approval = getattr(benchmark, "semantics_owner_approval", None)
            execution_recipe = seal_backtest_execution_recipe(
                out_dir,
                artifact=strategy_artifact,
                parameters=params,
                protocol_path=getattr(args, "protocol", None) or default_protocol_path(),
                protocol_provenance_hash=authorization.protocol_provenance_hash,
                data_snapshot=data_session.to_manifest_dict(),
                start=args.start,
                end=args.end,
                warmup_days=args.warmup_days,
                universe_mode=universe_mode,
                universe_codes=codes,
                index_universe=getattr(args, "index_universe", None),
                universe_schedule_hash=universe_schedule_hash,
                benchmark_index=getattr(args, "benchmark_index", None),
                benchmark_attestation_hash=(
                    attestation.attestation_hash if attestation is not None else None
                ),
                benchmark_max_absolute_error=getattr(
                    args,
                    "benchmark_max_absolute_error",
                    None,
                ),
                benchmark_evidence_dir=getattr(
                    args,
                    "benchmark_semantics_evidence",
                    None,
                ),
                init_cash=args.cash,
                cost_config=asdict(cost_cfg),
                signal_price=args.signal_price,
                corporate_action_mode=args.corporate_actions,
                unknown_st_policy=args.unknown_st_policy,
                max_stale_mark_sessions=args.max_stale_mark_sessions,
                benchmark_owner_approval_path=getattr(
                    args,
                    "benchmark_owner_approval",
                    None,
                ),
                benchmark_owner_approval_hash=(
                    owner_approval.approval_hash if owner_approval is not None else None
                ),
            )
        result.daily.to_parquet(out_dir / "daily.parquet")
        if benchmark_levels is not None:
            benchmark_levels.rename("level").to_frame().to_parquet(out_dir / "benchmark.parquet")
        # 交易流水
        if result.trades:
            trades_df = pd.DataFrame([t.__dict__ for t in result.trades])
            trades_df.to_csv(out_dir / "trades.csv", index=False)
        if result.orders:
            orders_df = pd.DataFrame([o.__dict__ for o in result.orders])
            orders_df.to_csv(out_dir / "orders.csv", index=False)
        if result.corporate_actions:
            actions_df = pd.DataFrame([a.__dict__ for a in result.corporate_actions])
            actions_df.to_csv(out_dir / "corporate_actions.csv", index=False)
        # 持仓快照
        if result.holdings:
            holdings_df = pd.DataFrame(result.holdings)
            holdings_df.to_csv(out_dir / "holdings.csv", index=False)
        ledger_payload = getattr(result, "ledger_payload", None)
        if not ledger_payload:
            raise RuntimeError("DailyBacktestRunner 未返回经结算校验的 ledger_payload")
        with (out_dir / "ledger.json").open("x", encoding="utf-8") as stream:
            json.dump(
                ledger_payload,
                stream,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
            )
            stream.write("\n")
        # 汇总
        run_context = authorization.to_dict()
        run_context["data_snapshot"] = data_session.to_manifest_dict()
        evidence_metrics = {
            "init_cash": result.init_cash,
            "final_value": result.final_value,
            "total_return": result.total_return,
            "annual_return": result.annual_return,
            "max_drawdown": result.max_drawdown,
            "sharpe": result.sharpe,
        }
        accounting_flags = result.daily.get("accounting_invariant_passed")
        accounting_invariant_passed = bool(
            accounting_flags is not None
            and len(accounting_flags) > 0
            and accounting_flags.astype(bool).all()
        )
        accounting_residuals = pd.to_numeric(
            result.daily.get("accounting_residual", pd.Series(dtype=float)),
            errors="coerce",
        ).dropna()
        max_abs_accounting_residual = (
            float(accounting_residuals.abs().max()) if not accounting_residuals.empty else None
        )
        settlement_flags = result.daily.get("settlement_invariant_passed")
        settlement_invariant_passed = bool(
            settlement_flags is not None
            and len(settlement_flags) > 0
            and settlement_flags.astype(bool).all()
        )
        summary = {
            **{name: _defined_metric_value(value) for name, value in evidence_metrics.items()},
            "metric_status": normalize_metric_mapping(evidence_metrics),
            "n_trades": result.n_trades,
            "n_buy": result.n_buy,
            "n_sell": result.n_sell,
            "total_commission": result.total_commission,
            "total_stamp_tax": result.total_stamp_tax,
            "total_transfer_fee": result.total_transfer_fee,
            "total_impact_cost": result.total_impact_cost,
            "total_corporate_action_cash": result.total_corporate_action_cash,
            "total_corporate_action_receivable": (result.total_corporate_action_receivable),
            "ledger_hash": getattr(result, "ledger_hash", None),
            "accounting_invariant_passed": accounting_invariant_passed,
            "max_abs_accounting_residual": max_abs_accounting_residual,
            "settlement_model": A_SHARE_EQUITY_T1_MODEL_ID,
            "settlement_invariant_passed": settlement_invariant_passed,
            "corporate_action_is_approximation": bool(result.corporate_actions),
            "n_days": result.n_days,
            "start_date": str(result.start_date),
            "end_date": str(result.end_date),
            "history_start_date": history_start,
            "signal_price": args.signal_price,
            "corporate_action_mode": args.corporate_actions,
            "volume_reference": args.volume_reference,
            "volume_participation": args.volume_cap,
            "unknown_st_policy": args.unknown_st_policy,
            "transfer_fee_mode": args.transfer_fee_mode,
            "max_stale_mark_sessions": args.max_stale_mark_sessions,
            "max_stale_mark_holdings": max_stale_mark_holdings,
            "max_unknown_market_state_holdings": max_unknown_market_state_holdings,
            "rule_diagnostics": diagnostics,
            "factor_diagnostics": factor_diagnostics,
            "universe_diagnostics": universe_diagnostics,
            "benchmark_diagnostics": benchmark_diagnostics,
            "run_id": run_id,
            "config_hash": config_hash,
            "execution_recipe_hash": (
                execution_recipe.recipe_hash if execution_recipe is not None else None
            ),
            "data_quality_report_hash": (
                data_quality_report.report_hash if data_quality_report is not None else None
            ),
            "data_quality_research_ready": (
                data_quality_report.research_ready if data_quality_report is not None else False
            ),
            "data_quality_research_blockers": (
                list(data_quality_report.research_blockers)
                if data_quality_report is not None
                else ["sealed_m1_quality_report_not_available"]
            ),
            "run_config": run_config,
            "run_context": run_context,
        }
        with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(
                summary,
                f,
                indent=2,
                ensure_ascii=False,
                default=str,
                allow_nan=False,
            )

        # 生成 HTML 报告
        if args.html:
            from src.evaluation.metrics import compute_metrics
            from src.evaluation.reports.html_report import render_html_report, save_report

            metrics = compute_metrics(
                nav=result.daily["nav"],
                trades=result.trades,
                benchmark=benchmark_levels,
            )
            html = render_html_report(
                nav=result.daily["nav"],
                trades=result.trades,
                holdings=result.holdings,
                metrics=metrics,
                strategy_name=strategy_name,
                start_date=result.start_date,
                end_date=result.end_date,
                orders=result.orders,
                corporate_actions=result.corporate_actions,
                benchmark=benchmark_levels,
                assumptions={
                    "信号价格": args.signal_price,
                    "信号/成交时序": "当日收盘信号，下一交易日开盘成交",
                    "公司行动": args.corporate_actions,
                    "成交量参考": args.volume_reference,
                    "成交量参与率": args.volume_cap,
                    "过户费模式": args.transfer_fee_mode,
                    "佣金口径": (
                        "固定账户假设 "
                        f"{args.commission_rate:.6f}，最低 "
                        f"{args.commission_min:.2f} 元"
                    ),
                    "印花税模式": args.stamp_tax_mode,
                    "历史 ST 缺失策略": args.unknown_st_policy,
                    "股票池口径": universe_mode,
                    "股票池哈希": pool_hash,
                    "基准": (benchmark.index_code if benchmark is not None else "未提供"),
                    "基准收益口径": (
                        _benchmark_return_basis(benchmark) if benchmark is not None else "N/A"
                    ),
                    "成分日程身份": universe_diagnostics.get(
                        "schedule_hash",
                        pool_hash,
                    ),
                    "运行配置哈希": config_hash,
                    "M1 质量报告": (
                        data_quality_report.report_hash
                        if data_quality_report is not None
                        else "不可用（legacy DEMO）"
                    ),
                    "陈旧估值上限": f"{args.max_stale_mark_sessions} 个交易日",
                    "运行可信度": authorization.label,
                    "研究协议": (
                        f"{authorization.protocol_name} "
                        f"v{authorization.protocol_version} "
                        f"{authorization.protocol_hash or 'UNSEALED-DRAFT'}"
                    ),
                    "规则未知行": (
                        f"{diagnostics['limit_rule_unknown_rows']}/" f"{diagnostics['rows']}"
                    ),
                },
            )
            html_path = save_report(html, out_dir / "report.html")
            print(f"📊 HTML 报告: {html_path}")

        evidence_blockers = {
            "strategy_transitive_dependencies_not_captured",
            "strategy_random_seed_contract_not_declared",
        }
        if data_quality_report is None:
            evidence_blockers.add("sealed_m1_quality_report_not_available")
        else:
            evidence_blockers.update(data_quality_report.research_blockers)
        if point_in_time_universe is None:
            evidence_blockers.add("point_in_time_universe_not_used")
        else:
            evidence_blockers.update(_universe_research_blockers(point_in_time_universe))
        if benchmark is None:
            evidence_blockers.add("benchmark_not_provided")
        else:
            evidence_blockers.update(_benchmark_research_blockers(benchmark))
        if args.corporate_actions == "none":
            evidence_blockers.add("corporate_actions_not_modeled")
        elif result.corporate_actions:
            evidence_blockers.add("corporate_actions_are_receivable_approximations")
        if strategy_artifact is None:
            strategy_evidence = strategy_identity(strategy, registry_name=strategy_name)
            if strategy_evidence["source_hash"] is None:
                evidence_blockers.add("strategy_source_hash_unavailable")
        else:
            if execution_recipe is None:
                raise RuntimeError("StrategyArtifact 回测缺少 execution recipe")
            strategy_evidence = {
                "kind": "immutable_strategy_artifact",
                "artifact_hash": strategy_artifact.artifact_hash,
                "relative_path": "strategy_artifact.json",
                "execution_recipe_hash": execution_recipe.recipe_hash,
                "execution_recipe_relative_path": "execution_recipe.json",
                "form": strategy_artifact.form,
                "parameters": params,
                "contract": strategy_artifact.contract.to_dict(),
            }
        evidence = seal_evidence_bundle(
            out_dir,
            run_id=run_id,
            credibility=authorization.label,
            run_config=run_config,
            data_snapshot=data_session.to_manifest_dict(),
            strategy=strategy_evidence,
            environment=runtime_environment_identity(),
            metrics=evidence_metrics,
            blockers=tuple(evidence_blockers),
        )
        print(
            "🔏 证据包: "
            f"manifest={evidence.manifest_hash[:12]} replay={evidence.replay_hash[:12]}"
        )

        print(f"\n📁 报告已保存到: {out_dir}")


def main():
    _setup_logger()
    parser = argparse.ArgumentParser(description="QuantFactory 回测 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="跑回测")
    add_run_gate_args(p_run)
    add_data_snapshot_args(p_run)
    strategy_group = p_run.add_mutually_exclusive_group()
    strategy_group.add_argument("--strategy", default=None, help="内置策略名；不传时为 double_ma")
    strategy_group.add_argument(
        "--strategy-artifact",
        default=None,
        help="不可变 strategy_artifact.json；直接适配到统一 DailyBacktestRunner",
    )
    p_run.add_argument(
        "--params", default="", help="策略参数，如 short_window=5,long_window=20,top_n=3"
    )
    p_run.add_argument(
        "--artifact-params-json",
        default=None,
        help="class StrategyArtifact 构造参数 JSON；字段必须与冻结约束精确一致",
    )
    p_run.add_argument("--start", default="2024-01-02")
    p_run.add_argument("--end", default="2024-12-31")
    universe_group = p_run.add_mutually_exclusive_group()
    universe_group.add_argument("--pool", default=None, help="固定股票池 CSV 路径")
    universe_group.add_argument(
        "--index-universe",
        default=None,
        help=(
            "显式使用 sealed snapshot 中的 point-in-time 历史指数成分，"
            "例如 000300.SH；必须同时指定 --data-snapshot"
        ),
    )
    p_run.add_argument("--cash", type=float, default=1_000_000.0)
    p_run.add_argument(
        "--benchmark-index",
        default=None,
        help=(
            "显式使用 sealed snapshot 中的 index_daily 基准（如 000300.SH）；"
            "不设置默认值，也不推断价格/全收益口径"
        ),
    )
    p_run.add_argument(
        "--benchmark-semantics-evidence",
        default=None,
        metavar="DIR",
        help=(
            "绑定官方方法文档、provider 映射和完整参考点位的本地证据目录；"
            "必须与 --benchmark-max-absolute-error 成对指定"
        ),
    )
    p_run.add_argument(
        "--benchmark-max-absolute-error",
        type=float,
        default=None,
        metavar="POINTS",
        help="逐交易日 provider 点位与官方参考点位允许的最大绝对误差；无默认值",
    )
    p_run.add_argument(
        "--benchmark-owner-approval",
        default=None,
        metavar="JSON",
        help="绑定精确 attestation 的 owner semantics 决策记录；不等于 campaign 默认选择",
    )
    p_run.add_argument(
        "--commission-rate",
        type=float,
        default=CORE_EXECUTION_CONTRACT.commission_rate,
        help="固定账户佣金率（非历史统一费率）",
    )
    p_run.add_argument(
        "--commission-min",
        type=float,
        default=CORE_EXECUTION_CONTRACT.commission_min,
        help="单笔最低佣金",
    )
    p_run.add_argument(
        "--stamp-tax-mode",
        default=CORE_EXECUTION_CONTRACT.stamp_tax_mode,
        choices=["historical", "fixed"],
        help="印花税使用历史分段或固定配置",
    )
    p_run.add_argument("--stamp-tax-rate", type=float, default=0.001, help="fixed 印花税率")
    p_run.add_argument("--transfer-fee-rate", type=float, default=0.00001, help="fixed 过户费率")
    p_run.add_argument(
        "--slippage",
        type=float,
        default=CORE_EXECUTION_CONTRACT.slippage_rate,
        help="滑点（默认 0.1%%）",
    )
    p_run.add_argument(
        "--impact-rate",
        type=float,
        default=CORE_EXECUTION_CONTRACT.impact_rate,
        help="100%% 参考成交量参与率下的冲击成本率",
    )
    p_run.add_argument(
        "--volume-cap",
        type=float,
        default=CORE_EXECUTION_CONTRACT.volume_participation,
        help="成交量参与率上限",
    )
    p_run.add_argument(
        "--volume-reference",
        default=CORE_EXECUTION_CONTRACT.volume_reference,
        choices=["previous_day", "open_auction", "none"],
        help="开盘成交量参考；默认上一交易日，避免未来数据",
    )
    p_run.add_argument(
        "--transfer-fee-mode",
        default=CORE_EXECUTION_CONTRACT.transfer_fee_mode,
        choices=["historical", "fixed"],
        help="过户费使用历史分段或固定配置",
    )
    p_run.add_argument(
        "--warmup-days", type=int, default=365, help="回测开始日前加载的日历日数（仅用于指标预热）"
    )
    p_run.add_argument(
        "--signal-price",
        default=CORE_EXECUTION_CONTRACT.signal_price,
        choices=["adjusted", "raw"],
        help="策略信号使用复权连续价或真实未复权价",
    )
    p_run.add_argument(
        "--corporate-actions",
        default=CORE_EXECUTION_CONTRACT.corporate_action_mode,
        choices=["factor_receivable", "factor_cash", "strict", "none"],
        help="公司行动：默认 strict 遇未解析事件报错；factor_receivable 仅是 DEMO 近似",
    )
    p_run.add_argument(
        "--unknown-st-policy",
        default=CORE_EXECUTION_CONTRACT.unknown_st_policy,
        choices=["assume_non_st", "block", "raise"],
        help="历史 ST 状态缺失时：假定非 ST（会警告）、禁成交或报错",
    )
    p_run.add_argument(
        "--max-stale-mark-sessions",
        type=int,
        default=CORE_EXECUTION_CONTRACT.max_stale_mark_sessions,
        help="持仓连续缺少收盘价的最大容忍交易日，超出即停止回测",
    )
    p_run.add_argument(
        "--forward-execution-session",
        default=None,
        help=(
            "只读到 --end 收盘后冻结到该执行日的理论订单；"
            "必须使用 sealed snapshot 和 StrategyArtifact"
        ),
    )
    p_run.add_argument(
        "--forward-decision-output",
        default=None,
        help="全新、不可覆盖的 forward decision JSON 路径",
    )
    p_run.add_argument(
        "--forward-replay-decision",
        default=None,
        help="读取既有 Runner 收盘决策并从原 start 全量重放到冻结 execution_session",
    )
    p_run.add_argument(
        "--forward-replay-output",
        default=None,
        help="全新、不可覆盖的 Runner forward replay JSON 路径",
    )
    p_run.add_argument("--save", action="store_true", help="保存到 reports/")
    p_run.add_argument(
        "--html",
        action="store_true",
        help="生成 HTML 报告并保存全部结果（隐含 --save）",
    )
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
