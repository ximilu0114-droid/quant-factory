"""Instantiate one immutable StrategyArtifact on the shared backtest interface."""

from __future__ import annotations

from collections.abc import Mapping

from src.backtest.signals import ClassStrategy, ExprStrategy, FuncStrategy
from src.strategy_factory.artifact import (
    StrategyArtifact,
    StrategyArtifactError,
    strategy_artifact_from_dict,
    validate_strategy_parameters,
)
from src.strategy_factory.validator import (
    ast_check,
    check_class_signature,
    check_function_signature,
    get_strategy_class_name,
    validate_expr,
    validate_factor_func,
    validate_full_strategy,
)


def instantiate_strategy_artifact(
    artifact: StrategyArtifact,
    *,
    parameters: Mapping[str, object] | None = None,
    strict_runtime_policy=None,
    state_contract: str | None = None,
):
    """Revalidate frozen code and adapt it to ``DailyBacktestRunner``.

    Timing, rebalance cadence, selection count, and constructor bounds come only
    from the artifact.  The platform does not add strategy-owned defaults.
    """
    if not isinstance(artifact, StrategyArtifact):
        raise TypeError("artifact 必须是 StrategyArtifact")
    strategy_artifact_from_dict(artifact.to_dict())
    if state_contract not in (None, "STATELESS_VERIFIED") or (
        state_contract is not None and strict_runtime_policy is None
    ):
        raise StrategyArtifactError("unsupported or unconfined state contract")
    normalized = validate_strategy_parameters(artifact, parameters)
    contract = artifact.contract
    if artifact.form == "expr":
        validation = validate_expr(artifact.code)
        if not validation.ok:
            raise StrategyArtifactError(f"StrategyArtifact expr 复验失败: {validation.error}")
        strategy = ExprStrategy(
            artifact.code,
            top_n=contract.selection_count,
            rebalance_every_sessions=contract.rebalance_every_sessions,
            strict_runtime_policy=strict_runtime_policy,
        )
    elif artifact.form == "func":
        if strict_runtime_policy is None:
            validation = validate_factor_func(artifact.code)
        else:
            validation = ast_check(artifact.code, allow_strategy_class=False)
            if validation.ok:
                validation = check_function_signature(artifact.code, "factor_func")
        if not validation.ok:
            raise StrategyArtifactError(f"StrategyArtifact func 复验失败: {validation.error}")
        strategy = FuncStrategy(
            artifact.code,
            top_n=contract.selection_count,
            rebalance_every_sessions=contract.rebalance_every_sessions,
            strict_runtime_policy=strict_runtime_policy,
        )
    else:
        if strict_runtime_policy is None:
            validation = validate_full_strategy(artifact.code)
        else:
            validation = ast_check(artifact.code, allow_strategy_class=True)
            if validation.ok:
                validation = check_class_signature(
                    artifact.code, get_strategy_class_name(artifact.code)
                )
        if not validation.ok:
            raise StrategyArtifactError(f"StrategyArtifact class 复验失败: {validation.error}")
        class_name = (
            validation.parsed
            if isinstance(validation.parsed, str)
            else get_strategy_class_name(artifact.code)
        )
        strategy = ClassStrategy(
            artifact.code,
            class_name=class_name,
            rebalance_every_sessions=contract.rebalance_every_sessions,
            selection_count=contract.selection_count,
            constructor_params=normalized,
            strict_runtime_policy=strict_runtime_policy,
            state_contract=state_contract,
        )
    strategy.strategy_artifact = artifact
    strategy.strategy_parameters = normalized
    return strategy


__all__ = ["instantiate_strategy_artifact"]
