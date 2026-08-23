from __future__ import annotations

import inspect
import sys

from cli import backtest, optimize
from src.backtest.core_contract import (
    CORE_EXECUTION_CONTRACT,
    CORE_EXECUTION_CONTRACT_VERSION,
)
from src.backtest.file_exchange import FileFeatureExchange
from src.backtest.runner import DailyBacktestRunner
from src.web.services import backtest as web_backtest

FROZEN_V1_HASH = "a50ea683a204f3df9ddbee0a295b70ef60031d07551911b182af78690352db04"


def test_core_execution_contract_v1_is_content_addressed() -> None:
    assert CORE_EXECUTION_CONTRACT.schema_version == CORE_EXECUTION_CONTRACT_VERSION
    assert CORE_EXECUTION_CONTRACT.contract_hash == FROZEN_V1_HASH
    assert CORE_EXECUTION_CONTRACT.to_dict() == {
        "schema_version": "quantfactory.core-execution.v1",
        "execution_time": "next_open",
        "signal_time": "close",
        "signal_price": "adjusted",
        "corporate_action_mode": "strict",
        "unknown_st_policy": "block",
        "commission_rate": 0.00015,
        "commission_min": 5.0,
        "stamp_tax_mode": "historical",
        "transfer_fee_mode": "historical",
        "slippage_rate": 0.001,
        "impact_rate": 0.0,
        "volume_participation": 0.1,
        "volume_reference": "previous_day",
        "trade_unit": 100,
        "max_stale_mark_sessions": 20,
    }


def test_backtest_cli_defaults_are_frozen_to_core_contract(monkeypatch) -> None:
    captured = []
    monkeypatch.setattr(backtest, "_setup_logger", lambda: None)
    monkeypatch.setattr(backtest, "cmd_run", captured.append)
    monkeypatch.setattr(sys, "argv", ["backtest", "run"])

    backtest.main()

    args = captured[0]
    assert args.signal_price == CORE_EXECUTION_CONTRACT.signal_price
    assert args.corporate_actions == CORE_EXECUTION_CONTRACT.corporate_action_mode
    assert args.unknown_st_policy == CORE_EXECUTION_CONTRACT.unknown_st_policy
    assert args.commission_rate == CORE_EXECUTION_CONTRACT.commission_rate
    assert args.commission_min == CORE_EXECUTION_CONTRACT.commission_min
    assert args.slippage == CORE_EXECUTION_CONTRACT.slippage_rate
    assert args.impact_rate == CORE_EXECUTION_CONTRACT.impact_rate
    assert args.volume_cap == CORE_EXECUTION_CONTRACT.volume_participation
    assert args.volume_reference == CORE_EXECUTION_CONTRACT.volume_reference
    assert args.max_stale_mark_sessions == CORE_EXECUTION_CONTRACT.max_stale_mark_sessions


def test_optimization_and_service_defaults_fail_closed(monkeypatch) -> None:
    captured = []
    monkeypatch.setattr(optimize, "cmd_code_iter", captured.append)
    monkeypatch.setattr(sys, "argv", ["optimize", "code-iter", "--code-file", "unused.py"])

    optimize.main()

    args = captured[0]
    assert args.corporate_actions == CORE_EXECUTION_CONTRACT.corporate_action_mode
    assert args.unknown_st_policy == CORE_EXECUTION_CONTRACT.unknown_st_policy
    web_signature = inspect.signature(web_backtest.run)
    assert (
        web_signature.parameters["corporate_actions"].default
        == CORE_EXECUTION_CONTRACT.corporate_action_mode
    )
    assert (
        web_signature.parameters["unknown_st_policy"].default
        == CORE_EXECUTION_CONTRACT.unknown_st_policy
    )


def test_library_defaults_fail_closed() -> None:
    runner_signature = inspect.signature(DailyBacktestRunner)
    exchange_signature = inspect.signature(FileFeatureExchange)
    assert runner_signature.parameters["corporate_action_mode"].default == "strict"
    assert exchange_signature.parameters["unknown_st_policy"].default == "block"
