from __future__ import annotations

from pathlib import Path

from src.research_protocol import BacktestKernel, default_protocol_path
from src.research_protocol.io import from_yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_default_protocol_fixes_the_accepted_execution_kernel() -> None:
    protocol = from_yaml(default_protocol_path())

    assert protocol.backtest_kernel == BacktestKernel.SELF_BUILT.value
    assert "backtest_kernel" not in protocol.tbd_user_fields()
    assert not hasattr(BacktestKernel, "QLIB_NATIVE")


def test_production_paths_do_not_invoke_qlib_native_executor() -> None:
    forbidden = (
        "qlib.backtest.executor",
        "SimulatorExecutor",
        "qlib.contrib.evaluate.backtest",
        "backtest_daily(",
    )
    offenders: list[str] = []
    for source_root in (PROJECT_ROOT / "src", PROJECT_ROOT / "cli"):
        for path in source_root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if any(token in text for token in forbidden):
                offenders.append(path.relative_to(PROJECT_ROOT).as_posix())

    assert offenders == []


def test_accepted_adr_is_present_and_preserves_nonclaims() -> None:
    adr = PROJECT_ROOT / "docs" / "adr" / "0001-retain-a-share-daily-runner.md"
    text = adr.read_text(encoding="utf-8")

    assert "Status: Accepted" in text
    assert "does not certify" in text
    assert "outside QuantFactory" in text
