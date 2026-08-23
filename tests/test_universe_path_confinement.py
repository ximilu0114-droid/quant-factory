"""Regression tests for universe CSV path confinement."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data_layer import universe
from src.web.services import backtest


def _fail_if_read(*_args, **_kwargs):
    raise AssertionError("pd.read_csv must not receive an unsafe pool path")


@pytest.mark.parametrize("path_kind", ["outside_absolute", "parent_traversal", "symlink"])
def test_web_pool_csv_rejects_unsafe_paths_before_read(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    path_kind: str,
) -> None:
    root = tmp_path / "universe"
    root.mkdir()
    outside = tmp_path / "outside.csv"
    outside.write_text("ts_code\n000001.SZ\n", encoding="utf-8")
    if path_kind == "outside_absolute":
        pool_csv = str(outside)
    elif path_kind == "parent_traversal":
        pool_csv = "../outside.csv"
    else:
        linked = root / "linked.csv"
        linked.symlink_to(outside)
        pool_csv = str(linked)

    monkeypatch.setattr(universe, "UNIVERSE_DIR", root)
    monkeypatch.setattr(universe.pd, "read_csv", _fail_if_read)

    with pytest.raises((universe.UnsafeUniversePath, FileNotFoundError)):
        backtest.resolve_effective_pool(pool=None, pool_name=None, pool_csv=pool_csv)


def test_web_pool_csv_allows_universe_relative_and_in_root_absolute_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "universe"
    root.mkdir()
    csv_path = root / "allowed.csv"
    csv_path.write_text("ts_code\n000001.SZ\n", encoding="utf-8")
    monkeypatch.setattr(universe, "UNIVERSE_DIR", root)

    relative_codes, relative_source = backtest.resolve_effective_pool(
        pool=None, pool_name=None, pool_csv="allowed.csv"
    )
    absolute_codes, absolute_source = backtest.resolve_effective_pool(
        pool=None, pool_name=None, pool_csv=str(csv_path)
    )

    assert relative_codes == absolute_codes == ["000001.SZ"]
    assert relative_source == absolute_source == "csv:allowed"


def test_malicious_registered_pool_path_is_rejected_before_read(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "universe"
    root.mkdir()
    (root / "pools.json").write_text(
        json.dumps({"pools": {"evil": {"file": "../outside.csv"}}}), encoding="utf-8"
    )
    (tmp_path / "outside.csv").write_text("ts_code\n000001.SZ\n", encoding="utf-8")
    monkeypatch.setattr(universe, "UNIVERSE_DIR", root)
    monkeypatch.setattr(universe.pd, "read_csv", _fail_if_read)

    with pytest.raises(universe.UnsafeUniversePath, match="父目录遍历"):
        universe.get_pool("evil")


def test_registered_pool_path_inside_universe_is_readable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "universe"
    root.mkdir()
    (root / "safe.csv").write_text("ts_code\n000001.SZ\n", encoding="utf-8")
    (root / "pools.json").write_text(
        json.dumps({"pools": {"safe": {"file": "safe.csv"}}}), encoding="utf-8"
    )
    monkeypatch.setattr(universe, "UNIVERSE_DIR", root)

    assert universe.get_pool("safe") == ["000001.SZ"]
