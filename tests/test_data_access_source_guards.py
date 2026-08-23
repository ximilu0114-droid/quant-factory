"""静态守卫：Qlib 与市场数据访问必须经由 data-access capability。"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.data_access import DataAccessDenied
from src.data_layer import qlib_converter, tushare_fetcher

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
QLIB_INIT_MODULE = Path("src/utils/qlib_init.py")
SESSION_MODULE = Path("src/data_access/session.py")
SNAPSHOT_MODULE = Path("src/data_access/snapshot.py")
ENTRYPOINT_DIRECTORIES = (Path("cli"), Path("src/web"))
PYTHON_SOURCE_DIRECTORIES = (Path("src"), Path("cli"), Path("scripts"), Path("tests"))
IGNORED_PARTS = {".git", ".venv", "__pycache__"}


def _python_files() -> list[Path]:
    files = set(REPOSITORY_ROOT.glob("*.py"))
    for directory in PYTHON_SOURCE_DIRECTORIES:
        files.update((REPOSITORY_ROOT / directory).rglob("*.py"))
    return sorted(
        path
        for path in files
        if not IGNORED_PARTS.intersection(path.relative_to(REPOSITORY_ROOT).parts)
    )


def _call_has_data_session(call: ast.Call) -> bool:
    return any(keyword.arg == "data_session" for keyword in call.keywords)


def _module_tree(relative_path: Path) -> ast.Module:
    path = REPOSITORY_ROOT / relative_path
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function: {name}")


def _method(tree: ast.Module, class_name: str, method_name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"missing method: {class_name}.{method_name}")


def _called_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _first_runtime_call(function: ast.FunctionDef) -> str | None:
    for statement in function.body:
        if (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            continue
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
            return _called_name(statement.value.func)
        return None
    return None


def test_only_qlib_init_helper_calls_qlib_init() -> None:
    violations: list[str] = []

    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        qlib_modules = {"qlib"}
        direct_init_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                qlib_modules.update(
                    alias.asname or alias.name for alias in node.names if alias.name == "qlib"
                )
            elif isinstance(node, ast.ImportFrom) and node.module == "qlib":
                direct_init_names.update(
                    alias.asname or alias.name for alias in node.names if alias.name == "init"
                )

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            is_module_init = (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "init"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in qlib_modules
            )
            is_direct_init = isinstance(node.func, ast.Name) and node.func.id in direct_init_names
            if (is_module_init or is_direct_init) and path.relative_to(
                REPOSITORY_ROOT
            ) != QLIB_INIT_MODULE:
                violations.append(f"{path.relative_to(REPOSITORY_ROOT)}:{node.lineno}")

    assert not violations, "Only src/utils/qlib_init.py may call qlib.init: " + ", ".join(
        violations
    )


def test_every_init_qlib_call_passes_data_session() -> None:
    violations: list[str] = []

    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            is_init_call = (isinstance(node.func, ast.Name) and node.func.id == "init_qlib") or (
                isinstance(node.func, ast.Attribute) and node.func.attr == "init_qlib"
            )
            if is_init_call and not _call_has_data_session(node):
                violations.append(f"{path.relative_to(REPOSITORY_ROOT)}:{node.lineno}")

    assert not violations, "init_qlib calls must pass data_session=: " + ", ".join(violations)


@pytest.mark.parametrize(
    ("function", "kwargs"),
    [
        (tushare_fetcher.fetch_stock_basic, {}),
        (tushare_fetcher.fetch_trade_cal, {"start": "2026-08-01", "end": "2026-08-02"}),
        (
            tushare_fetcher.fetch_daily,
            {"pool": ["000001.SZ"], "start": "2026-08-01", "end": "2026-08-02"},
        ),
        (
            tushare_fetcher.fetch_adj_factor,
            {"pool": ["000001.SZ"], "start": "2026-08-01", "end": "2026-08-02"},
        ),
        (
            tushare_fetcher.fetch_daily_basic,
            {"pool": ["000001.SZ"], "start": "2026-08-01", "end": "2026-08-02"},
        ),
        (qlib_converter.convert, {}),
    ],
)
def test_legacy_public_ingest_and_convert_entrypoints_remain_blocked(function, kwargs) -> None:
    """These public calls must stop before cache/network/filesystem access."""
    with pytest.raises(DataAccessDenied, match=r"\[BLOCKED\].*永久关闭"):
        function(**kwargs)


def test_public_mutation_entrypoints_call_their_permanent_guard_first() -> None:
    fetcher_tree = _module_tree(Path("src/data_layer/tushare_fetcher.py"))
    for name in (
        "fetch_stock_basic",
        "fetch_trade_cal",
        "fetch_daily",
        "fetch_adj_factor",
        "fetch_daily_basic",
    ):
        assert (
            _first_runtime_call(_function(fetcher_tree, name)) == "assert_mutable_ingest_available"
        )

    converter_tree = _module_tree(Path("src/data_layer/qlib_converter.py"))
    assert (
        _first_runtime_call(_function(converter_tree, "convert")) == "assert_conversion_available"
    )


def test_snapshot_writer_has_no_default_legacy_cache_roots() -> None:
    """M1 publishing must receive isolated staging roots explicitly from its caller."""
    tree = _module_tree(SNAPSHOT_MODULE)
    forbidden_names = {"RAW_DIR", "QLIB_DIR"}
    used = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id in forbidden_names
    }
    assert not used, "snapshot writer must not default to data/raw or data/qlib: " + ", ".join(
        sorted(used)
    )

    publish = _method(tree, "ImmutableDevSnapshotStore", "publish")
    source_root_index = [arg.arg for arg in publish.args.kwonlyargs].index("source_roots")
    assert publish.args.kw_defaults[source_root_index] is None


def test_sealed_session_constructs_gateway_from_verified_store_roots_only() -> None:
    tree = _module_tree(SESSION_MODULE)
    sealed = _function(tree, "open_sealed_dev_session")
    gateway_calls = [
        node
        for node in ast.walk(sealed)
        if isinstance(node, ast.Call) and _called_name(node.func) == "DevDataGateway"
    ]
    assert len(gateway_calls) == 1
    roots_keyword = next(keyword for keyword in gateway_calls[0].keywords if keyword.arg == "roots")
    assert isinstance(roots_keyword.value, ast.Dict)
    root_values = roots_keyword.value.values
    assert len(root_values) == 2
    for root in root_values:
        assert isinstance(root, ast.Subscript)
        assert isinstance(root.value, ast.Attribute)
        assert root.value.attr == "roots"
        assert isinstance(root.value.value, ast.Name)
        assert root.value.value.id == "published"

    forbidden_names = {"RAW_DIR", "QLIB_DIR"}
    assert not {
        node.id
        for node in ast.walk(sealed)
        if isinstance(node, ast.Name) and node.id in forbidden_names
    }


def test_cli_and_web_never_publish_a_legacy_session() -> None:
    """Compatibility sessions may read DEMO cache, but must never make it sealed."""
    violations: list[str] = []
    for directory in ENTRYPOINT_DIRECTORIES:
        for path in sorted((REPOSITORY_ROOT / directory).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            has_legacy_session = any(
                isinstance(node, ast.Call) and _called_name(node.func) == "open_legacy_dev_session"
                for node in ast.walk(tree)
            )
            has_publish = any(
                isinstance(node, ast.Call) and _called_name(node.func) == "publish"
                for node in ast.walk(tree)
            )
            if has_legacy_session and has_publish:
                violations.append(str(path.relative_to(REPOSITORY_ROOT)))

    assert not violations, "legacy cache must not reach a publish entrypoint: " + ", ".join(
        violations
    )


def test_only_snapshot_store_may_issue_sealed_attestations() -> None:
    """Application code may consume store attestations but cannot mint them."""
    violations: list[str] = []
    for directory in (Path("src"), Path("cli")):
        for path in sorted((REPOSITORY_ROOT / directory).rglob("*.py")):
            relative = path.relative_to(REPOSITORY_ROOT)
            if relative in {Path("src/data_access/gateway.py"), SNAPSHOT_MODULE}:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and _called_name(node.func) == "_attest_dev_snapshot":
                    violations.append(f"{relative}:{node.lineno}")

    assert not violations, "sealed attestations must originate in snapshot.py: " + ", ".join(
        violations
    )
