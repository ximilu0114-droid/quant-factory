"""Public CLI entry points must block RESEARCH before payload work."""

from __future__ import annotations

import asyncio
import builtins
from types import SimpleNamespace

import pytest

from cli import anti_overfit, backtest, data, generate, optimize, web
from src.utils import paths as utils_paths


def _research_args(**extra):
    return SimpleNamespace(
        run_mode="research",
        protocol=None,
        start="2024-01-02",
        end="2024-12-31",
        **extra,
    )


def _forbid(name):
    def fail(*_args, **_kwargs):
        raise AssertionError(f"RESEARCH gate executed forbidden payload/I/O: {name}")

    return fail


class _ForbiddenRawDir:
    def exists(self):
        raise AssertionError("RESEARCH gate touched RAW_DIR")


@pytest.mark.parametrize(
    "entrypoint,args,owner,attribute",
    [
        pytest.param(
            backtest.cmd_run,
            _research_args(),
            backtest,
            "open_runtime_dev_session",
            id="backtest-run",
        ),
        pytest.param(
            generate.cmd_one,
            _research_args(request="test", form="func", backend="mock", top_n=5),
            generate,
            "generate_strategy",
            id="generate-one",
        ),
        pytest.param(
            generate.cmd_batch,
            _research_args(requests_json="must-not-read.json"),
            generate,
            "Path",
            id="generate-batch",
        ),
        pytest.param(
            optimize.cmd_param,
            _research_args(
                train_end="",
                valid_end="",
                strategy="double_ma",
            ),
            optimize,
            "get_spec",
            id="optimize-param",
        ),
        pytest.param(
            optimize.cmd_code_iter,
            _research_args(code_file="must-not-read.py"),
            optimize,
            "Path",
            id="optimize-code-iter",
        ),
        pytest.param(
            optimize.cmd_orchestrate,
            _research_args(),
            optimize,
            "_build_context",
            id="optimize-orchestrate",
        ),
        pytest.param(
            anti_overfit.cmd_holm,
            _research_args(input="must-not-read.json"),
            anti_overfit,
            "Path",
            id="anti-overfit-holm",
        ),
        pytest.param(
            data.cmd_list_universe,
            _research_args(),
            data,
            "list_pools",
            id="data-list-universe",
        ),
        pytest.param(
            data.cmd_pull,
            _research_args(),
            data,
            "ensure_dirs",
            id="data-pull",
        ),
        pytest.param(
            data.cmd_check,
            _research_args(table="daily"),
            data,
            "check_daily",
            id="data-check",
        ),
        pytest.param(
            data.cmd_convert,
            _research_args(),
            data,
            "ensure_dirs",
            id="data-convert",
        ),
    ],
)
def test_sync_entrypoints_block_research_before_payload(
    monkeypatch, entrypoint, args, owner, attribute
):
    monkeypatch.setattr(owner, attribute, _forbid(f"{owner.__name__}.{attribute}"))
    with pytest.raises(SystemExit, match=r"\[BLOCKED\].*尚未支持"):
        entrypoint(args)


def test_data_status_blocks_research_before_filesystem_io(monkeypatch):
    monkeypatch.setattr(utils_paths, "RAW_DIR", _ForbiddenRawDir())
    with pytest.raises(SystemExit, match=r"\[BLOCKED\].*尚未支持"):
        data.cmd_status(_research_args())


def test_web_serve_blocks_research_before_server_import(monkeypatch):
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "uvicorn" or name.startswith("src.web"):
            raise AssertionError(f"RESEARCH gate imported server payload: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(SystemExit, match=r"\[BLOCKED\].*尚未支持"):
        web.cmd_serve(_research_args(host="127.0.0.1"))


def test_async_anti_overfit_blocks_research_before_payload(monkeypatch):
    monkeypatch.setattr(
        anti_overfit,
        "_open_data_session",
        _forbid("anti_overfit._open_data_session"),
    )
    with pytest.raises(SystemExit, match=r"\[BLOCKED\].*尚未支持"):
        asyncio.run(anti_overfit.cmd_run(_research_args()))
