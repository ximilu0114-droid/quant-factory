"""Web UI CLI 入口。

用法:
    python -m cli.web serve         # 启动 Web 服务（默认 127.0.0.1:8000）
    python -m cli.web open          # 启动并自动打开浏览器
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

# 让 from src.xxx import ... 能工作
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from cli._research_gate import add_run_gate_args, preflight
from src.research_protocol import RunPurpose
from src.utils.paths import LOGS_DIR


def cmd_serve(args):
    preflight(args, RunPurpose.WEB, research_capable=False)
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit("[BLOCKED] Web 原型只允许绑定本机回环地址")
    from src.web.runtime_config import configure_data_audit_ledger

    try:
        data_audit_ledger = configure_data_audit_ledger(getattr(args, "data_audit_ledger", None))
    except ValueError as exc:
        raise SystemExit(f"[BLOCKED] {exc}") from None
    import uvicorn

    from src.web.app import app

    host = args.host
    port = args.port

    if args.open:
        # 延迟 1.5s 后开浏览器，等服务起来
        def _open_browser():
            time.sleep(1.5)
            webbrowser.open(f"http://{host}:{port}")

        threading.Thread(target=_open_browser, daemon=True).start()

    # 让 uvicorn 的 log 写到项目统一日志目录，避免安装态硬编码系统临时路径。
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOGS_DIR / "qf_uvicorn.log"

    print(f"🚀 QuantFactory Web 启动中... http://{host}:{port}")
    print(f"   数据: {Path('data').resolve()}")
    print(f"   数据审计: {data_audit_ledger}")
    print(f"   报告: {Path('reports').resolve()}")
    print(f"   uvicorn 日志: {log_file}")
    print("   按 Ctrl+C 退出\n")

    log_config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "default": {
                "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            },
        },
        "handlers": {
            "file": {
                "class": "logging.FileHandler",
                "filename": str(log_file),
                "formatter": "default",
            },
            "stderr": {
                "class": "logging.StreamHandler",
                "formatter": "default",
            },
        },
        "root": {
            "handlers": ["file", "stderr"],
            "level": args.log_level.upper(),
        },
        "loggers": {
            "uvicorn": {
                "handlers": ["file", "stderr"],
                "level": args.log_level.upper(),
                "propagate": False,
            },
            "uvicorn.error": {
                "handlers": ["file", "stderr"],
                "level": args.log_level.upper(),
                "propagate": False,
            },
            "uvicorn.access": {
                "handlers": ["file", "stderr"],
                "level": args.log_level.upper(),
                "propagate": False,
            },
        },
    }
    uvicorn.run(
        app, host=host, port=port, log_level=args.log_level, access_log=True, log_config=log_config
    )


def main():
    parser = argparse.ArgumentParser(description="QuantFactory Web UI 启动器")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="启动 Web 服务")
    add_run_gate_args(p_serve)
    p_serve.add_argument("--host", default="127.0.0.1", help="绑定地址（默认仅本地）")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--open", action="store_true", help="自动打开浏览器")
    p_serve.add_argument(
        "--data-audit-ledger",
        default=None,
        help="显式选择所用 DEV snapshot 的原始 append-only 审计账本",
    )
    p_serve.add_argument(
        "--log-level", default="warning", choices=["critical", "error", "warning", "info", "debug"]
    )
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
