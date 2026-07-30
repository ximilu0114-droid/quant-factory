"""Qlib 初始化辅助。

解决 Qlib 在 macOS 上 joblib 多进程初始化慢的问题：
默认 joblib_backend='loky'，会用 spawn 启动多进程，加载 DatasetsLoader
非常慢。改成 'threading'（单进程内多线程）即可。
"""
from __future__ import annotations

from pathlib import Path

import qlib
from qlib.config import C


_QLIB_INITIALIZED = False


def init_qlib(provider_uri: str | Path = "data/qlib", region: str = "cn") -> None:
    """初始化 Qlib（单进程线程后端，避免 macOS 上的 spawn 慢问题）。"""
    global _QLIB_INITIALIZED
    if _QLIB_INITIALIZED:
        return
    C.joblib_backend = "threading"  # 关键：避免多进程
    C.joblib_parallel_calls = 1
    qlib.init(provider_uri=str(provider_uri), region=region)
    _QLIB_INITIALIZED = True
