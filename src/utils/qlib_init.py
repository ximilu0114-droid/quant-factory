"""Qlib 初始化辅助。

解决 Qlib 在 macOS 上 joblib 多进程初始化慢的问题：
默认 joblib_backend='loky'，会用 spawn 启动多进程，加载 DatasetsLoader
非常慢。改成 'threading'（单进程内多线程）即可。
"""

from __future__ import annotations

from threading import RLock

import qlib
from qlib.config import C

from src.data_access import DataAccessDenied, DevDataSession
from src.utils.redaction import redact_secrets

_QLIB_INIT_CONFIG: tuple[str, str] | None = None
# Qlib 的 provider/config/cache 是进程级全局状态。Provider 在读取一整批
# feature 时持有同一把可重入锁，避免另一个线程中途切换数据目录。
QLIB_STATE_LOCK = RLock()


def init_qlib(
    *,
    data_session: DevDataSession,
    region: str = "cn",
) -> None:
    """初始化 Qlib，并确保进程内切换数据源时不会继续读取旧库。

    相同配置重复调用是幂等的；provider 或 region 改变时必须让 Qlib
    清理全局缓存并重新注册。只用一个 ``initialized`` 布尔值会让后续
    FileFeatureStorage 静默连接到第一次初始化的数据目录。
    """
    global _QLIB_INIT_CONFIG

    with QLIB_STATE_LOCK:
        if not isinstance(data_session, DevDataSession):
            raise DataAccessDenied("Qlib 初始化缺少 DEV data session")
        resolved_provider = str(data_session.qlib_root())
        normalized_region = str(region).lower()
        requested = (resolved_provider, normalized_region)
        if _QLIB_INIT_CONFIG == requested:
            return

        try:
            qlib.init(
                provider_uri=resolved_provider,
                region=normalized_region,
                clear_mem_cache=True,
            )
        except Exception as exc:
            # qlib.init 可能已经清空旧缓存，失败后不能继续把旧配置视为有效。
            _QLIB_INIT_CONFIG = None
            raise RuntimeError(
                "Qlib 初始化失败："
                f"provider_uri={resolved_provider!r}, region={normalized_region!r}; "
                f"cause={redact_secrets(f'{type(exc).__name__}: {exc}')}"
            ) from exc
        # qlib.init 内部的 C.set() 会重置该配置，必须在初始化成功后覆盖。
        C.joblib_backend = "threading"  # 关键：避免 macOS spawn 多进程
        _QLIB_INIT_CONFIG = requested
