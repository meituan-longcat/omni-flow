"""
omni_flow 统一日志初始化模块

使用方式：
    # 1. 每个模块只需按标准方式获取 logger，无需关心初始化：
    from omni_flow.utils.logging import get_logger
    logger = get_logger(__name__)

    # 2. 进程入口（main 函数）显式指定级别：
    from omni_flow.utils.logging import setup_logging
    setup_logging(level="INFO")   # 或 "DEBUG" / "WARNING" 等

设计原则：
    - 本模块在被 import 时会检查 root logger 是否已有 handler，
      若没有则自动用默认格式（INFO 级别）初始化一次，保证任何子进程
      import omni_flow 包时都能得到合理的日志输出，不再依赖调用方是否
      手动调用过 logging.basicConfig。
    - 进程入口调用 setup_logging() 时使用 force=True 强制覆盖，
      解决第三方库（如 sglang/torch）抢先初始化导致级别失效的问题。
    - 日志级别通过环境变量 OMNI_FLOW_LOG_LEVEL 在父子进程间传递，
      spawn 模式的子进程启动时会自动读取并应用。
    - 若环境变量 OMNI_FLOW_LOG_FILE 存在，则同时写入指定日志文件，
      每个角色 Actor 设置各自的文件路径，实现日志分离。
"""

import os
import logging
from typing import Optional

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

_ENV_KEY      = "OMNI_FLOW_LOG_LEVEL"   # 跨进程传递日志级别的环境变量
_ENV_LOG_FILE = "OMNI_FLOW_LOG_FILE"    # 单独日志文件路径（每个角色 Actor 各自一个）
_ENV_DATAFLOW_KEY = "OMNI_FLOW_DATAFLOW_LEVEL"  # 业务详细日志(omni_flow.dataflow.*)独立级别
_DATAFLOW_LOGGER_PREFIX = "omni_flow.dataflow"
_DEFAULT_LEVEL = "INFO"
_DEFAULT_FORMAT = "%(asctime)s [%(levelname)s] %(name)s - %(message)s"
_DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# 需要压制到 WARNING 级别的第三方噪音 logger 列表。
_NOISY_LOGGERS = [
    "urllib3",
    "urllib3.connectionpool",
    "requests",
    "requests.packages.urllib3",
    "aiohttp",
    "aiohttp.access",
    "aiohttp.server",
    "aiohttp.client",
    "httpx",
    "httpcore",
    "pycat"
]

# --------------------------------------------------------------------------- #
# 公开 API
# --------------------------------------------------------------------------- #

def setup_logging(
    level: Optional[str] = None,
    fmt: str = _DEFAULT_FORMAT,
    datefmt: str = _DEFAULT_DATE_FORMAT,
    force: bool = True,
) -> None:
    """
    初始化/重新配置 root logger。

    在进程入口（main 函数）中调用，level 优先级：
        1. 显式传入的 level 参数
        2. 环境变量 OMNI_FLOW_LOG_LEVEL
        3. 默认值 INFO

    同时将最终生效的级别写回环境变量，供后续 spawn 子进程继承。
    会自动压制 urllib3/requests/aiohttp 等第三方库的 INFO 级别连接日志。

    若环境变量 OMNI_FLOW_LOG_FILE 存在，则额外向该文件输出日志。

    Args:
        level:   日志级别字符串，如 "DEBUG" / "INFO" / "WARNING"。
                 传 None 时从环境变量读取，仍为 None 则用默认值。
        fmt:     日志格式字符串。
        datefmt: 时间格式字符串。
        force:   是否强制覆盖已有 handler（默认 True）。
    """
    effective_level = _resolve_level(level)

    # 写回环境变量，spawn 子进程通过继承环境变量自动获得相同级别
    os.environ[_ENV_KEY] = effective_level

    logging.basicConfig(
        level=getattr(logging, effective_level),
        format=fmt,
        datefmt=datefmt,
        force=force,
    )

    # 若环境变量指定了日志文件，则添加 FileHandler
    log_file = os.environ.get(_ENV_LOG_FILE, "").strip()
    if log_file:
        _add_file_handler(log_file, effective_level, fmt, datefmt)

    _suppress_noisy_loggers()
    _apply_dataflow_level()


def getLogger(name: str) -> logging.Logger:
    """
    获取指定名称的 logger。

    在模块顶层调用替代 ``logging.getLogger(__name__)``，
    确保 root logger 在任何情况下都已完成基础初始化。

    Args:
        name: logger 名称，通常传 ``__name__``。

    Returns:
        logging.Logger 实例。
    """
    _ensure_default_initialized()
    return logging.getLogger(name)


# --------------------------------------------------------------------------- #
# 内部实现
# --------------------------------------------------------------------------- #

_initialized = False        # 模块级标志，避免重复初始化
_file_handler_paths: set = set()  # 已添加的 FileHandler 路径，避免重复


def _resolve_level(level: Optional[str]) -> str:
    """按优先级解析最终日志级别字符串（大写）。"""
    if level is not None:
        return level.upper()
    env_val = os.environ.get(_ENV_KEY, "").strip().upper()
    if env_val and hasattr(logging, env_val):
        return env_val
    return _DEFAULT_LEVEL


def _add_file_handler(
    log_file: str,
    level: str,
    fmt: str = _DEFAULT_FORMAT,
    datefmt: str = _DEFAULT_DATE_FORMAT,
) -> None:
    """为 root logger 添加 FileHandler，若该文件尚未添加过。"""
    global _file_handler_paths
    if log_file in _file_handler_paths:
        return
    try:
        import pathlib
        pathlib.Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(getattr(logging, level))
        fh.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
        logging.getLogger().addHandler(fh)
        _file_handler_paths.add(log_file)
    except Exception as e:
        logging.getLogger(__name__).warning(f"Failed to add FileHandler '{log_file}': {e}")


def _suppress_noisy_loggers() -> None:
    """
    将第三方噪音 logger 的级别提升到 WARNING，屏蔽 INFO 级别的连接日志。
    """
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def _ensure_default_initialized() -> None:
    """
    若 root logger 尚未配置任何 handler，则用默认参数（从环境变量读取级别）
    自动初始化一次。
    这样子进程（spawn）import omni_flow 包时无需显式调用 setup_logging
    也能获得正确的日志格式和级别。
    """
    global _initialized
    if _initialized:
        return

    root = logging.getLogger()
    if not root.handlers:
        # root logger 完全空白（常见于 spawn 子进程），执行自动初始化
        effective_level = _resolve_level(None)
        logging.basicConfig(
            level=getattr(logging, effective_level),
            format=_DEFAULT_FORMAT,
            datefmt=_DEFAULT_DATE_FORMAT,
            # 不加 force=True：此处只做兜底初始化，不覆盖已有配置
        )

    # 若环境变量指定了日志文件，则在这里也添加 FileHandler
    log_file = os.environ.get(_ENV_LOG_FILE, "").strip()
    if log_file:
        effective_level = _resolve_level(None)
        _add_file_handler(log_file, effective_level)

    _suppress_noisy_loggers()
    _apply_dataflow_level()
    _initialized = True


def _apply_dataflow_level() -> None:
    """
    独立控制 ``omni_flow.dataflow.*`` 层级的日志级别。

    业务详细日志（如 request_cache/sglang_backend/memory_pool 的中间状态）
    走 ``omni_flow.dataflow.<module>`` 命名空间。通过环境变量 ``OMNI_FLOW_DATAFLOW_LEVEL``
    单独打开，避免和框架级 DEBUG (如 ServiceRegistry heartbeat) 混在一起。

    优先级：
        1. OMNI_FLOW_DATAFLOW_LEVEL   → 只把 omni_flow.dataflow 层级设为该级别
        2. 未设置                     → 继承 root logger 级别（正常行为）
    """
    dataflow_level = os.environ.get(_ENV_DATAFLOW_KEY, "").strip().upper()
    dataflow_logger = logging.getLogger(_DATAFLOW_LOGGER_PREFIX)
    if dataflow_level and hasattr(logging, dataflow_level):
        dataflow_logger.setLevel(getattr(logging, dataflow_level))
        # propagate=True (默认)，日志仍会走 root 的 handler，只是被自身的
        # level 过滤；这样 file/stream handler 无需重复配置。
    else:
        # 未指定时清除 override，恢复继承。
        dataflow_logger.setLevel(logging.NOTSET)
