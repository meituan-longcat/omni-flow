"""
ray_env_guard — Ray 启动时的环境变量保护工具
===============================================

问题根因
--------
Ray 的 idle worker 是 raylet fork 出的子进程，完整继承 driver 的 os.environ。
LD_PRELOAD 中若含有 DolphinFS 客户端预加载库，raylet 并发批量 fork 几十个
worker 时，每个进程在 C 库初始化阶段（Python 解释器启动之前）都要初始化
DolphinFS 客户端连接，造成大量并发连接请求拥塞，进程卡死在 dlopen/_init
阶段，无法向 raylet 注册，最终 CoreWorker.connect() 永久阻塞。

同理，PYTHONPATH 中若含有大量 NFS 挂载路径，idle worker 并发 stat 这些路径
也会造成类似拥塞。

解决思路
--------
ray.init() 之前，临时从 LD_PRELOAD / PYTHONPATH 中去掉不必要的条目；
ray.init() 返回后（raylet 已完成 idle worker pool 的 fork）再恢复原始值，
保证 driver 进程后续正常访问 NFS 文件系统。

具体 actor 进程所需的 LD_PRELOAD / PYTHONPATH 由 worker.py _create_actor()
中的 runtime_env.env_vars 单独注入，不受此处过滤影响。

用法（在 cli.py / 其他调用 ray.init() 的地方）
---------------------------------------------
    from omni_flow.deploy.launch.ray_env_guard import ray_env_guard

    with ray_env_guard():
        ray.init(...)

可通过环境变量 OMNI_FLOW_RAY_ENV_GUARD 禁用（置为 "0" 或 "false"）：

    OMNI_FLOW_RAY_ENV_GUARD=0 omni-flow serve ...

也可通过环境变量自定义过滤规则（JSON 格式，覆盖默认值）：

    OMNI_FLOW_RAY_LD_PRELOAD_BLOCKLIST='["dolphinfs","libnccl"]' omni-flow serve ...
    OMNI_FLOW_RAY_PYTHONPATH_BLOCKLIST='["/mnt/","/nfs/"]' omni-flow serve ...
"""

import os
import json
import logging
from contextlib import contextmanager
from typing import List

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 默认过滤规则（可通过环境变量覆盖）
# ---------------------------------------------------------------------------

# LD_PRELOAD 中包含以下任一子串的条目将被临时移除
_DEFAULT_LD_PRELOAD_BLOCKLIST: List[str] = ["dolphinfs"]

# PYTHONPATH 中以以下任一前缀开头的条目将被临时移除
_DEFAULT_PYTHONPATH_BLOCKLIST: List[str] = ["/mnt/"]


def _load_blocklist(env_key: str, default: List[str]) -> List[str]:
    """从环境变量加载 JSON 列表，若未设置则返回默认值。"""
    raw = os.environ.get(env_key, "")
    if not raw:
        return default
    try:
        result = json.loads(raw)
        if isinstance(result, list):
            return [str(x) for x in result]
    except (json.JSONDecodeError, TypeError):
        logger.warning(
            f"[ray_env_guard] 无法解析 {env_key}={raw!r}，使用默认值 {default}"
        )
    return default


def _filter_colon_separated(value: str, blocklist: List[str],
                             match_mode: str = "contains") -> str:
    """
    过滤冒号分隔的路径列表，去掉匹配 blocklist 的条目。

    Args:
        value:      冒号分隔的原始字符串（如 LD_PRELOAD / PYTHONPATH 的值）
        blocklist:  屏蔽关键字列表
        match_mode: "contains" — 条目包含关键字即过滤；
                    "startswith" — 条目以关键字开头即过滤

    Returns:
        过滤后的冒号分隔字符串（空条目自动剔除）
    """
    if not value:
        return value
    kept = []
    for entry in value.split(":"):
        if not entry:
            continue
        if match_mode == "startswith":
            if any(entry.startswith(kw) for kw in blocklist):
                continue
        else:  # contains
            if any(kw.lower() in entry.lower() for kw in blocklist):
                continue
        kept.append(entry)
    return ":".join(kept)


# ---------------------------------------------------------------------------
# 核心 context manager
# ---------------------------------------------------------------------------

@contextmanager
def ray_env_guard(
    ld_preload_blocklist: List[str] | None = None,
    pythonpath_blocklist: List[str] | None = None,
):
    """
    Context manager：在 ray.init() 前临时剔除 LD_PRELOAD / PYTHONPATH 中
    会导致 idle worker 卡死的条目，退出时自动恢复。

    Args:
        ld_preload_blocklist:  覆盖默认的 LD_PRELOAD 屏蔽列表；
                               None 则读取环境变量 OMNI_FLOW_RAY_LD_PRELOAD_BLOCKLIST，
                               若未设置则使用内置默认值。
        pythonpath_blocklist:  覆盖默认的 PYTHONPATH 屏蔽列表；
                               None 则读取环境变量 OMNI_FLOW_RAY_PYTHONPATH_BLOCKLIST，
                               若未设置则使用内置默认值。

    Example::

        with ray_env_guard():
            ray.init(...)
    """
    # 全局开关：OMNI_FLOW_RAY_ENV_GUARD=0 / false 可禁用
    guard_enabled = os.environ.get("OMNI_FLOW_RAY_ENV_GUARD", "1").strip().lower()
    if guard_enabled in ("0", "false", "no", "off"):
        logger.debug("[ray_env_guard] 已通过 OMNI_FLOW_RAY_ENV_GUARD 禁用，跳过环境变量过滤")
        yield
        return

    # 解析过滤规则
    ld_blocklist = (
        ld_preload_blocklist
        if ld_preload_blocklist is not None
        else _load_blocklist("OMNI_FLOW_RAY_LD_PRELOAD_BLOCKLIST", _DEFAULT_LD_PRELOAD_BLOCKLIST)
    )
    py_blocklist = (
        pythonpath_blocklist
        if pythonpath_blocklist is not None
        else _load_blocklist("OMNI_FLOW_RAY_PYTHONPATH_BLOCKLIST", _DEFAULT_PYTHONPATH_BLOCKLIST)
    )

    saved: dict[str, str | None] = {}

    # --- 处理 LD_PRELOAD ---
    # start.sh 可能已经过滤并将原始值保存到 OMNI_FLOW_ORIG_LD_PRELOAD；
    # 若已处理则直接记录原始值供恢复，无需重复过滤。
    orig_ld_preload = os.environ.get("OMNI_FLOW_ORIG_LD_PRELOAD")
    if orig_ld_preload is not None:
        saved["LD_PRELOAD"] = orig_ld_preload
        logger.info(
            "[ray_env_guard] DolphinFS 已由 start.sh 从 LD_PRELOAD 中移除，"
            "ray.init() 完成后将恢复原始值"
        )
    else:
        ld_preload = os.environ.get("LD_PRELOAD", "")
        if ld_preload:
            filtered = _filter_colon_separated(ld_preload, ld_blocklist, "contains")
            if filtered != ld_preload:
                removed = len(ld_preload.split(":")) - len([e for e in filtered.split(":") if e])
                logger.info(
                    f"[ray_env_guard] 临时从 LD_PRELOAD 中移除 {removed} 个阻塞条目"
                    f"（关键字：{ld_blocklist}），防止 idle worker 卡死"
                )
                saved["LD_PRELOAD"] = ld_preload
                if filtered:
                    os.environ["LD_PRELOAD"] = filtered
                else:
                    os.environ.pop("LD_PRELOAD", None)

    # --- 处理 PYTHONPATH ---
    pythonpath = os.environ.get("PYTHONPATH", "")
    if pythonpath:
        filtered_py = _filter_colon_separated(pythonpath, py_blocklist, "startswith")
        if filtered_py != pythonpath:
            removed = len(pythonpath.split(":")) - len([e for e in filtered_py.split(":") if e])
            logger.info(
                f"[ray_env_guard] 临时从 PYTHONPATH 中移除 {removed} 个 NFS 路径"
                f"（前缀：{py_blocklist}），防止 idle worker 卡死"
            )
            saved["PYTHONPATH"] = pythonpath
            if filtered_py:
                os.environ["PYTHONPATH"] = filtered_py
            else:
                os.environ.pop("PYTHONPATH", None)

    # Ray starts workers through bash -c. SSH client markers make Bash read
    # ~/.bashrc again, which can overwrite the actor's explicit runtime_env.
    for key in ("SSH_CLIENT", "SSH2_CLIENT"):
        if key in os.environ:
            saved[key] = os.environ.pop(key)

    try:
        yield
    finally:
        # 无论 ray.init() 成功还是失败，都恢复原始环境变量
        for key, val in saved.items():
            if val is not None:
                os.environ[key] = val
            else:
                os.environ.pop(key, None)
        if saved:
            logger.info(f"[ray_env_guard] 已恢复环境变量：{list(saved.keys())}")
