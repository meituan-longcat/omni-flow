"""全局 profile 开关解析（§9）。

决策：**全局单一开关，默认关闭**。整个进程一个布尔 ``_ENABLED``；on 则所有角色所有
切面打点，off 则热路径零开销（``record`` 第一行读 ``_ENABLED`` 快返回）。

开关来源两级（高 → 低）：
  1. env ``OMNI_FLOW_TIMELINE``：off（默认）/ on / trace
  2. graph/role config：``RoleImpl(config={"timeline": {"enabled": true}})``

运行期还可由 §7.5 会话化 profile（begin/end_profile_session）临时打开——那条路径直接
调 ``set_enabled(True)``，不经本模块的启动期解析。
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

_ENV_KEY = "OMNI_FLOW_TIMELINE"
_ENV_FLUSH = "OMNI_FLOW_TIMELINE_FLUSH_SEC"
_ENV_WINDOWS = "OMNI_FLOW_TIMELINE_WINDOWS"
_ENV_TDIGEST_DELTA = "OMNI_FLOW_TIMELINE_TDIGEST_DELTA"

# 进程级开关（模块变量）。record()/切面第一行读它，避免每次查 config dict。
_ENABLED: bool = False
# trace 模式：额外开 §6.3 全链面包屑（M4 使用）。
_TRACE: bool = False
# 请求级 trace 是原始 span 保留开关；由 profile session 在运行期打开。
_REQUEST_TRACE_ENABLED: bool = False
_REQUEST_TRACE_MAX_TRACES: int = 128
_REQUEST_TRACE_MAX_SPANS: int = 8192


def _truthy(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("1", "on", "true", "yes", "trace")
    return bool(v)


def resolve_enabled(
    config: Optional[Dict[str, Any]] = None,
    global_config: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, bool]:
    """解析启动期开关，返回 (enabled, trace)。优先级：env > 角色 config > 顶层 config。

    - env ``OMNI_FLOW_TIMELINE`` 显式设置时以它为准（off 也算显式，覆盖 config）。
    - 否则**统一从顶层 config.yaml 的 `timeline:` 块读**（`global_config["timeline"]`）——
      配一处，全角色进程都读同一处（launch 给每个角色注入完整 config.yaml 作
      global_config）。
    - 角色级 `config["timeline"]` 若存在则覆盖顶层（个别角色想单独开/关时用）。
    """
    env_val = os.environ.get(_ENV_KEY)
    if env_val is not None:
        enabled = _truthy(env_val)
        trace = env_val.strip().lower() == "trace"
        return enabled, trace

    # 顶层统一配置为底座，角色级配置覆盖。
    tl_cfg: Dict[str, Any] = {}
    top = (global_config or {}).get("timeline")
    if isinstance(top, dict):
        tl_cfg.update(top)
    role = (config or {}).get("timeline")
    if isinstance(role, dict):
        tl_cfg.update(role)

    enabled = _truthy(tl_cfg.get("enabled", False))
    trace = _truthy(tl_cfg.get("trace", False))
    return enabled, trace


def apply(
    config: Optional[Dict[str, Any]] = None,
    global_config: Optional[Dict[str, Any]] = None,
) -> bool:
    """解析并写入进程级开关。返回最终 enabled。RoleImpl.__init__ 早期调一次。"""
    global _ENABLED, _TRACE, _REQUEST_TRACE_ENABLED
    global _REQUEST_TRACE_MAX_TRACES, _REQUEST_TRACE_MAX_SPANS
    _ENABLED, _TRACE = resolve_enabled(config, global_config)
    tl_cfg: Dict[str, Any] = {}
    for source in ((global_config or {}).get("timeline"), (config or {}).get("timeline")):
        if isinstance(source, dict):
            tl_cfg.update(source)
    request_cfg = tl_cfg.get("request_trace")
    if isinstance(request_cfg, dict):
        _REQUEST_TRACE_ENABLED = _truthy(request_cfg.get("enabled", False))
        try:
            _REQUEST_TRACE_MAX_TRACES = max(1, int(request_cfg.get("max_traces", 128)))
            _REQUEST_TRACE_MAX_SPANS = max(1, int(request_cfg.get("max_spans_per_trace", 8192)))
        except (TypeError, ValueError):
            _REQUEST_TRACE_MAX_TRACES = 128
            _REQUEST_TRACE_MAX_SPANS = 8192
    else:
        _REQUEST_TRACE_ENABLED = False
        _REQUEST_TRACE_MAX_TRACES = 128
        _REQUEST_TRACE_MAX_SPANS = 8192
    return _ENABLED


def is_enabled() -> bool:
    return _ENABLED


def is_trace() -> bool:
    return _TRACE


def request_trace_enabled() -> bool:
    return _REQUEST_TRACE_ENABLED


def request_trace_limits() -> Tuple[int, int]:
    """返回 ``(max_traces, max_spans_per_trace)``。"""
    return _REQUEST_TRACE_MAX_TRACES, _REQUEST_TRACE_MAX_SPANS


def set_enabled(value: bool) -> None:
    """运行期开关（§7.5 会话化 profile 用）。"""
    global _ENABLED
    _ENABLED = bool(value)


def set_request_trace_enabled(value: bool) -> None:
    """运行期请求明细开关（随 start/end profile session 切换）。"""
    global _REQUEST_TRACE_ENABLED
    _REQUEST_TRACE_ENABLED = bool(value)


# ── 辅助参数 ──────────────────────────────────────────────────────────────

def flush_interval_sec() -> float:
    try:
        return float(os.environ.get(_ENV_FLUSH, "5"))
    except ValueError:
        return 5.0


def windows_sec() -> Tuple[int, ...]:
    """滑窗档位（秒）。默认 60/300/900 = 1min/5min/15min（§4.4）。"""
    raw = os.environ.get(_ENV_WINDOWS)
    if not raw:
        return (60, 300, 900)
    try:
        return tuple(int(x) for x in raw.split(",") if x.strip())
    except ValueError:
        return (60, 300, 900)


def tdigest_delta() -> float:
    try:
        return float(os.environ.get(_ENV_TDIGEST_DELTA, "100"))
    except ValueError:
        return 100.0
