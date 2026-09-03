"""框架级分布式 timeline / profiling 工具（§0）。

公共 API：
  - ``record(tag, *, attrs=None)``：用户在 forward 内打点（§8.1）。仅 forward 内生效
    （靠 contextvars 取当前 span）；关闭态或 forward 外为 no-op。
  - ``timeline_enabled()``：查进程开关。
  - ``get_recorder()`` / ``set_recorder()``：进程级 TimelineRecorder 句柄（RoleImpl 建）。
  - ``get_local_report()``：本进程文本报表（调试）。

框架内部切面（§5）直接用 ``get_recorder()`` 的 open_span/record/close_span，不走
用户 ``record``（因为它们持有显式 SpanKey，不依赖 contextvars）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from omni_flow.control_flow.timeline import clock, config
from omni_flow.control_flow.timeline.context import (
    get_current_span,
    reset_current_span,
    set_current_span,
)
from omni_flow.control_flow.timeline.event import Event, Span, SpanKey
from omni_flow.control_flow.timeline.recorder import TimelineRecorder

logger = logging.getLogger(__name__)

# 进程级 recorder 句柄。RoleImpl.__init__ 建好后 set_recorder。
_RECORDER: Optional[TimelineRecorder] = None
_warned_no_span = False


def set_recorder(recorder: TimelineRecorder) -> None:
    global _RECORDER
    _RECORDER = recorder


def get_recorder() -> Optional[TimelineRecorder]:
    return _RECORDER


def setup(role_name: str, config_arg: Optional[Dict[str, Any]] = None,
          global_config: Optional[Dict[str, Any]] = None) -> TimelineRecorder:
    """一次性装配进程级 timeline：解析开关 → 建 recorder → 注册 → 按需启动后台聚合。

    RoleImpl.__init__ 一行调用，返回 recorder 本体（既是打点入口 .mark/.value/.timed，
    又持有 aggregator / span 管理）。整合了原先散在 __init__ 里的 config.apply /
    TimelineRecorder / set_recorder / start 四步——单一对象，无门面包裹。
    """
    enabled = config.apply(config_arg, global_config)
    recorder = TimelineRecorder(role_name)
    set_recorder(recorder)
    if enabled:
        recorder.start()
    logger.info(
        "[timeline] role=%s enabled=%s request_trace_enabled=%s "
        "(role_cfg_has_timeline=%s global_cfg_has_timeline=%s)",
        role_name, enabled, config.request_trace_enabled(),
        isinstance((config_arg or {}).get("timeline"), dict),
        isinstance((global_config or {}).get("timeline"), dict),
    )
    return recorder


def timeline_enabled() -> bool:
    return config.is_enabled()


def record(tag: str, *, attrs: Optional[Dict[str, Any]] = None) -> None:
    """用户打点（§8.1）。仅在 forward 内、profile 开启时生效，否则 no-op。

    tag 不应以 "_" 开头（框架保留前缀）；若用户传了会自动加前缀区分。
    """
    if not config.is_enabled():
        return
    rec = _RECORDER
    if rec is None:
        return
    key = get_current_span()
    if key is None:
        global _warned_no_span
        if not _warned_no_span:
            _warned_no_span = True
            logger.debug("[timeline] record(%r) outside forward span context; no-op", tag)
        return
    # 用户 tag 去掉保留前缀（避免和框架点混淆）
    user_tag = tag[1:] if tag.startswith("_") else tag
    rec.record(key, user_tag, attrs=attrs)


def record_value(name: str, value: float) -> None:
    """记录一个数值（计数/大小等，如 batch_size、n_tokens、queue_len）。

    与 ``record``（时间戳，取差得区间）不同：value 不取差，直接统计该数字本身的
    count / avg / min / max / 分位。报表里以 "<iface>/#<name>" 展示（# 前缀标识计数）。
    仅 forward 内 + 开关开启时生效，否则 no-op。
    """
    if not config.is_enabled():
        return
    rec = _RECORDER
    if rec is None:
        return
    key = get_current_span()
    if key is None:
        return
    user_name = name[1:] if name.startswith("_") else name
    rec.record_value(key, user_name, value)


def record_for(span_key: "SpanKey", tag: str, *,
               attrs: Optional[Dict[str, Any]] = None,
               ts: Optional[float] = None) -> None:
    """显式传 span_key 的打点（forward 外 / 无 contextvars 上下文时用）。

    与 ``record`` 相同语义，但不依赖 contextvars——调用方持有 SpanKey 直接传入。
    仅开关开启时生效，否则 no-op。
    """
    if not config.is_enabled():
        return
    rec = _RECORDER
    if rec is None:
        return
    user_tag = tag[1:] if tag.startswith("_") else tag
    rec.record(span_key, user_tag, attrs=attrs, ts=ts)


def record_value_for(span_key: "SpanKey", name: str, value: float) -> None:
    """显式传 span_key 的数值统计（forward 外 / 无 contextvars 上下文时用）。"""
    if not config.is_enabled():
        return
    rec = _RECORDER
    if rec is None:
        return
    user_name = name[1:] if name.startswith("_") else name
    rec.record_value(span_key, user_name, value)


def get_local_report(windows=("cum", "w60")) -> str:
    """本进程文本报表（§8.2）。"""
    from omni_flow.control_flow.timeline.report import render_local
    rec = _RECORDER
    if rec is None:
        return "(timeline recorder not initialized)"
    return render_local(rec.snapshot(), role=rec.role, windows=windows)


__all__ = [
    "record",
    "record_value",
    "record_for",
    "record_value_for",
    "setup",
    "timeline_enabled",
    "get_recorder",
    "set_recorder",
    "get_local_report",
    "set_current_span",
    "reset_current_span",
    "get_current_span",
    "TimelineRecorder",
    "SpanKey",
    "Event",
    "Span",
    "clock",
    "config",
]
