"""forward 内当前 span 上下文（§5.4）。

用户在 forward（async generator）里调 ``record("foo")`` 不应手动传 span_key。
``_run_forward`` 在调 forward_fn 前 ``set_current_span(key)``，forward 结束后
``reset``。用户 ``record()`` 读 ``get_current_span()``。

contextvars 天然随 ``await`` 传播且协程隔离——多请求并发各自独立，互不串。
"""

from __future__ import annotations

import contextvars
from typing import Optional

from omni_flow.control_flow.timeline.event import SpanKey

_current_span: contextvars.ContextVar[Optional[SpanKey]] = contextvars.ContextVar(
    "omni_flow_timeline_span", default=None,
)


def set_current_span(key: SpanKey) -> contextvars.Token:
    """进入 forward 时设当前 span，返回 token 供退出时 reset。"""
    return _current_span.set(key)


def reset_current_span(token: contextvars.Token) -> None:
    _current_span.reset(token)


def get_current_span() -> Optional[SpanKey]:
    return _current_span.get()
