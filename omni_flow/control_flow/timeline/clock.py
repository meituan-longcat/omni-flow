"""时钟原语（§4.1 / §6）。

timeline 内部区间统计一律用 ``now()`` = ``time.monotonic()``：单调、不受 NTP 回拨
影响，保证"取差非负"。``wall_now()`` = ``time.time()`` 仅用于跨机比较（§6 跨角色单跳）
与报表展示——wall clock 跨进程可比但受 NTP 偏差影响，只在跨角色这一跳使用。
"""

from __future__ import annotations

import time


def now() -> float:
    """进程内单调时钟（秒）。用于所有 span 内区间统计。"""
    return time.monotonic()


def wall_now() -> float:
    """墙上时钟（epoch 秒）。仅用于跨角色单跳换算（§6）与报表时间戳。"""
    return time.time()
