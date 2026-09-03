"""
MemoryManager 集成测试共享夹具。

为 test_memory_manager.py / tmp_buffer_memory_pool/test_memory_pool.py /
global_params_memory_pool/test_memory_pool.py 提供统一的 MemoryManager 启动、
Client 构造、多实例启停等夹具，避免在各拆分后的测试文件中重复定义。

注意：导入本模块会在 import MemoryManager(Client) 之前设置好必需的环境变量。
"""

import os
import sys
import time
import threading
import unittest
import uuid
import math
from typing import Any, Dict, List

import torch

# 确保项目根目录在 sys.path 中
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.join(_HERE, "../../")
sys.path.insert(0, os.path.abspath(_PROJ_ROOT))

# ── 测试依赖的环境变量（必须在 import MemoryManagerClient 之前设置）──────────
os.environ.setdefault("__OMNI_FLOW_ROLE__", "test_role")
os.environ.setdefault("__OMNI_FLOW_INSTANCE_ID__", "127.0.0.1:19999")

# 配置（可通过环境变量覆盖）
_REDIS_HOST = os.environ.get("TEST_REDIS_HOST", "127.0.0.1")
_REDIS_PORT = int(os.environ.get("TEST_REDIS_PORT", "16379"))
# Tmp Buffer 容量（GB），测试使用小容量即可
_CPU_BUF_GB = 0.5

from omni_flow.data_flow.memory_manager import MemoryManager
from omni_flow.data_flow.memory_manager_client import MemoryManagerClient, get_device_key
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo, get_tensor_from_buffer


def _start_mm(
    mm_name: str = None,
    redis_host: str = _REDIS_HOST,
    redis_port: int = _REDIS_PORT,
    cpu_capacity_gb: float = _CPU_BUF_GB,
    global_params_cpu_radio: float = 0,
) -> MemoryManager:
    """创建并启动一个 MemoryManager 实例，返回该实例以便测试结束后 stop()。"""
    unique_name = mm_name or f"test_mm_{uuid.uuid4().hex[:8]}"
    mm = MemoryManager(
        mm_name=unique_name,
        redis_host=redis_host,
        redis_port=redis_port,
        redis_db=1,  # 使用独立 DB，与生产环境隔离
        cpu_capacity_gb=cpu_capacity_gb,
        global_params_cpu_radio=global_params_cpu_radio,
        # These integration helpers assert successful real Redis/data-plane
        # work; do not make them depend on the production 100ms backpressure
        # default under a loaded test host.
        offload_timeout_s=5.0,
        upload_timeout_s=5.0,
    )
    return mm


def _make_client(mm: MemoryManager) -> MemoryManagerClient:
    """根据 MemoryManager 实例的 IPC path 创建对应 Client。"""
    # 设置 Client 需要的环境变量
    os.environ["__OMNI_FLOW_MM_IPC_PATH__"] = mm.http_server.ipc_path
    os.environ["__OMNI_FLOW_MM_NAME__"] = mm.role_name
    client = MemoryManagerClient(mm_ipc_path=mm.http_server.ipc_path)
    mm._test_memory_manager_clients = list(getattr(
        mm, "_test_memory_manager_clients", ())) + [client]
    return client


def _stop_mm(mm: MemoryManager) -> None:
    """Close test-owned clients before stopping their target MemoryManager."""

    clients = list(getattr(mm, "_test_memory_manager_clients", ()))
    mm._test_memory_manager_clients = []
    for client in reversed(clients):
        try:
            client.close()
        except Exception:
            pass
    mm.stop()


def _start_mm_multi(n: int, cpu_capacity_gb: float = 0.3, global_params_cpu_radio: float = 0) -> list:
    """启动 n 个独立 MemoryManager 实例，返回 (mm, client) 对列表。

    每个实例使用不同的 mm_name，以避免 Redis 服务发现冲突。
    cpu_capacity_gb 取较小值（0.3 GB）以节省测试内存。
    """
    results = []
    for i in range(n):
        mm_name = f"test_mm_multi_{uuid.uuid4().hex[:8]}_{i}"
        mm = MemoryManager(
            mm_name=mm_name,
            redis_host=_REDIS_HOST,
            redis_port=_REDIS_PORT,
            redis_db=2,  # 使用独立 DB（与 TestTmpBuffer/TestGlobalParams 隔离）
            cpu_capacity_gb=cpu_capacity_gb,
            global_params_cpu_radio=global_params_cpu_radio,
            offload_timeout_s=5.0,
            upload_timeout_s=5.0,
        )
        client = _make_client(mm)
        results.append((mm, client))
    return results


def _stop_mm_multi(mm_client_pairs: list) -> None:
    """停止所有 MemoryManager 实例。"""
    for mm, _client in mm_client_pairs:
        try:
            _stop_mm(mm)
        except Exception:
            pass


__all__ = [
    "os", "sys", "time", "threading", "unittest", "uuid", "math",
    "Any", "Dict", "List", "torch",
    "MemoryManager", "MemoryManagerClient", "get_device_key",
    "AllocationInfo", "get_tensor_from_buffer",
    "_start_mm", "_make_client", "_stop_mm", "_start_mm_multi", "_stop_mm_multi",
    "_REDIS_HOST", "_REDIS_PORT", "_CPU_BUF_GB",
]
