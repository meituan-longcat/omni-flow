from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from omni_flow.utils.dataclass_dict_convet import dict_to_dataclass, dataclass_to_dict
import time

from omni_flow.utils import logging
logger = logging.getLogger(__name__)

@dataclass
class RoleMeta:
    """角色元信息。

    instance_id: 全局唯一实例标识，格式为 "ip:port"，多机独立启动不冲突。
    """
    name: str               # 角色名称
    ip: str                 # 主机 IP
    port: int               # 服务端口
    instance_id: str        # 全局唯一标识：ip:port
    dp_size: int            # dp 大小（0 表示该节点不对外提供服务，仅参与分布式计算）
    node_world_size: int = 1                # 本 replica 跨节点的总节点数
    node_rank: int = 0                      # 当前节点在本 replica 内的序号（0-based）
    status: str = "healthy"                 # healthy, unhealthy, dead
    ipc_path: Optional[str] = None          # 本地 IPC socket 路径（同机高性能通道）
    heartbeat_ts: Optional[float] = None    # 最新心跳时间戳
    boot_id: str = ""                       # 当前进程 incarnation；旧注册记录缺失时为空

    def to_dict(self) -> Dict:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, data: Dict):
        return dict_to_dataclass(data, cls)

    @classmethod
    def from_json(cls, data: Dict):
        return cls.from_dict(data)

    def is_healthy(self, time_now: float, timeout_seconds: float = 0.5) -> bool:
        """Check if node is healthy based on heartbeat timeout."""
        if self.status == "dead":
            return False
        if self.heartbeat_ts is None:
            return False
        if time_now - self.heartbeat_ts > timeout_seconds:
            return False
        return True


@dataclass(frozen=True)
class RoleRouteCandidate:
    """One physical role incarnation selected by load balancing.

    Unlike the legacy four-tuple route result, this keeps the registered
    process identity and boot incarnation attached to the selected address.
    """

    role: str
    instance_id: str
    boot_id: str
    ip: str
    port: int
    dp_idx: int
    ipc_path: Optional[str] = None
