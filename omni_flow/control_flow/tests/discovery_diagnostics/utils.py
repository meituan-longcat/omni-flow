"""Metadata DTOs; health and metadata normalization execute in Rust."""
from dataclasses import dataclass
from omni_flow.control_flow import native


@dataclass
class RoleMeta:
    name: str
    ip: str
    port: int
    instance_id: str
    dp_size: int
    node_world_size: int = 1
    node_rank: int = 0
    status: str = 'healthy'
    ipc_path: str | None = None
    heartbeat_ts: float | None = None
    boot_id: str = ''

    def to_dict(self):
        from omni_flow.control_flow.tests.discovery_diagnostics.conversion import dataclass_to_dict
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, data):
        if cls is not RoleMeta:
            from omni_flow.control_flow.tests.discovery_diagnostics.conversion import dict_to_dataclass
            return dict_to_dataclass(data, cls)
        return native().sdk_role_meta_from_dict(cls, data)

    @classmethod
    def from_json(cls, data):
        return cls.from_dict(data)

    def is_healthy(self, time_now, timeout_seconds=0.5):
        return native().sdk_role_meta_is_healthy(self, time_now, timeout_seconds)


@dataclass(frozen=True)
class RoleRouteCandidate:
    role: str
    instance_id: str
    boot_id: str
    ip: str
    port: int
    dp_idx: int
    ipc_path: str | None = None
