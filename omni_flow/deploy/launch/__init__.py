"""
Omni-flow Launch Module（精简版）

Public API:
    launch         — 主启动函数
    ResourceConfig — Pydantic 资源配置模型
    Role           — Ray Actor 基类

Example:
    from omni_flow.deploy.launch import launch
    result = launch('graph.yaml', 'resource.yaml')
"""

from .launch import launch
from .config import ResourceConfig
from omni_flow.control_flow.roles.role import RoleImpl as Role

__all__ = ['launch', 'ResourceConfig', 'Role']
