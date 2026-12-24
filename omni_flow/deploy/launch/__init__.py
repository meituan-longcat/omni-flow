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

from .config import ResourceConfig


def __getattr__(name):
    if name == 'launch':
        from .launch import launch
        return launch
    if name == 'Role':
        from omni_flow.control_flow.sdk.role import RoleImpl
        return RoleImpl
    raise AttributeError(name)

__all__ = ['launch', 'ResourceConfig', 'Role']
