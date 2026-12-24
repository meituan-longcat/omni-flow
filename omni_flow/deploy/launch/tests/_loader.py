"""测试工具：直接加载 config 子模块，避免触发 launch/__init__.py 的级联 import。

launch/__init__.py 会拉到 launch.py → roles → memory_manager_client → redis 等
重依赖；测试只需要 config.py，因此用 importlib 直接加载该单文件。
"""

import importlib.util
import os
import sys


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_LAUNCH_DIR = os.path.dirname(_THIS_DIR)
_PROJ_ROOT = os.path.abspath(os.path.join(_LAUNCH_DIR, "..", "..", ".."))


def _load_single(file_basename: str, dotted_name: str):
    """直接加载 omni_flow/deploy/launch 下的单个 .py，绕过包级 __init__。"""
    if _PROJ_ROOT not in sys.path:
        sys.path.insert(0, _PROJ_ROOT)
    spec = importlib.util.spec_from_file_location(
        dotted_name,
        os.path.join(_LAUNCH_DIR, file_basename),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[dotted_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_config_module():
    _load_single("defaults.py", "omni_flow.deploy.launch.defaults")
    return _load_single("config.py", "omni_flow.deploy.launch.config")


def load_kv_barrier_planner_module():
    return _load_single(
        "kv_barrier_planner.py", "omni_flow.deploy.launch.kv_barrier_planner"
    )


def load_launch_module():
    """加载 launch.py（含 ray/redis 等重依赖）。

    与 config/kv_barrier_planner 不同，launch.py 顶层 ``import ray`` 且拉取
    roles/memory_manager_client 等重依赖，无法单文件绕过 __init__ 加载，故走
    正常包导入。仅需在装好 ray 的环境（如 create_env.sh + python3）下运行；
    依赖缺失时抛 ImportError，由调用方决定跳过。
    """
    if _PROJ_ROOT not in sys.path:
        sys.path.insert(0, _PROJ_ROOT)
    import importlib
    return importlib.import_module("omni_flow.deploy.launch.launch")
