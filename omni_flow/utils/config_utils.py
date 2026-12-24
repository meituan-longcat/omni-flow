import os
import sys
import argparse
import yaml
import json
import subprocess
import time
import re
from typing import Dict, Any, Union, Optional, List
from datetime import datetime
from omni_flow.utils import logging
logger = logging.getLogger(__name__)

# def exec_cmd(command: str, verbose=False) -> str:
#     if verbose:
#         logger.info(f"\033[35m[Run: [{command}]]\033[0m")
#     try:
#         result = subprocess.run(
#             command, check=True, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
#         )
#         result = result.stdout.strip()
#         return result

#     except subprocess.CalledProcessError as e:
#         error_msg = f"{e.returncode=}: {e.stderr.strip()}"
#         raise RuntimeError(error_msg) from e


# _OMNI_FLOW_CODE_ROOT = None

# def get_omni_flow_root():
#     global _OMNI_FLOW_CODE_ROOT
#     if _OMNI_FLOW_CODE_ROOT:
#         return _OMNI_FLOW_CODE_ROOT

#     current_file_path = os.path.abspath(__file__)
#     _OMNI_FLOW_CODE_ROOT = os.path.abspath(os.path.join(current_file_path, "../../../../"))
#     print(f"\033[34m[{_OMNI_FLOW_CODE_ROOT=}]\033[0m")
#     return _OMNI_FLOW_CODE_ROOT


# def get_omni_flow_rel_path(relative_path):
#     root_path = get_omni_flow_root()
#     abs_path = os.path.join(root_path, relative_path)
#     abs_path = os.path.abspath(abs_path)
#     return abs_path


def replace_in_string(text: str, replacements: Dict[str, str]) -> str:
    def replace_match(match):
        var_name = match.group(1)
        old_value = match.group(0)
        new_value = replacements.get(var_name, old_value)
        logger.info(f"\033[34m[{old_value} -> {new_value}]\033[0m")
        return new_value

    pattern = r"\$\{([^}]+)\}"
    result = re.sub(pattern, replace_match, text)
    return result


def replace_in_nested_dict(data: Any, replacements: Dict[str, str]) -> Any:
    if isinstance(data, dict):
        return {key: replace_in_nested_dict(value, replacements) for key, value in data.items()}
    elif isinstance(data, list):
        return [replace_in_nested_dict(item, replacements) for item in data]
    elif isinstance(data, str):
        return replace_in_string(data, replacements)
    else:
        return data


def deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并两个 dict：override 中的值覆盖 base 中同名键。

    规则：
      - 若 base[k] 和 override[k] 均为 dict，则递归合并（子模块覆盖，而非整体替换）。
      - 否则以 override[k] 的值为准（标量、list 等直接覆盖）。
      - base 中有而 override 中没有的键保持不变（完整继承）。
      - 不修改传入的原始 dict，始终返回新对象。

    Args:
        base:     基础配置（被继承方，优先级低）。
        override: 覆盖配置（继承方自身声明的配置，优先级高）。

    Returns:
        合并后的新 dict。
    """
    result = dict(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = deep_merge_dicts(result[key], val)
        else:
            result[key] = val
    return result


def replace_yaml_with_envs(data=None, input_path=None, output_path=None,
                           extra_env: Dict[str, str] = None) -> str:
    """加载 YAML 并将 ${VAR} 替换为环境变量值。

    Args:
        data:       已解析的 dict（与 input_path 二选一）。
        input_path: YAML 文件路径（与 data 二选一）。
        output_path: 若指定，将替换结果写入该文件。
        extra_env:  额外的替换变量（优先级高于 os.environ），
                    用于注入 resource.yaml 的 env_vars 等运行时变量。
    """
    if input_path is not None:
        with open(input_path, "r", encoding="utf8") as f:
            data = yaml.safe_load(f)
    replacements = dict(os.environ)
    if extra_env:
        replacements.update(extra_env)   # extra_env 覆盖同名系统环境变量
    processed_data = replace_in_nested_dict(data, replacements)
    if output_path is not None:
        with open(output_path, "w", encoding="utf8") as f:
            yaml.dump(processed_data, f)
    return processed_data


def replace_json_with_envs(data=None, input_path=None, output_path=None) -> str:
    if input_path is not None:
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    replacements = dict(os.environ)
    processed_data = replace_in_nested_dict(data, replacements)
    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(processed_data, f, ensure_ascii=False, indent=4)
    return processed_data


def get_timestamp(us=False):
    if us:
        return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    else:
        return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def dict_to_cli_args(params_dict):
    cli_args = []
    for arg_name, arg_value in params_dict.items():
        arg_name = arg_name.replace("_", "-")
        if arg_value is None:
            cli_args.append(f"--{arg_name}")
        else:
            if isinstance(arg_value, list):
                cli_args.extend([f"--{arg_name}"])
                cli_args.extend([str(_) for _ in arg_value])
            else:
                cli_args.extend([f"--{arg_name}", str(arg_value)])
    return cli_args


def resolve_role_config_with_extends(
    role_name: str,
    global_config: Dict,
    _visited: Optional[List[str]] = None,
) -> Optional[Dict]:
    """解析角色配置中的 ``__extends__`` 继承链，返回完整合并后的配置。

    支持递归继承（A extends B，B extends C，...），最终找到源头角色，
    然后从源头向下逐层合并覆盖，当前角色的配置拥有最高优先级。

    继承规则：
      - 在角色配置的顶层使用 ``__extends__: <parent_role_name>`` 声明继承关系。
      - dict 类型的值递归子模块合并（不会整体替换）。
      - 标量、list 等非 dict 值直接以子角色（override 侧）为准。
      - ``__extends__`` 字段本身不会出现在最终合并结果中。

    Args:
        role_name:     当前角色名。
        global_config: 整个 config.yaml 解析后的完整配置。
        _visited:      内部递归追踪已访问角色，用于检测循环继承（不需要外部传入）。

    Returns:
        合并后的角色配置 dict；若该角色在 global_config 中不存在则返回 None。

    Raises:
        ValueError: 检测到循环继承（A __extends__ B __extends__ A）。
    """
    if _visited is None:
        _visited = []

    if role_name in _visited:
        cycle = " -> ".join(_visited + [role_name])
        raise ValueError(
            f"循环继承检测：config.yaml 中角色继承出现环路 [{cycle}]。"
            "请检查各角色的 '__extends__' 字段。"
        )

    role_cfg = global_config.get(role_name)
    if role_cfg is None:
        return None

    # 若没有 __extends__ 字段，直接返回当前配置（递归基底）
    parent_name = role_cfg.get('__extends__') if isinstance(role_cfg, dict) else None
    if not parent_name:
        return dict(role_cfg) if isinstance(role_cfg, dict) else role_cfg

    logger.info(
        f"角色 '{role_name}' 继承自 '{parent_name}'，解析继承链..."
    )

    # 递归解析父角色配置
    parent_cfg = resolve_role_config_with_extends(
        parent_name, global_config, _visited=_visited + [role_name]
    )
    if parent_cfg is None:
        logger.warning(
            f"角色 '{role_name}' 声明 __extends__='{parent_name}'，"
            f"但 '{parent_name}' 在 config.yaml 中不存在，忽略继承。"
        )
        # 父角色不存在时，直接返回自身配置（去掉 __extends__ 字段）
        result = {k: v for k, v in role_cfg.items() if k != '__extends__'}
        return result

    # 当前角色配置（去掉 __extends__ 字段）作为 override，合并到父配置之上
    override_cfg = {k: v for k, v in role_cfg.items() if k != '__extends__'}
    merged = deep_merge_dicts(parent_cfg, override_cfg)
    logger.info(
        f"角色 '{role_name}' 已从 '{parent_name}' 继承并合并配置。"
    )
    return merged
