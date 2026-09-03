import os
import sys
import argparse
import yaml
import json
import subprocess
import time
import re
from typing import Dict, Any, Union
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
