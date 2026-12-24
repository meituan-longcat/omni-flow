from typing import Dict, List, Optional, Any, Tuple, Union, get_type_hints
import typing
from dataclasses import dataclass, field, asdict, fields, is_dataclass
import torch
# ==================== 工具函数 ====================


def _serialize_scalar(value: Any) -> Any:
    """将不可直接 JSON 序列化的标量类型转换为字符串表示。
    目前支持：torch.dtype   → str（如 torch.float32 → 'torch.float32'）
             torch.device  → str（如 device('cuda:0') → 'cuda:0'）
             torch.Size / tuple → list（JSON 不支持 tuple）
    """
    if isinstance(value, torch.dtype):
        return str(value)  # e.g. 'torch.float32'
    if isinstance(value, torch.device):
        return str(value)  # e.g. 'cuda:0' or 'cpu'
    if isinstance(value, (torch.Size, tuple)):
        return list(value)
    return value


def _deserialize_scalar(value: Any, type_hint) -> Any:
    """将序列化后的标量还原为原始类型。
    目前支持：str → torch.dtype（当 type_hint 是 torch.dtype 时）
    """
    if type_hint is torch.dtype and isinstance(value, str):
        # 'torch.float32' → torch.float32
        attr = value.replace('torch.', '')
        return getattr(torch, attr, value)
    return value


def _tuple_key_to_str(k):
    """将 tuple key 序列化为 JSON 兼容的字符串，格式: 'v0\x1fv1\x1f...' 用 \x1f 分隔"""
    if isinstance(k, tuple):
        return "\x1f".join(str(v) for v in k)
    return k


def _str_key_to_tuple(k, key_type):
    """将序列化字符串 key 还原为 tuple，支持 tuple[str, int] 等带类型参数的形式"""
    if not isinstance(k, str):
        return k
    # 检查 key_type 是否为 tuple 类型（包括 typing.Tuple 和内置 tuple）
    origin = getattr(key_type, '__origin__', None)
    if origin is tuple or key_type is tuple:
        parts = k.split("\x1f")
        type_args = getattr(key_type, '__args__', None)
        if type_args:
            converted = []
            for i, part in enumerate(parts):
                arg_type = type_args[i] if i < len(type_args) else str
                try:
                    converted.append(arg_type(part))
                except (ValueError, TypeError):
                    converted.append(part)
            return tuple(converted)
        return tuple(parts)
    return k

def _get_list_item_type(type_hint):
    """从 List[T] 中提取元素类型 T，若不是 List 类型则返回 None。"""
    origin = getattr(type_hint, '__origin__', None)
    if origin is list:
        args = getattr(type_hint, '__args__', None)
        return args[0] if args else None
    return None


def _deserialize_value(value, type_hint):
    """
    根据 type_hint 将 value 递归反序列化为对应类型。
    支持：dataclass、List[dataclass]、Dict[K, V]、Optional[T] 等嵌套结构。
    """
    if type_hint is None or value is None:
        return value

    origin = getattr(type_hint, '__origin__', None)
    args = getattr(type_hint, '__args__', ()) or ()

    # Optional[T] → Union[T, None]
    if origin is Union:
        # 过滤掉 NoneType，取第一个非 None 类型
        non_none = [a for a in args if a is not type(None)]
        if non_none:
            return _deserialize_value(value, non_none[0])
        return value

    # List[T]
    if origin is list:
        item_type = args[0] if args else None
        if isinstance(value, list) and item_type is not None:
            return [_deserialize_value(item, item_type) for item in value]
        return value

    # Dict[K, V]
    if origin is dict:
        key_type = args[0] if len(args) >= 1 else None
        val_type = args[1] if len(args) >= 2 else None
        if isinstance(value, dict):
            return {
                (_str_key_to_tuple(k, key_type) if key_type else k): _deserialize_value(v, val_type)
                for k, v in value.items()
            }
        return value

    # dataclass
    if is_dataclass(type_hint) and isinstance(value, dict):
        return dict_to_dataclass(value, type_hint)

    # torch.dtype 及其他标量特殊类型
    return _deserialize_scalar(value, type_hint)


def dict_to_dataclass(data: Dict[str, Any], dataclass_type) -> Any:
    """
    将字典递归转换为数据类对象。
    支持嵌套的 dataclass、List[dataclass]、Dict[K, List[dataclass]] 等结构。

    Args:
        data: 输入字典
        dataclass_type: 目标数据类类型

    Returns:
        数据类对象实例
    """
    if not is_dataclass(dataclass_type):
        return data

    if data is None:
        return None

    if isinstance(data, dataclass_type):
        return data

    # 用 get_type_hints 获取真实类型注解（解析字符串形式的注解）
    try:
        type_hints = get_type_hints(dataclass_type)
    except Exception:
        # fallback：直接从 fields 读字符串类型名，不做递归转换
        type_hints = {f.name: f.type for f in fields(dataclass_type)}

    converted_data = {}
    for key, value in data.items():
        if key not in type_hints:
            # 跳过 dataclass 中不存在的字段（如旧版序列化数据带来的废弃字段）
            continue
        converted_data[key] = _deserialize_value(value, type_hints[key])

    return dataclass_type(**converted_data)


def dataclass_to_dict(obj: Any, recursive: bool = True) -> Dict[str, Any]:
    """
    将数据类对象递归转换为字典
    
    支持嵌套的数据类转换
    
    Args:
        obj: 数据类对象
        recursive: 是否递归转换嵌套的数据类
    
    Returns:
        字典对象
    """
    if not is_dataclass(obj):
        return obj
    
    result = {}
    for field_obj in fields(obj):
        value = getattr(obj, field_obj.name)
        
        if recursive and is_dataclass(value):
            result[field_obj.name] = dataclass_to_dict(value, recursive=True)
        elif recursive and isinstance(value, dict):
            # 递归处理字典中的数据类，同时将 tuple key 转为 JSON 兼容字符串
            def _serialize_val(v):
                if is_dataclass(v):
                    return dataclass_to_dict(v, recursive=True)
                elif isinstance(v, list):
                    return [dataclass_to_dict(item, recursive=True) if is_dataclass(item) else _serialize_scalar(item) for item in v]
                elif isinstance(v, dict):
                    return {_tuple_key_to_str(kk): _serialize_val(vv) for kk, vv in v.items()}
                return _serialize_scalar(v)
            result[field_obj.name] = {
                _tuple_key_to_str(k): _serialize_val(v)
                for k, v in value.items()
            }
        elif recursive and isinstance(value, list):
            # 递归处理列表中的数据类
            result[field_obj.name] = [
                dataclass_to_dict(v, recursive=True) if is_dataclass(v) else _serialize_scalar(v)
                for v in value
            ]
        else:
            result[field_obj.name] = _serialize_scalar(value)
    
    return result

