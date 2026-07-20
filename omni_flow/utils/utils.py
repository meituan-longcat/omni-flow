from typing import Callable, Dict, List, Optional, Tuple
import re
import torch
import ctypes
import hashlib


def hash_to_int(s, dtype):
    """
    使用 MD5 哈希函数生成确定性的 uint32 值
    确保在不同进程/机器上返回相同的结果
    
    Args:
        s: 输入字符串或对象
        
    Returns:
        uint32: 确定性哈希值
    """
    if not isinstance(s, str):
        s = str(s)
    # 使用 MD5 生成确定性哈希
    hash_bytes = hashlib.md5(s.encode()).digest()
    
    if dtype == "int32":
        hash_value = int.from_bytes(hash_bytes[:4], byteorder='big', signed=False)
        return ctypes.c_int32(hash_value).value
    elif dtype == "uint32":
        hash_value = int.from_bytes(hash_bytes[:4], byteorder='big', signed=False)
        return ctypes.c_uint32(hash_value).value
    elif dtype == "int64":
        hash_value = int.from_bytes(hash_bytes[:8], byteorder='big', signed=False)
        return ctypes.c_int64(hash_value).value
    elif dtype == "uint64":
        hash_value = int.from_bytes(hash_bytes[:8], byteorder='big', signed=False)
        return ctypes.c_uint64(hash_value).value
    else:
        raise NotImplementedError()


def dtype_map(dtype_str):
    dtype_mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "int16": torch.int16,
        "int32": torch.int32,
        "int64": torch.int64,
        "uint16": torch.uint16,
        "uint32": torch.uint32,
        "uint64": torch.uint64,
        "bool": torch.bool,
    }
    if dtype_str in dtype_mapping:
        return dtype_mapping[dtype_str]
    else:
        raise NotImplemented(f"not support {dtype_str}")