"""模型权重加载相关的通用工具函数。"""

import json
import os
from collections import defaultdict

from safetensors import safe_open


def load_weights_from_safetensors_helper(model_path: str, key_words_list: list, device: str = "cpu"):
    """
    从 safetensors 文件中加载权重，并根据关键词列表分配到不同的模型。

    :param model_path: 模型文件路径
    :param key_words_list: 关键词列表，用于筛选权重
    :param device: 张量加载的设备
    :return: 分配好的状态字典列表
    """
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if not os.path.exists(index_path):
        safetensors_path = os.path.join(model_path, "model.safetensors")
        state_dicts = [defaultdict(dict) for _ in key_words_list]
        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                for i, key_word in enumerate(key_words_list):
                    if key.startswith(key_word):
                        new_key = key[len(key_word):]
                        state_dicts[i][new_key] = f.get_tensor(key).to(device)
        return state_dicts

    try:
        with open(index_path, "r") as f:
            index_data = json.load(f)
    except FileNotFoundError:
        raise Exception(f"Index file not found at {index_path}")

    weight_map = index_data.get("weight_map", {})

    file_to_keys = defaultdict(list)
    for key, file_name in weight_map.items():
        for key_words in key_words_list:
            if key.startswith(key_words):
                file_to_keys[file_name].append(key)

    state_dicts = [defaultdict(dict) for _ in key_words_list]

    for file_name, keys in file_to_keys.items():
        safetensors_path = os.path.join(model_path, file_name)
        try:
            with safe_open(safetensors_path, framework="pt", device="cpu") as f:
                for key in keys:
                    for i, key_words in enumerate(key_words_list):
                        if key.startswith(key_words):
                            new_key = key[len(key_words):]
                            state_dicts[i][new_key] = f.get_tensor(key).to(device)
        except Exception as e:
            raise Exception(f"Error loading weights from {safetensors_path}: {e}")

    return state_dicts
