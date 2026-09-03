"""Compatibility wrappers for model-loading helpers.

New model code should import from ``omni_flow.compute_flow.utils.modeling``.
"""

from collections import defaultdict

from omni_flow.compute_flow.utils.modeling import iter_safetensor_weights


def load_weights_from_safetensors_helper(model_path: str, key_words_list: list, device: str = "cpu"):
    """
    从 safetensors 文件中加载权重，并根据关键词列表分配到不同的模型。

    :param model_path: 模型文件路径
    :param key_words_list: 关键词列表，用于筛选权重
    :param device: 张量加载的设备
    :return: 分配好的状态字典列表
    """
    state_dicts = [defaultdict(dict) for _ in key_words_list]
    for key, tensor in iter_safetensor_weights(
        model_path,
        prefixes=key_words_list,
        strip_prefix=False,
        device="cpu",
    ):
        for index, prefix in enumerate(key_words_list):
            if key.startswith(prefix):
                state_dicts[index][key[len(prefix) :]] = tensor.to(device)
    return state_dicts
