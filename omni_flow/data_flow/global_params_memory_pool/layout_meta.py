import json
import torch
import hashlib
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from omni_flow.utils import logging
from dataclasses import dataclass, field
# ===========================================================================
# Layout ID 计算
# ===========================================================================
@dataclass
class LayoutMeta:
    sub_names_list: List[List[str]]
    page_size: int
    mid_shape: Tuple
    slice_names_list: List[List[str]]
    post_shape: Tuple
    dtype: Any
    first_n_token_for_dummy_output: int
    sliding_window_size: int
    sub_name_shape: Optional[Tuple] = None
    slice_shape: Optional[Tuple] = None
    layout_id: Optional[str] = None
    device: Optional[str] = 'cpu'

    def __post_init__(self):
        self.sub_name_shape = tuple([len(sub_names) for sub_names in self.sub_names_list])
        self.slice_shape = tuple([len(slice_names) for slice_names in self.slice_names_list])
        if isinstance(self.dtype, torch.dtype):
            self.dtype = str(self.dtype).replace("torch.", "")
        self.layout_id = self.compute_layout_id()
        
    def to_fields(self, skip_first_n_token_for_dummy_output=False, skip_sub_and_slice_names_list=False) -> Dict[str, str]:
        """将 LayoutMeta 序列化为 Redis Hash 存储格式。"""
        fields: Dict[str, str] = {
            "sub_names_list":   json.dumps(self.sub_names_list) if not skip_sub_and_slice_names_list else "",
            "page_size":        str(self.page_size),
            "mid_shape":        json.dumps(list(self.mid_shape)),
            "slice_names_list": json.dumps(self.slice_names_list) if not skip_sub_and_slice_names_list else "",
            "post_shape":       json.dumps(list(self.post_shape)),
            "dtype":            str(self.dtype),
            "first_n_token_for_dummy_output": str(self.first_n_token_for_dummy_output) if not skip_first_n_token_for_dummy_output else "",
            "sliding_window_size": str(self.sliding_window_size),
        }
        return fields

    @staticmethod
    def parse_layout_content(content: Dict[str, str]) -> "LayoutMeta":
        """将 Redis Hash 内容解析为 Python 原生类型。"""
        return LayoutMeta(
            sub_names_list=json.loads(content.get("sub_names_list", "[]")),
            page_size=int(content.get("page_size", 0)),
            mid_shape=tuple(json.loads(content.get("mid_shape", "[]"))),
            slice_names_list=json.loads(content.get("slice_names_list", "[]")),
            post_shape=tuple(json.loads(content.get("post_shape", "[]"))),
            dtype=content.get("dtype", ""),
            first_n_token_for_dummy_output=int(content.get("first_n_token_for_dummy_output", 0)),
            sliding_window_size=int(content.get("sliding_window_size", 0)),
        )

    def compute_layout_id(self, skip_sub_and_slice_names_list=False) -> str:
        """根据完整 layout 定义计算确定性 16 位十六进制 ID（SHA-256 前 16 字符）。"""
        canonical = json.dumps(self.to_fields(skip_first_n_token_for_dummy_output=True, skip_sub_and_slice_names_list=skip_sub_and_slice_names_list), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    # ------------------------------------------------------------------
    # List[LayoutMeta] 整体作为一个 layout 的序列化/反序列化/ID 计算
    # ------------------------------------------------------------------

    @staticmethod
    def compute_group_layout_id(layout_metas: "List[LayoutMeta]") -> str:
        """将多个 LayoutMeta 作为整体计算唯一 layout_id（SHA-256 前 16 字符）。

        列表内每个元素先序列化为字段字典，再按顺序组成列表后 JSON 序列化，
        内容相同、顺序相同时返回相同 ID，保证确定性。
        """
        canonical = json.dumps(
            [m.to_fields(skip_first_n_token_for_dummy_output=True) for m in layout_metas],
            sort_keys=True,
        )
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    @staticmethod
    def group_to_fields(layout_metas: "List[LayoutMeta]") -> Dict[str, str]:
        """将 List[LayoutMeta] 序列化为 Redis Hash 存储格式（单字段 layout_list）。"""
        return {"layout_list": json.dumps([m.to_fields() for m in layout_metas])}

    @staticmethod
    def parse_group_layout_content(content: Dict[str, str]) -> "List[LayoutMeta]":
        """从 Redis Hash 内容反序列化为 List[LayoutMeta]。"""
        raw_list = json.loads(content.get("layout_list", "[]"))
        return [LayoutMeta.parse_layout_content(item) for item in raw_list]


# def compute_partial_layout_id(
#     sub_names_list: List[List[str]],
#     page_size: int,
#     mid_shape: Tuple,
#     slice_names_list: List[List[str]],
#     post_shape: Tuple,
#     dtype: Any,
#     full_layout_id: str,
# ) -> str:
#     """根据 partial layout 定义计算确定性 16 位十六进制 ID。

#     在完整 layout 字段之外额外混入 ``full_layout_id``，确保同一物理数据
#     但关联不同完整布局时 ID 不同。
#     """
#     canonical = json.dumps({
#         "sub_names_list":   sub_names_list,
#         "page_size":        page_size,
#         "mid_shape":        list(mid_shape),
#         "slice_names_list": slice_names_list,
#         "post_shape":       list(post_shape),
#         "dtype":            str(dtype),
#         "full_layout_id":   full_layout_id,
#         "__partial__":      True,
#     }, sort_keys=True)
#     return hashlib.sha256(canonical.encode()).hexdigest()[:16]

