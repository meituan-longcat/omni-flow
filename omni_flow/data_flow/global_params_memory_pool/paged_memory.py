"""
TmpBufferMemoryPool: Support GPU and CPU memory management
- Preallocate a large memory space
- Support alloc/free operations to allocate/release specific memory
- GPU memory can be passed via IPC
- CPU memory uses shared memory
- Other processes can access tensors via IPC/shared memory handle + offset + size
"""

from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
import torch
import torch.cuda
import numpy as np
from collections import Counter
import itertools
import os
import threading
from typing import Optional, Dict, Tuple, List, Any, Union
from dataclasses import dataclass
from enum import Enum
from omni_flow.data_flow.ipc_meta import (
    IpcMeta,
    _get_share_file_name,
    alloc_share_tensor,
)
from omni_flow.utils.dataclass_dict_convet import dict_to_dataclass, dataclass_to_dict
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo

from omni_flow.utils import logging
logger = logging.getLogger(__name__)

PAGE_MEMORY_DEFAULT_KEY="__OMNI_FLOW_FULL__"


def get_cartesian_product(options_list: List[List[str]]) -> List[Tuple[str, ...]]:
    """
    Generate cartesian product of options_list
    
    Args:
        options_list: List of lists, e.g. [['layer_0', 'layer_1'], ['head_0', 'head_1']]
    
    Returns:
        List of tuples representing all combinations, e.g. 
        [('layer_0', 'head_0'), ('layer_0', 'head_1'), ('layer_1', 'head_0'), ('layer_1', 'head_1')]
    """
    if not options_list:
        return [()]
    
    combinations = []
    
    def generate(idx, current):
        if idx == len(options_list):
            combinations.append(tuple(current))
            return
        
        for option in options_list[idx]:
            generate(idx + 1, current + [option])
    
    generate(0, [])
    return combinations

class PagedMemory:
    """
    Static paged memory pool with hierarchical structure
    
    Pre-allocates a fixed-size tensor with shape:
    (*sub_name_shape, page_count, page_size, *mid_shape, *slice_shape, *post_shape)
    
    Structure breakdown:
    - sub_name_shape: Outer hierarchical dimensions (e.g., layers)
    - page_count: Number of pages
    - page_size: Size of each page (tokens)
    - mid_shape: Middle dimensions between pages and slices
    - slice_shape: Slice type dimensions (e.g., key/value cache)
    - post_shape: Inner dimensions (e.g., head dimensions)
    
    Supports:
    - Page-based slot allocation/deallocation
    - Multi-dimensional hierarchical access
    - GPU IPC and CPU shared memory
    - Multi-process access
    - Continuous memory region detection across multiple pages/slices
    """
    
    def __init__(
        self,
        name: str,
        page_count: int,
        layout_meta: LayoutMeta,
        storage_level: str,
        device: Union[str, int] = "cpu",
        use_shared_memory: bool = True,
    ):
        """
        Initialize static paged memory pool
        
        Args:
            name:          unique name for this pool
            page_count:    Number of pages
            layout_meta:   LayoutMeta describing data layout (dtype, shapes, etc.)
            storage_level: storage tier identifier (e.g. "l1", "l2")
            device:        "cpu" or GPU device ID (int or "cuda:N")
            use_shared_memory: for CPU tensors, use the named mmap backing file.
                Lower-tier L2 owned exclusively by MemoryManager sets this to
                False so it consumes ordinary host memory instead of /dev/shm.
        """
        self.name = name
        self.layout_meta = layout_meta
        self.page_count = page_count
        self.sub_name_shape = tuple([len(sub_names) for sub_names in self.layout_meta.sub_names_list])
        self.slice_shape = tuple([len(slice_names) for slice_names in self.layout_meta.slice_names_list])

        # dtype 从 layout_meta 获取；经 HTTP JSON 传输后可能是字符串（如 "float16"），
        # 需统一转为 torch.dtype。
        dtype = self.layout_meta.dtype
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype.replace("torch.", ""))
        self.dtype = dtype
        self.storage_level = storage_level

        self.device = device
        self.use_shared_memory = use_shared_memory
        
        # Calculate tensor shape and size
        self.tensor_shape = (*self.sub_name_shape, 
                            self.layout_meta.first_n_token_for_dummy_output + self.page_count * self.layout_meta.page_size, 
                            *self.layout_meta.mid_shape, 
                            *self.slice_shape,
                            *self.layout_meta.post_shape)
        self.tensor_size = int(np.prod(self.tensor_shape))
        self.element_size_bytes = int(torch.tensor([], dtype=dtype).itemsize)
        self.total_size_bytes = self.tensor_size * self.element_size_bytes
        
        # Allocate buffer (works for both CPU and GPU via PyTorch)
        self.buffer_name = f"{self.name}_{self.device}_{self.layout_meta.sub_names_list}_{self.layout_meta.slice_names_list}"
        self.buffer = self._alloc_buffer()
        assert self.total_size_bytes == self.buffer.nbytes, f"Buffer size mismatch: {self.total_size_bytes} != {self.buffer.nbytes}"
        # self.buffer_id = f"{self.device}_{id(self.buffer)}"

        self.sub_name_tensor_map: Dict[Tuple[str, ...], torch.Tensor] = self._build_sub_tensor_map()
        # Build slice names mapping: Dict[dim_idx] -> Dict[name] -> order_idx
        # This allows quick lookup of a name's position within each dimension
        self.slice_name_to_idx_map: Dict[int, Dict[str, int]] = self._build_slice_name_map()
        self.slice_idx_combinations = self._gen_slice_idx_combinations(self.layout_meta.slice_names_list)
        
        logger.debug(
            f"Initialized StaticMemoryPool {self.name} {self.layout_meta.sub_names_list} {self.layout_meta.slice_names_list} on {self.device}: "
            f"shape={self.tensor_shape}, dtype={dtype}, "
            f"size={self.total_size_bytes / (1024**3):.4f} GB"
        )

    def set_ipc_meta(self, ipc_meta: IpcMeta):
        self.ipc_meta = ipc_meta

    def _alloc_buffer(self) -> torch.Tensor:
        if self.device == "cpu" and not self.use_shared_memory:
            # L2 is private to MemoryManager: transfers use its registered data
            # pointer and no role process reconstructs this tensor via IPC.
            # Anonymous CPU storage leaves the bounded /dev/shm pool available
            # for tmp buffers, which do require cross-process mmap views.
            return torch.empty(self.tensor_shape, dtype=self.dtype, device="cpu")
        return alloc_share_tensor(self.buffer_name, self.tensor_shape, self.dtype, self.device)

    def cleanup(self) -> None:
        """Release this paged buffer and remove its CPU/SSD backing file."""
        file_name = (
            _get_share_file_name(self.device, self.buffer_name)
            if self.use_shared_memory
            else None
        )
        self.sub_name_tensor_map.clear()
        del self.buffer
        if file_name is not None and os.path.exists(file_name):
            try:
                os.remove(file_name)
            except OSError as exc:
                logger.warning(
                    "failed to remove paged-memory backing file %s: %s",
                    file_name,
                    exc,
                )
    
    def _build_sub_tensor_map(self) -> Dict[Tuple[str, ...], torch.Tensor]:
        """
        Build a map that splits buffer by sub_names_list
        Stores tensor slices for each sub_name combination in sub_name_tensor_map
        
        Dimension order: 
        sub_name_shape -> page_count -> page_size -> mid_shape -> slice_shape -> post_shape
        
        For each sub_name combination, returns a tensor with shape:
        (page_count, page_size, *mid_shape, *slice_shape, *post_shape)
        """
        sub_name_tensor_map: Dict[Tuple[str, ...], torch.Tensor] = {}
        
        # 以「元素」为单位计算偏移（buffer dtype 与 self.dtype 一致，索引单位即为元素）
        elems_per_post = int(np.prod(self.layout_meta.post_shape)) if self.layout_meta.post_shape else 1
        elems_per_slice = int(np.prod(self.slice_shape)) * elems_per_post if self.slice_shape else elems_per_post
        elems_per_mid = int(np.prod(self.layout_meta.mid_shape)) * elems_per_slice if self.layout_meta.mid_shape else elems_per_slice
        dummy_output_elems = self.layout_meta.first_n_token_for_dummy_output * elems_per_mid
        elems_per_sub_name = self.layout_meta.page_size * self.page_count * elems_per_mid
        
        # Generate all sub_name combinations directly
        self.sub_name_combinations = get_cartesian_product(self.layout_meta.sub_names_list)
        
        # buffer 可能是多维 tensor（GPU alloc_share_tensor 返回 tensor_shape 的 tensor），
        # 用 view(-1) 展平成 1D 后再做元素偏移切片
        flat_buffer = self.buffer.view(-1)

        # Split buffer by sub_names_list
        elem_offset = 0
        for sub_names_tuple in self.sub_name_combinations:
            
            # 跳过 dummy_output 区域，取实际数据区
            start_elem = elem_offset + dummy_output_elems
            end_elem = start_elem + elems_per_sub_name
            
            tensor_slice = flat_buffer[start_elem:end_elem]
            
            # Reshape to (page_count, page_size, *mid_shape, *slice_shape, *post_shape)
            reshaped = tensor_slice.reshape(
                self.page_count, 
                self.layout_meta.page_size, 
                *self.layout_meta.mid_shape,
                *self.slice_shape,
                *self.layout_meta.post_shape
            )
            sub_name_tensor_map[sub_names_tuple] = reshaped
            
            elem_offset += elems_per_sub_name + dummy_output_elems
        
        logger.debug(
            f"Built sub_name_tensor_map with {len(sub_name_tensor_map)} entries for {self.name}"
        )
        return sub_name_tensor_map
    
    def _build_slice_name_map(self) -> Dict[int, Dict[str, int]]:
        """
        Build a mapping from slice names to their indices within each dimension
        
        Returns:
            Dict[dim_idx] -> Dict[name] -> position_in_dim
            e.g. {0: {'key': 0, 'value': 1}, 1: {'cache_0': 0, 'cache_1': 1}}
        """
        name_to_idx_map: Dict[int, Dict[str, int]] = {}
        
        for dim_idx, slice_names in enumerate(self.layout_meta.slice_names_list):
            name_to_idx_map[dim_idx] = {name: pos for pos, name in enumerate(slice_names)}
        
        return name_to_idx_map
    
    def _gen_slice_idx_combinations(self, slice_names_list):
        # Convert slice_names_list to [[dim], [pos], ...] format
        # First, convert each name to its position using slice_name_to_idx_map
        slice_dims_and_pos: List[List[int]] = []
        
        for dim_idx, dim_names in enumerate(slice_names_list):
            dim_positions = []
            for name in dim_names:
                if dim_idx in self.slice_name_to_idx_map and name in self.slice_name_to_idx_map[dim_idx]:
                    pos = self.slice_name_to_idx_map[dim_idx][name]
                    dim_positions.append(pos)
                else:
                    logger.warning(f"Slice name '{name}' not found in dimension {dim_idx}")
            
            if dim_positions:
                slice_dims_and_pos.append(sorted(dim_positions))
        
        if not slice_dims_and_pos:
            logger.warning(f"No matching slices found for {slice_names_list}")
            return []
        # Generate cartesian product of slice indices
        slice_idx_combinations = get_cartesian_product(slice_dims_and_pos)  # type: ignore

        return slice_idx_combinations

        
    def get_slice_tensor(
        self,
        sub_names_list: List[List[str]],
        page_idx_list: List[int],
        slice_names_list: List[List[str]],
        return_alloc_info: bool = False,
        # merge_continuous: bool = False,
    ) -> Dict[Tuple[Tuple[str, ...], int, Tuple[str, ...]], List[torch.Tensor]]:
        """
        Get pointers and byte lengths for requested slices across multiple pages
        
        Strategy:
        1. Convert slice_names_list to dimension+position representation: [[dim], [pos], ...]
        2. Generate cartesian product of all dim/pos combinations
        3. For each (sub_names, slice_idx_tuple, page_idx) combination, calculate byte offset
        4. Sort by offset and merge continuous regions based on address continuity only
        
        Args:
            sub_names_list: List of sub_names lists for cartesian product
            page_idx_list: List of page indices to access (can be non-contiguous)
            slice_names_list: List of slice name lists
            merge_continuous: Whether to merge continuous memory regions (default: True)
        
        Returns:
            List of (start_byte_offset, byte_length) tuples
        """
        # Generate cartesian product of sub_names_list
        if sub_names_list is None:
            sub_names_combinations = self.sub_name_combinations
        else:
            sub_names_combinations = get_cartesian_product(sub_names_list)
        # page_idx_list = sorted(page_idx_list)
        
        if slice_names_list is not None:
            slice_idx_combinations = self._gen_slice_idx_combinations(slice_names_list)
            return_full_slice = False
        else:
            slice_idx_combinations = None
            return_full_slice = True
        
        # sub_name_tensor_map 中的 tensor 已是多维结构，直接用多维索引访问，无需计算 flat strides
        
        # Collect all memory regions as (offset, length) pairs
        all_regions: Dict[Tuple[Tuple[str, ...], int, Tuple[str, ...]], List[torch.Tensor]] = {}
        
        for sub_names_tuple in sub_names_combinations:
            if sub_names_tuple not in self.sub_name_tensor_map:
                logger.debug(f"Sub_names {sub_names_tuple} not found")
                continue
            sub_name_tensor = self.sub_name_tensor_map[sub_names_tuple]

            # For each page index
            for page_idx in page_idx_list:
                if page_idx >= self.page_count:
                    logger.warning(f"Page index {page_idx} out of range")
                    continue
                
                # sub_name_tensor shape: (page_count, page_size, *mid_shape, *slice_shape, *post_shape)
                # 直接用多维索引访问，无需 flat 元素偏移

                # If return_full_slice is True, return entire page without slicing
                if return_full_slice:
                    # return_full_slice 时整页返回，slice 部分用约定标记 (PAGE_MEMORY_DEFAULT_KEY,)。
                    # _rename_page_memroy_key 通过判断 slice_idx_tuple == (PAGE_MEMORY_DEFAULT_KEY,)
                    # 来决定是否将 slice 信息追加到 key，保持两侧格式严格一致。
                    key = (sub_names_tuple, page_idx, (PAGE_MEMORY_DEFAULT_KEY,))
                    if key not in all_regions:
                        all_regions[key] = []
                    # sub_name_tensor[page_idx] → shape (page_size, *mid_shape, *slice_shape, *post_shape)
                    final_tensor = sub_name_tensor[page_idx]
                    if return_alloc_info:
                        all_regions[key].append(AllocationInfo(
                            tensor_name=self.buffer_name,
                            offset=final_tensor.data_ptr() - self.buffer.data_ptr(),
                            size=final_tensor.nbytes,
                            dtype=final_tensor.dtype,
                            shape=final_tensor.shape
                        ))
                    else:
                        all_regions[key].append(final_tensor)
                else:
                    # For each slice index combination
                    for slice_idx_tuple in slice_idx_combinations:
                        for page_size_idx in range(self.layout_meta.page_size):
                            # 构建多维索引：[page_idx, page_size_idx, *mid全0, *slice_idx_tuple, *post全0]
                            # sub_name_tensor[page_idx, page_size_idx, mid..., slice_idx..., 0...0]
                            # 然后取整个 post_shape 块
                            idx = (page_idx, page_size_idx)
                            idx += tuple([0] * len(self.layout_meta.mid_shape))
                            idx += tuple(slice_idx_tuple)
                            # 不指定 post 维度，取完整的 post 块
                            final_tensor = sub_name_tensor[idx]  # shape: (*post_shape)
                            
                            key = (sub_names_tuple, page_idx, slice_idx_tuple)
                            if key not in all_regions:
                                all_regions[key] = []
                            if return_alloc_info:
                                all_regions[key].append(AllocationInfo(
                                    tensor_name=self.buffer_name,
                                    offset=final_tensor.data_ptr() - self.buffer.data_ptr(),
                                    size=final_tensor.nbytes,
                                    dtype=final_tensor.dtype,
                                    shape=final_tensor.shape
                                ))
                            else:
                                all_regions[key].append(final_tensor)
        
        if not all_regions:
            logger.debug(f"No regions found")
            return {}

        return all_regions

    @staticmethod
    def gen_page_memory_map(paged_memories: List['PagedMemory'], slots: List[int], sub_names_list: List[List[str]]=None, return_alloc_info=False):
        ret_map = {}
        # [TP-DIAG] 一次性打印 paged_memory_list 结构,验证 TP=2 假设:
        # 同一 storage tier 下,kv_buffer 的多张 TP 卡会各自 append 成独立
        # PagedMemory,导致下面的 extend 把不同 head 分片合并进同一 key。
        # 这段日志只打一次(第一次调用时),不产生持续开销。
        # if not getattr(PagedMemory, "_tp_diag_logged", False) and paged_memories:
        #     try:
        #         for idx, _pm in enumerate(paged_memories):
        #             _lm = _pm.layout_meta
        #             logger.warning(
        #                 f"[TP-DIAG] paged_memory[{idx}] name={_pm.name} "
        #                 f"device={_pm.device} "
        #                 f"sub_names_list={_lm.sub_names_list} "
        #                 f"slice_names_list={_lm.slice_names_list} "
        #                 f"page_count={_pm.page_count} page_size={_lm.page_size}"
        #             )
        #         PagedMemory._tp_diag_logged = True
        #     except Exception as _e:
        #         logger.warning(f"[TP-DIAG] intro print failed: {_e}")

        for mem in paged_memories:
            cur_map = mem.get_slice_tensor(sub_names_list, slots, None, return_alloc_info=return_alloc_info)
            for k, v in cur_map.items():
                if k not in ret_map:
                    ret_map[k] = []
                ret_map[k].extend(v)

        # [TP-DIAG] 只要检测到 tensor_list 长度 > 1,就把每个 tensor 的
        # data_ptr / device / dtype / shape 打出来,便于确认它们分别来自
        # 哪个 PagedMemory(即哪张 TP 卡)。这里改用 warning 且限流:每个
        # 独特 key 只打一次,避免日志爆炸。
        # if not hasattr(PagedMemory, "_tp_diag_seen_keys"):
        #     PagedMemory._tp_diag_seen_keys = set()
        # for k, v in ret_map.items():
        #     if len(v) > 1 and k not in PagedMemory._tp_diag_seen_keys:
        #         PagedMemory._tp_diag_seen_keys.add(k)
        #         try:
        #             tinfos = []
        #             for t in v:
        #                 if return_alloc_info:
        #                     # v 是 AllocationInfo 列表,不含 device/dtype
        #                     tinfos.append(str(t))
        #                 else:
        #                     tinfos.append(
        #                         f"data_ptr={hex(t.data_ptr())} device={t.device} "
        #                         f"dtype={t.dtype} shape={tuple(t.shape)} nbytes={t.nbytes}"
        #                     )
        #             logger.warning(
        #                 f"[TP-DIAG] gen_page_memory_map key={k} got {len(v)} tensors; "
        #                 f"tensors=[{' | '.join(tinfos)}]"
        #             )
        #         except Exception as _e:
        #             logger.warning(f"[TP-DIAG] tensor dump failed for key={k}: {_e}")

        return ret_map
    
    @staticmethod
    def get_candidate_groups(layout_metas_dict: Dict[str, List[LayoutMeta]]) -> List[Tuple]:
        """
        计算所有能够覆盖完整 layout 的 group_layout_id 组合，并按优先级排序返回。

        每个具体的 (k_prefix, sub_names_tuple, slice_idx_tuple) 三元组（称为一个「layout key」）
        可被若干 group_layout_id 覆盖。本方法枚举所有满足以下条件的 group 组合：
            对每一种 layout key，所选组合中至少有一个 group 能覆盖它。

        排序规则（优先级从高到低）：
          1. 组合中 group 数量越少越优先（元素个数升序）
          2. 相同大小时，组合中各 group 在 all_layout_group_layout_ids_list 里的出现次数
             之和越小越优先（出现次数少 = 该 group 覆盖范围窄 = 数据更精准）
          3. 以上均相同时，按字典序升序

        算法说明（全量集合覆盖枚举 + 有序输出）：
          1. 构建 key → 能覆盖它的 group 集合 的映射。
          2. 对每种「覆盖模式」去重，得到 all_layout_group_layout_ids_list，
             其中每个元素是一个有序 tuple，表示「能覆盖该类 key 的所有 group」。
          3. 统计每个 group 在所有覆盖模式中的出现次数（frequency）。
          4. 回溯枚举所有有效覆盖组合（无大小上限剪枝），去重后按上述规则排序。

        Args:
            layout_metas_dict: Dict[group_layout_id, List[LayoutMeta]]
                每个 group_layout_id 对应其包含的所有 LayoutMeta。

        Returns:
            List[Tuple]: 所有有效覆盖组合，每个组合是内部元素已排序的 tuple。
            排序：先按组合大小升序，再按元素出现频次总和升序，最后按字典序升序。

        Example:
            all_layout_group_layout_ids_list = [(1, 2), (2, 3)]
            # group 出现次数：1→1次, 2→2次, 3→1次
            # 所有有效覆盖组合及排序：
            #   (2,)   大小=1, 出现次数和=2  ← 最优先
            #   (1, 3) 大小=2, 出现次数和=2  ← 次之（频次和最小）
            #   (1, 2) 大小=2, 出现次数和=3
            #   (2, 3) 大小=2, 出现次数和=3
            # 返回：[(2,), (1, 3), (1, 2), (2, 3)]
        """
        # ── 第一步：构建 key → groups 映射 ──────────────────────────────────
        all_layout_dict: Dict[Tuple, List[str]] = {}
        for group_layout_id, layout_metas in layout_metas_dict.items():
            for layout_meta in layout_metas:
                k_prefix = layout_meta.compute_layout_id(skip_sub_and_slice_names_list=True)
                sub_names_combinations = get_cartesian_product(layout_meta.sub_names_list)
                slice_idx_combinations = get_cartesian_product(layout_meta.slice_names_list)
                for sub_names_tuple in sub_names_combinations:
                    for slice_idx_tuple in slice_idx_combinations:
                        k = (k_prefix, sub_names_tuple, slice_idx_tuple)
                        if k not in all_layout_dict:
                            all_layout_dict[k] = []
                        if group_layout_id not in all_layout_dict[k]:
                            all_layout_dict[k].append(group_layout_id)

        if not all_layout_dict:
            return []

        # ── 第二步：对覆盖模式去重 ────────────────────────────────────────────
        # 每种 key 对应一个「覆盖模式」（能覆盖它的 group 集合）；
        # 相同模式只需保留一份，因为覆盖其中一份即覆盖了所有相同模式的 key。
        all_layout_group_layout_ids_list: List[Tuple] = list(
            set(tuple(sorted(v)) for v in all_layout_dict.values())
        )

        # ── 第三步：统计每个 group 在覆盖模式中的出现频次 ─────────────────────
        # 出现频次越高，说明该 group 覆盖的 key 类型越多（数据冗余度越高）；
        # 优先选出现频次低的 group 组合，意味着选用的每个 group 各司其职、更精准。
        group_freq: Dict[Any, int] = Counter(
            g for pattern in all_layout_group_layout_ids_list for g in pattern
        )

        # ── 第四步：全量集合覆盖枚举（幂集枚举） ────────────────────────────
        # 枚举所有 group 的子集，筛选出能覆盖全部模式的组合。
        # 对每个候选子集 S，检查：对每个覆盖模式 pattern，S ∩ pattern ≠ ∅。
        all_groups: List = sorted(set(g for pattern in all_layout_group_layout_ids_list for g in pattern))
        all_groups_set = set(all_groups)
        valid_results: List[Tuple] = []

        for r in range(1, len(all_groups) + 1):
            for combo in itertools.combinations(all_groups, r):
                combo_set = set(combo)
                # 检查 combo_set 是否覆盖所有模式
                if all(any(g in combo_set for g in pattern) for pattern in all_layout_group_layout_ids_list):
                    valid_results.append(combo)  # combinations 已按 all_groups 排序，无需 sorted

        # ── 第五步：过滤全集组合 ──────────────────────────────────────────────
        # 若全集（包含所有 group 的组合）之外存在其他有效子集，则全集是冗余的，不返回。
        # 若全集是唯一有效组合（例如所有模式均互斥时），则保留全集。
        has_non_full = any(set(c) != all_groups_set for c in valid_results)
        if has_non_full:
            valid_results = [c for c in valid_results if set(c) != all_groups_set]

        # ── 第六步：按排序规则排序后返回 ──────────────────────────────────────
        def sort_key(combo: Tuple):
            freq_sum = sum(group_freq.get(g, 0) for g in combo)
            return (len(combo), freq_sum, combo)

        return sorted(valid_results, key=sort_key)
