from numbers import Integral
from typing import List, Optional
import threading
import time

from omni_flow.utils import logging
logger = logging.getLogger(__name__)


class TransferEngine:

    def __init__(
        self,
        hostname: str,
        ib_device: Optional[str] = None,
    ):
        try:
            from mooncake.engine import TransferEngine as MooncakeTransferEngine
        except ImportError as e:
            raise ImportError(
                "Please install mooncake by following the instructions at "
                "https://github.com/kvcache-ai/Mooncake/blob/main/doc/en/build.md "  # noqa: E501
                "to run SGLang with TransferEngine."
            ) from e

        # Ascend 路径:Mooncake 的 AscendDirectTransport 在 install 时直接调
        # aclrtGetDevice 拿当前线程的 device,如果调用方从没 aclrtSetDevice 过,
        # 会返回 107002(ACL_ERROR_RT_CONTEXT_NULL),整个 transport 装不上,
        # transfer_engine.initialize() 失败。MemoryManager 进程不持有任何 torch
        # tensor,自己不会主动建立 ACL context,必须在这里显式 set_device 一下。
        # ASCEND_RT_VISIBLE_DEVICES 限制后,逻辑 device 0 即本进程被分配的物理卡。
        try:
            import torch_npu  # noqa: F401
            import torch
            if torch.npu.is_available():
                torch.npu.set_device(0)
        except ImportError:
            pass
        except Exception as e:
            logger.warning(
                f"torch_npu detected but set_device(0) failed: {e}. "
                "Mooncake AscendDirectTransport may fail to init."
            )

        self.engine = MooncakeTransferEngine()
        self.hostname = hostname
        self.ib_device = ib_device

        self.initialize(
            hostname=self.hostname,
            device_name=self.ib_device,
        )
        self.session_id = f"{self.hostname}:{self.engine.get_rpc_port()}"
        self._registered_regions = {}
        # close 会阻止新操作并等待在途 native 调用结束；正常传输之间仍可并发。
        self._state_cv = threading.Condition()
        self._active_operations = 0
        self._closed = False

    @staticmethod
    def _validate_region(ptr: int, length: int) -> None:
        if isinstance(ptr, bool) or not isinstance(ptr, Integral) or ptr <= 0:
            raise ValueError(f"ptr must be a positive integer, got {ptr!r}")
        if isinstance(length, bool) or not isinstance(length, Integral) or length <= 0:
            raise ValueError(f"length must be a positive integer, got {length!r}")

    def _begin_operation(self) -> None:
        with self._state_cv:
            if self._closed:
                raise RuntimeError("TransferEngine is closed")
            self._active_operations += 1

    def _end_operation(self) -> None:
        with self._state_cv:
            self._active_operations -= 1
            if self._active_operations == 0:
                self._state_cv.notify_all()

    @staticmethod
    def _validate_batch(buffers, peer_buffer_addresses, lengths) -> None:
        if not (len(buffers) == len(peer_buffer_addresses) == len(lengths)):
            raise ValueError(
                "batch arguments must have equal lengths: "
                f"buffers={len(buffers)}, peers={len(peer_buffer_addresses)}, "
                f"lengths={len(lengths)}"
            )
        for buffer, peer, length in zip(buffers, peer_buffer_addresses, lengths):
            TransferEngine._validate_region(buffer, length)
            TransferEngine._validate_region(peer, length)

    def register(self, ptr: int, length: int) -> bool:
        self._validate_region(ptr, length)
        ptr, length = int(ptr), int(length)
        self._begin_operation()
        try:
            # 同一 ptr 的查重、native register 和记账必须原子，防止两个调用
            # 同时观察到未注册后重复进入 native 层。
            with self._state_cv:
                registered_length = self._registered_regions.get(ptr)
                if registered_length is not None:
                    if registered_length != length:
                        raise RuntimeError(
                            f"memory at ptr={ptr:#x} is already registered with "
                            f"length={registered_length}, requested={length}"
                        )
                    return False
                try:
                    ret_value = self.engine.register_memory(ptr, length)
                except Exception as e:
                    raise RuntimeError(
                        f"Mooncake memory registration raised for ptr={ptr:#x}, length={length}"
                    ) from e
                if ret_value != 0:
                    raise RuntimeError(
                        f"Mooncake memory registration failed for ptr={ptr:#x}, "
                        f"length={length}, ret={ret_value}"
                    )
                self._registered_regions[ptr] = length
                return True
        finally:
            self._end_operation()

    def deregister(self, ptr: int) -> None:
        self._validate_region(ptr, 1)
        ptr = int(ptr)
        self._begin_operation()
        try:
            # 查找、native unregister 和移除记账保持原子，避免并发 double-unregister。
            with self._state_cv:
                if ptr not in self._registered_regions:
                    return
                try:
                    ret_value = self.engine.unregister_memory(ptr)
                except Exception as e:
                    raise RuntimeError(
                        f"Mooncake memory deregistration raised for ptr={ptr:#x}"
                    ) from e
                if ret_value != 0:
                    raise RuntimeError(
                        f"Mooncake memory deregistration failed for ptr={ptr:#x}, ret={ret_value}"
                    )
                del self._registered_regions[ptr]
        finally:
            self._end_operation()

    def initialize(
        self,
        hostname: str,
        device_name: Optional[str],
    ) -> None:
        """Initialize the mooncake instance."""
        ret_value = self.engine.initialize(
            hostname,
            "P2PHANDSHAKE",
            "rdma",
            device_name if device_name is not None else "",
        )
        if ret_value != 0:
            logger.error("Mooncake Transfer Engine initialization failed.")
            raise RuntimeError("Mooncake Transfer Engine initialization failed.")

    def batch_transfer_sync(
        self,
        session_id: str,
        buffers: List[int],
        peer_buffer_addresses: List[int],
        lengths: List[int],
    ) -> int:
        """Synchronously transfer data to the specified addresses in batches."""
        self._validate_batch(buffers, peer_buffer_addresses, lengths)
        if not buffers:
            return 0
        self._begin_operation()
        try:
            ret = self.engine.batch_transfer_sync_write(
                session_id, buffers, peer_buffer_addresses, lengths
            )
        except Exception as e:
            # Inform user to upgrade mooncake-transfer-engine >= 0.3.4.post2
            if not hasattr(self.engine, "batch_transfer_sync_write"):
                raise RuntimeError(
                    "Mooncake's batch transfer requires mooncake-transfer-engine >= 0.3.4.post2. "
                    "Please upgrade Mooncake by 'pip install mooncake-transfer-engine --upgrade'"
                )
            # 之前 logger.debug 静默吞掉，但 _handle_request 看 method 不抛
            # 就把这个 -1 包成 success response 返回 —— caller 误以为传输成功，
            # 下游用 0 字节的 KV 跑出乱码。升级为 ERROR，留下可观测痕迹。
            logger.error(
                f"[batch_transfer_sync] engine raised: {type(e).__name__}: {e} "
                f"(session={session_id} buffers={len(buffers)} bytes={sum(lengths)})"
            )
            raise RuntimeError(f"batch_transfer_sync failed: {e}") from e
        finally:
            self._end_operation()

        if ret != 0:
            logger.error(
                "[batch_transfer_sync] FAILED ret=%d session=%s n_buffers=%d total_bytes=%d.",
                ret, session_id, len(buffers), sum(lengths),
            )
            raise RuntimeError(f"batch_transfer_sync error {ret}")
        return 0

    def batch_transfer_sync_read(
        self,
        session_id,
        target_addr_list: List[int],
        source_addr_list: List[int],
        item_len_list: List[int],
    ):
        """批量同步读（远端 → 本地）。

        优先使用 mooncake 原生 ``batch_transfer_sync_read``（对称于已用的
        ``batch_transfer_sync_write``，需 mooncake-transfer-engine >= 0.3.4.post2）：
        一次调用把整批 chunk 交给引擎内部并发调度，避免 Python 侧
        ThreadPoolExecutor 逐个 ``submit(transfer_sync_read)`` 的线程调度开销
        与 GIL 竞争。

        """
        self._validate_batch(target_addr_list, source_addr_list, item_len_list)
        if not target_addr_list:
            return 0
        engine_batch_read = getattr(self.engine, "batch_transfer_sync_read", None)
        if engine_batch_read is None:
            raise NotImplementedError("mooncake-transfer-engine >= 0.3.4.post2 is required for batch_transfer_sync_read")
        start_time = time.time()
        self._begin_operation()
        try:
            ret = engine_batch_read(
                session_id, target_addr_list, source_addr_list, item_len_list
            )
        except Exception as e:
            logger.error(
                f"[batch_transfer_sync_read] engine raised: {type(e).__name__}: {e} "
                f"(session={session_id} buffers={len(target_addr_list)} "
                f"bytes={sum(item_len_list)})",
                exc_info=True,
            )
            raise RuntimeError(f"batch_transfer_sync_read failed: {e}") from e
        finally:
            self._end_operation()

        if ret != 0:
            logger.error(
                "[batch_transfer_sync_read] FAILED ret=%d session=%s n_buffers=%d "
                "total_bytes=%d.",
                ret, session_id, len(target_addr_list), sum(item_len_list),
            )
            raise RuntimeError(f"batch_transfer_sync_read error {ret}")

        logger.debug(
            f"[batch_transfer_sync_read] native batch ok: n_buffers={len(target_addr_list)} "
            f"total_bytes={sum(item_len_list)} "
            f"elapsed={(time.time() - start_time) * 1000:.2f}ms"
        )
        return 0

    def split_batch_at_registration_boundaries(
        self,
        target_addr_list: List[int],
        source_addr_list: List[int],
        item_len_list: List[int],
        source_chunk_lengths_list: List[Optional[List[int]]],
    ):
        """Split logical copies at both local and producer MR boundaries.

        Mooncake 0.3.5 uses fixed-size internal slices and rejects a slice
        crossing either memory registration. Producer chunk lengths arrive
        with ``TensorMeta``; local target boundaries come from this engine's
        authoritative registration ledger.
        """
        self._validate_batch(target_addr_list, source_addr_list, item_len_list)
        if len(source_chunk_lengths_list) != len(item_len_list):
            raise ValueError(
                "source chunk metadata must match transfer item count: "
                f"chunks={len(source_chunk_lengths_list)}, "
                f"items={len(item_len_list)}"
            )
        with self._state_cv:
            regions = sorted(self._registered_regions.items())

        split_targets = []
        split_sources = []
        split_lengths = []
        for target, source, length, source_chunks in zip(
            target_addr_list,
            source_addr_list,
            item_len_list,
            source_chunk_lengths_list,
        ):
            target = int(target)
            source = int(source)
            length = int(length)
            chunks = [length] if source_chunks is None else [
                int(value) for value in source_chunks
            ]
            if any(value <= 0 for value in chunks) or sum(chunks) != length:
                raise ValueError(
                    "producer transfer chunks must be positive and sum to "
                    f"the item length: chunks={chunks}, length={length}"
                )
            source_index = 0
            source_remaining = chunks[0]
            offset = 0
            while offset < length:
                target_cursor = target + offset
                target_region = next(
                    (
                        (ptr, region_length)
                        for ptr, region_length in regions
                        if ptr <= target_cursor < ptr + region_length
                    ),
                    None,
                )
                if target_region is None:
                    raise RuntimeError(
                        "transfer target range is outside registered memory "
                        f"at {target_cursor:#x}"
                    )
                target_ptr, target_region_length = target_region
                target_remaining = (
                    target_ptr + target_region_length - target_cursor
                )
                chunk_length = min(
                    length - offset, source_remaining, target_remaining
                )
                split_targets.append(target_cursor)
                split_sources.append(source + offset)
                split_lengths.append(chunk_length)
                offset += chunk_length
                source_remaining -= chunk_length
                if source_remaining == 0 and offset < length:
                    source_index += 1
                    source_remaining = chunks[source_index]
        return split_targets, split_sources, split_lengths

    def close(self) -> None:
        """Stop new operations, drain in-flight calls, then close the native engine."""
        with self._state_cv:
            if self._closed:
                return
            self._closed = True
            while self._active_operations:
                self._state_cv.wait()
            ptrs = list(self._registered_regions)

        for ptr in reversed(ptrs):
            try:
                ret_value = self.engine.unregister_memory(ptr)
                if ret_value != 0:
                    raise RuntimeError(f"ret={ret_value}")
                with self._state_cv:
                    self._registered_regions.pop(ptr, None)
            except Exception as e:
                logger.warning(
                    f"TransferEngine close: failed to deregister {ptr:#x}: {e}"
                )

        close_fn = getattr(self.engine, "close", None) or getattr(
            self.engine, "shutdown", None
        )
        if close_fn is not None:
            try:
                close_fn()
            except Exception as e:
                logger.warning(f"TransferEngine native close failed: {e}")

    def get_session_id(self):
        return self.session_id
