from typing import List, Optional
import os
import time
import concurrent.futures

from omni_flow.utils import logging
logger = logging.getLogger(__name__)


class TransferEngine:

    def __init__(
        self,
        hostname: str,
        ib_device: Optional[str] = None,
        thread_pool_size: int = 16,
    ):
        try:
            from mooncake.engine import TransferEngine as MooncakeTransferEngine
        except ImportError as e:
            raise ImportError(
                "Please install mooncake by following the instructions at "
                "https://github.com/kvcache-ai/Mooncake/blob/main/doc/en/build.md "  # noqa: E501
                "to run SGLang with TransferEngine."
            ) from e

        self.engine = MooncakeTransferEngine()
        self.hostname = hostname
        self.ib_device = ib_device

        self.initialize(
            hostname=self.hostname,
            device_name=self.ib_device,
        )
        self.session_id = f"{self.hostname}:{self.engine.get_rpc_port()}"
        self.cache_copy_exector = concurrent.futures.ThreadPoolExecutor(max_workers=thread_pool_size)

    def register(self, ptr, length):
        try:
            ret_value = self.engine.register_memory(ptr, length)
        except Exception:
            # Mark register as failed
            ret_value = -1

        if ret_value != 0:
            logger.debug("Mooncake memory registration %s failed.", ptr)

    def transfer_engine_register(self, ptrs, data_lens, row_data_lens):
        for ptr, data_len, row_data_len in zip(ptrs, data_lens, row_data_lens):
            assert data_len % row_data_len == 0, f"transfer_engine_register error {data_len}/{row_data_len}"
            chunk_size = 4 * 1024 * 1024 * 1024
            if data_len <= chunk_size:
                self.engine.register_memory(ptr, data_len)
            else:
                if row_data_len > chunk_size:
                    logger.warning(f"transfer_engine_register row_data_len too big may block transfer_engine.register")
                # offset = 0
                # while offset < data_len:
                #     current_chunk_size = min(chunk_size, data_len - offset)
                #     self.engine.register_memory(ptr + offset, current_chunk_size)
                #     offset += current_chunk_size
                # for row_idx in range(0, row_data_len):
                #     self.engine.register_memory(ptr + row_data_len * row_idx, row_data_len)
                
                # Register in chunks of rows to avoid too many register calls and respect chunk_size
                num_rows = data_len // row_data_len
                rows_per_chunk = chunk_size // row_data_len
                if rows_per_chunk == 0: 
                    rows_per_chunk = 1
                
                for i in range(0, num_rows, rows_per_chunk):
                    current_rows = min(rows_per_chunk, num_rows - i)
                    current_size = current_rows * row_data_len
                    self.engine.register_memory(ptr + i * row_data_len, current_size)

    def deregister(self, ptr):
        try:
            ret_value = self.engine.unregister_memory(ptr)
        except Exception:
            # Mark deregister as failed
            ret_value = -1

        if ret_value != 0:
            logger.debug("Mooncake memory deregistration %s failed.", ptr)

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

    def transfer_sync(
        self, session_id: str, buffer: int, peer_buffer_address: int, length: int
    ) -> int:
        """Synchronously transfer data to the specified address."""
        try:
            # the first time: based on session_id (which contains remote_ip) to construct a queue pair, and cache the queue pair
            # later: based on the cached queue pair to send data
            ret = self.engine.transfer_sync_write(
                session_id, buffer, peer_buffer_address, length
            )
        except Exception:
            # Mark transfer request as failed
            ret = -1

        if ret < 0:
            # Do not raise an exception here, since some transfer requests fail should be accepted and the execution thread should not be stopped.
            logger.debug(
                "Failed to transfer data from %s to %s - %s.",
                buffer,
                session_id,
                peer_buffer_address,
            )

        return ret

    def batch_transfer_sync(
        self,
        session_id: str,
        buffers: List[int],
        peer_buffer_addresses: List[int],
        lengths: List[int],
    ) -> int:
        """Synchronously transfer data to the specified addresses in batches."""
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
            ret = -1

        if ret < 0:
            logger.error(
                "[batch_transfer_sync] FAILED ret=%d session=%s n_buffers=%d total_bytes=%d.",
                ret, session_id, len(buffers), sum(lengths),
            )
        return ret

    def transfer_submit_write(
        self, session_id: str, buffer: int, peer_buffer_address: int, length: int
    ) -> int:
        """ASynchronously transfer data to the specified address."""

        batch_id = self.engine.transfer_submit_write(
            session_id, buffer, peer_buffer_address, length
        )
        return batch_id

    def transfer_check_status(self, batch_id: int) -> int:
        status = self.engine.transfer_check_status(batch_id)
        return status

    # def transfer_sync_read(
    #     self, session_id: str, buffer: int, peer_buffer_address: int, length: int
    # ) -> int:
    #     return self.engine.transfer_sync_read(
    #         session_id, buffer, peer_buffer_address, length
    #     )
    
    def _transfer_sync_read_with_timing(
        self, session_id: str, target_addr: int, source_addr: int, item_len: int
    ):
        """包装 transfer_sync_read，返回 (result, error, start_time, end_time) 供 batch 统计使用。"""
        start_time = time.time()
        error = None
        result = -1
        try:
            result = self.engine.transfer_sync_read(session_id, target_addr, source_addr, item_len)
        except Exception as e:
            error = e
        end_time = time.time()
        return result, error, start_time, end_time

    def batch_transfer_sync_read(self,
                    session_id,
                    target_addr_list: List[int],
                    source_addr_list: List[int],
                    item_len_list: List[int],
                    timeout: float = 10.0):
        """批量同步读（远端 → 本地）。

        优先使用 mooncake 原生 ``batch_transfer_sync_read``（对称于已用的
        ``batch_transfer_sync_write``，需 mooncake-transfer-engine >= 0.3.4.post2）：
        一次调用把整批 chunk 交给引擎内部并发调度，避免 Python 侧
        ThreadPoolExecutor 逐个 ``submit(transfer_sync_read)`` 的线程调度开销
        与 GIL 竞争。

        """
        if not target_addr_list:
            return
        engine_batch_read = getattr(self.engine, "batch_transfer_sync_read", None)
        if engine_batch_read is None:
            raise NotImplementedError("mooncake-transfer-engine >= 0.3.4.post2 is required for batch_transfer_sync_read")
        start_time = time.time()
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
            raise RuntimeError(f"batch_transfer_sync_read failed: {e}")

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

    def get_session_id(self):
        return self.session_id