"""端到端 RDMA TransferEngine 双进程联通性测试 —— 不依赖任何 omni_flow 业务代码。

直接拉起 ``omni_flow.data_flow.transfer_engine.TransferEngine``，在两台机器上
分别以 server / client 模式跑（也支持单机 loopback 模式自联通）：

  server (有数据)：
    1. 起 TE，可选 register buffer
    2. 申请一块 buffer 写入魔数
    3. 起一个 TCP 控制 socket（仅做握手），把 ``(session_id, buffer_addr, length)`` 发给 client
    4. 等 client 完成后退出
  client (拉数据)：
    1. 起 TE，可选 register buffer
    2. 申请一块本地 buffer 全 0
    3. 通过 TCP 控制 socket 拿到 server 的 ``(session_id, buffer_addr, length)``
    4. 调 ``batch_transfer_sync_read`` 把数据从 server 拉到本地 buffer
    5. 校验本地 buffer 是否等于魔数
  loopback (单进程自测)：
    起两个 TE 实例（server + client）跑在同进程不同端口，验证 RDMA 本身 OK；
    loopback 通了但跨机失败，问题就在跨机网络 / fabric / 对端配置，不是本机 TE。

----------------------------------------------------------------------
排查思路（出现 batch_transfer_sync_read / write 报错时按顺序排）
----------------------------------------------------------------------
1. 先跑 ``loopback --device cpu`` —— 验证本机 RDMA stack（CPU buffer）OK
2. 再跑 ``loopback --device cuda`` —— 验证本机 GPUDirect RDMA OK
   （CPU 通但 cuda 不通通常是 nv_peer_mem / mlx_compat 驱动没装好）
3. 跨机 ``server`` + ``client`` --device cpu —— 验证跨机 RDMA fabric 通
4. 跨机 ``server`` + ``client`` --device cuda —— 这是生产 KV cache 的实际场景
5. 失败时看 mooncake 错误：
     - "Failed to modify QP to RTR" / "received packet mismatch" → 两端 RDMA fabric
       不互通（RoCE vs IB / 不同 subnet 等），找运维或换机器
     - "transport retry counter exceeded" → QP 建好但写入丢包/超时，常见是 PFC
       没配 / MTU 不一致 / 跨子网 RDMA routing 不通
     - "Cannot make connection for endpoint" → mooncake handshake TCP 端口不通，查防火墙
6. ``--ib-device mlx5_X`` 把两端钉到同一块 NIC，能区分 "网卡选错" 与 "fabric 不通"
7. ``--buffer-mb`` 拉大（如 64 / 256）测稳定带宽下的丢包

----------------------------------------------------------------------
用法
----------------------------------------------------------------------

# 单机自测（推荐先跑这两个，验证本机 RDMA + GPUDirect）：
python -m omni_flow.data_flow.test_transfer_engine_pair loopback \
    --bind-host 127.0.0.1 --device cpu  --buffer-mb 4
python -m omni_flow.data_flow.test_transfer_engine_pair loopback \
    --bind-host 127.0.0.1 --device cuda --buffer-mb 4

# 跨机 GPU↔GPU（生产 KV 实际场景）：
# 第一台（server，例如 33.29.20.162）：
python -m omni_flow.data_flow.test_transfer_engine_pair server \
    --bind-host 33.29.20.162 --ctrl-port 18888 \
    --device cuda --buffer-mb 4

# 第二台（client，例如 10.238.142.65）：
python -m omni_flow.data_flow.test_transfer_engine_pair client \
    --bind-host 10.238.142.65 --server-host 33.29.20.162 \
    --ctrl-port 18888 --device cuda --buffer-mb 4

可选：
- ``--device cpu / cuda / cuda:0`` 选择测试 buffer 设备；默认 cpu。生产 KV 在 cuda，
  跨机 GPU↔GPU 必须 ``--device cuda`` 才能覆盖到。
- ``--ib-device mlx5_8`` 强制指定 InfiniBand 设备。
- ``--no-register`` 跳过 ``te.register``，区分 register 阶段与 transfer 阶段失败。
- ``--buffer-mb 64`` / ``256`` 拉大 buffer 测稳定带宽下的丢包行为。

----------------------------------------------------------------------
退出码
----------------------------------------------------------------------
  0  传输通了，buffer 内容正确
  1  TE 初始化失败 / register 失败 / 控制 socket 起不来
  2  传输 API 报错（``ret != 0`` / 抛异常 / 超时）
  3  传输完成但 buffer 内容不对
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import struct
import sys
import time
import traceback
from typing import Optional, Tuple

# 本文件是 RDMA TransferEngine 端到端连通性的 CLI 脚本（loopback / server / client
# 子命令通过 main() + argparse 入口），不是 pytest 单元测试集合。只有被 pytest
# 作为测试模块导入时才跳过；``python -m ...`` 下 ``__name__ == "__main__"``，
# 必须继续进入下方 CLI。旧实现无条件 skip，导致文档中的跨机诊断命令本身不可用。
if __name__ != "__main__":
    import pytest as _pytest

    def test_cli_only_module() -> None:
        """Keep standalone pytest invocation green without blocking the CLI."""
        _pytest.skip(
            "RDMA pair probe is a CLI; run `python -m "
            "omni_flow.data_flow.test_transfer_engine_pair ...`"
        )


# 按需调小 / 调大；buffer 必须 >= page_size，太小没意义
DEFAULT_BUFFER_MB = 4
MAGIC_BYTE = 0xA7  # server 写满 buffer 用，client 校验


def _setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("te-test")


def _alloc_aligned_buffer(nbytes: int) -> Tuple[int, "bytearray"]:
    """分配一块 CPU 上按 page 对齐的可寻址 buffer，返回 (ptr, holder)。

    holder 是 bytearray，必须保留引用阻止 GC。返回 ptr 给 TE 注册。
    用 ``ctypes`` 拿 buffer 的实际地址。
    """
    import ctypes

    # bytearray 是连续内存且可写；ctypes.addressof 拿首字节地址
    holder = bytearray(nbytes)
    addr_array = (ctypes.c_byte * nbytes).from_buffer(holder)
    ptr = ctypes.addressof(addr_array)
    return ptr, holder


class _TestBuffer:
    """统一封装 CPU/CUDA buffer，便于测试主体不区分设备类型。

    属性：
      ptr     : 起始字节地址，传给 TransferEngine.register / batch_transfer_*
      nbytes  : 字节数
      device  : 'cpu' / 'cuda:N'
      _holder : 拥有底层内存的对象（CPU 是 bytearray，CUDA 是 torch.Tensor），
                必须 keep alive 防止 GC，直到 transfer + verify 都完成。

    方法：
      fill(byte_value)   : 用单字节模式填满
      read_byte(offset)  : 读单字节，校验时用
    """

    __slots__ = ("ptr", "nbytes", "device", "_holder")

    def __init__(self, ptr: int, nbytes: int, device: str, holder):
        self.ptr = ptr
        self.nbytes = nbytes
        self.device = device
        self._holder = holder

    def fill(self, byte_value: int) -> None:
        if self.device == "cpu":
            # bytearray 切片赋值最快
            self._holder[:] = bytes([byte_value]) * self.nbytes
        else:
            import torch
            # torch.uint8 view of the underlying tensor; fill_ in-place
            self._holder.fill_(byte_value)
            # 同步保证写完成（device kernel 可能异步）
            torch.cuda.synchronize(self._holder.device)

    def read_byte(self, offset: int) -> int:
        if self.device == "cpu":
            return self._holder[offset]
        # CUDA: read 1 byte via single-element copy；调用方一般只在 mismatch
        # 时取 1-2 字节，开销可忽略
        return int(self._holder[offset].item())

    def find_first_byte_not_equal(self, expected: int) -> Optional[int]:
        """返回第一个 != expected 的字节偏移，全部相等返回 None。"""
        if self.device == "cpu":
            for i in range(self.nbytes):
                if self._holder[i] != expected:
                    return i
            return None
        import torch
        # CUDA: vectorized comparison on device，避免 nbytes 次 .item() 拉回 host
        torch.cuda.synchronize(self._holder.device)
        diff = (self._holder != expected)
        if not diff.any().item():
            return None
        idx = int(diff.nonzero()[0, 0].item())
        return idx


def _alloc_test_buffer(nbytes: int, device: str, log: logging.Logger) -> _TestBuffer:
    """根据 device 分配 _TestBuffer。device='cpu' 走 bytearray，
    'cuda' / 'cuda:N' 走 torch.empty(..., device=cuda)。CUDA 模式失败立刻抛
    （torch import / cuda available / OOM 等问题），不再 fallback 到 CPU。"""
    if device == "cpu":
        ptr, holder = _alloc_aligned_buffer(nbytes)
        return _TestBuffer(ptr=ptr, nbytes=nbytes, device="cpu", holder=holder)

    # CUDA path
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"--device={device} requested but torch.cuda.is_available()=False; "
            f"check CUDA driver / nvidia-smi / LD_LIBRARY_PATH"
        )
    if ":" in device:
        torch_device = torch.device(device)
    else:
        torch_device = torch.device("cuda:0")
    # uint8 tensor 的 nbytes 直接等于元素数；data_ptr() 是 device pointer
    holder = torch.empty(nbytes, dtype=torch.uint8, device=torch_device)
    ptr = holder.data_ptr()
    log.info(
        f"[alloc] CUDA buffer device={torch_device} ptr={hex(ptr)} "
        f"nbytes={nbytes} (element_size=1, contiguous={holder.is_contiguous()})"
    )
    return _TestBuffer(ptr=ptr, nbytes=nbytes, device=str(torch_device), holder=holder)


def _dump_relevant_env(log: logging.Logger) -> None:
    """打印出与 mooncake 相关的所有环境变量，避免漏看 env 配置。"""
    keys = [
        "MC_GID_INDEX",
        "MC_IB_PORT",
        "MC_LOG_LEVEL",
        "MC_LOG_DIR",
        "MC_HANDSHAKE_PORT",
        "MC_TRANSFER_TIMEOUT",
        "MC_DISABLE_METACACHE",
        "MC_CUSTOM_TOPO_JSON",
        "MC_LEGACY_RPC_PORT_BINDING",
    ]
    seen = {k: os.environ.get(k) for k in keys}
    log.info(f"[env] mooncake-related env: {seen}")


def _build_te(
    hostname: str,
    ib_device: Optional[str],
    log: logging.Logger,
):
    """实例化 TransferEngine。失败抛 RuntimeError。"""
    from omni_flow.data_flow.transfer_engine import TransferEngine

    log.info(
        f"creating TransferEngine: hostname={hostname} "
        f"ib_device={ib_device or '<auto>'}"
    )
    te = TransferEngine(
        hostname=hostname,
        ib_device=ib_device or None,
    )
    log.info(
        f"TE ready, session_id={te.get_session_id()} "
        f"rpc_port={te.engine.get_rpc_port()}"
    )
    return te


# --------------------------- TCP 控制通道 ---------------------------
# 用一条 TCP 把 server 的 (session_id, buffer_ptr, length) 同步给 client。


def _ctrl_send(sock: socket.socket, payload: dict) -> None:
    data = json.dumps(payload).encode("utf-8")
    sock.sendall(struct.pack(">I", len(data)) + data)


def _ctrl_recv(sock: socket.socket) -> dict:
    head = b""
    while len(head) < 4:
        chunk = sock.recv(4 - len(head))
        if not chunk:
            raise EOFError("ctrl socket closed before length prefix")
        head += chunk
    (size,) = struct.unpack(">I", head)
    body = b""
    while len(body) < size:
        chunk = sock.recv(size - len(body))
        if not chunk:
            raise EOFError("ctrl socket closed mid-body")
        body += chunk
    return json.loads(body.decode("utf-8"))


# --------------------------- server 模式 ---------------------------


def run_server(args: argparse.Namespace, log: logging.Logger) -> int:
    _dump_relevant_env(log)
    nbytes = args.buffer_mb * 1024 * 1024
    log.info(
        f"[server] allocating local buffer: {nbytes} bytes "
        f"({args.buffer_mb} MiB) on device={args.device}"
    )
    try:
        buf = _alloc_test_buffer(nbytes, args.device, log)
    except Exception as e:
        log.error(f"[server] buffer alloc failed: {e}")
        traceback.print_exc()
        return 1
    buf.fill(MAGIC_BYTE)
    log.info(
        f"[server] buffer @ {hex(buf.ptr)} device={buf.device} "
        f"filled with 0x{MAGIC_BYTE:02x}"
    )
    ptr = buf.ptr  # alias for legacy variable

    try:
        te = _build_te(args.bind_host, args.ib_device, log)
    except Exception as e:
        log.error(f"[server] TE init failed: {e}")
        traceback.print_exc()
        return 1

    if args.no_register:
        log.info(f"[server] --no-register set, skipping te.register")
    else:
        try:
            te.register(ptr, nbytes)
        except Exception as e:
            log.error(f"[server] te.register failed: {e}")
            traceback.print_exc()
            return 1
        log.info(f"[server] te.register ok (ptr={hex(ptr)}, len={nbytes})")

    # 起 TCP 控制端口
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        srv.bind((args.bind_host, args.ctrl_port))
    except OSError as e:
        log.error(f"[server] cannot bind {args.bind_host}:{args.ctrl_port}: {e}")
        return 1
    srv.listen(1)
    log.info(
        f"[server] listening on {args.bind_host}:{args.ctrl_port}, "
        f"waiting for client to connect (timeout {args.timeout}s)…"
    )
    srv.settimeout(args.timeout)

    try:
        conn, peer = srv.accept()
    except socket.timeout:
        log.error(f"[server] no client in {args.timeout}s")
        return 1
    log.info(f"[server] client connected from {peer}")

    try:
        # 1. 给 client 发送传输元数据
        meta = {
            "session_id": te.get_session_id(),
            "buffer_addr": ptr,
            "length": nbytes,
            "magic_byte": MAGIC_BYTE,
            "device": buf.device,
        }
        log.info(f"[server] sending meta: {meta}")
        _ctrl_send(conn, meta)

        # 2. 等 client 跑完
        result = _ctrl_recv(conn)
        log.info(f"[server] client reported: {result}")
    finally:
        conn.close()
        srv.close()

    if result.get("status") == "ok":
        log.info("[server] PASS — client校验通过，RDMA 通了 ✓")
        return 0
    log.error(f"[server] FAIL — client 报告 {result}")
    return 2 if result.get("stage") == "transfer" else 3


# --------------------------- client 模式 ---------------------------


def _connect_with_retry(host: str, port: int, timeout: float, log: logging.Logger) -> socket.socket:
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            sock = socket.create_connection((host, port), timeout=5.0)
            return sock
        except OSError as e:
            last_err = e
            time.sleep(0.5)
    raise OSError(f"unable to connect {host}:{port} within {timeout}s: {last_err}")


def run_client(args: argparse.Namespace, log: logging.Logger) -> int:
    _dump_relevant_env(log)
    nbytes = args.buffer_mb * 1024 * 1024
    log.info(
        f"[client] allocating local buffer: {nbytes} bytes "
        f"({args.buffer_mb} MiB) on device={args.device}"
    )
    try:
        buf = _alloc_test_buffer(nbytes, args.device, log)
    except Exception as e:
        log.error(f"[client] buffer alloc failed: {e}")
        traceback.print_exc()
        return 1
    buf.fill(0x00)
    log.info(f"[client] buffer @ {hex(buf.ptr)} device={buf.device} filled with 0x00")
    ptr = buf.ptr  # alias for legacy variable

    try:
        te = _build_te(args.bind_host, args.ib_device, log)
    except Exception as e:
        log.error(f"[client] TE init failed: {e}")
        traceback.print_exc()
        return 1

    if args.no_register:
        log.info(f"[client] --no-register set, skipping te.register")
    else:
        try:
            te.register(ptr, nbytes)
        except Exception as e:
            log.error(f"[client] te.register failed: {e}")
            traceback.print_exc()
            return 1
        log.info(f"[client] te.register ok (ptr={hex(ptr)}, len={nbytes})")

    log.info(f"[client] connecting to {args.server_host}:{args.ctrl_port} (timeout {args.timeout}s)…")
    try:
        sock = _connect_with_retry(args.server_host, args.ctrl_port, args.timeout, log)
    except OSError as e:
        log.error(f"[client] {e}")
        return 1
    log.info(f"[client] ctrl connected")

    try:
        meta = _ctrl_recv(sock)
        log.info(f"[client] got meta from server: {meta}")
        peer_session = meta["session_id"]
        peer_addr = meta["buffer_addr"]
        peer_len = meta["length"]
        magic = meta.get("magic_byte", MAGIC_BYTE)
        peer_device = meta.get("device", "<unknown>")
        log.info(
            f"[client] peer device={peer_device} (local device={buf.device}); "
            f"if they differ this still tests cross-device RDMA"
        )
        if peer_len != nbytes:
            log.warning(
                f"[client] server buffer length {peer_len} != client {nbytes}; "
                f"using min({peer_len}, {nbytes})"
            )

        transfer_len = min(peer_len, nbytes)

        # 真正的 RDMA read
        log.info(
            f"[client] starting batch_transfer_sync_read: "
            f"session={peer_session} src={hex(peer_addr)} dst={hex(ptr)} len={transfer_len}"
        )
        t0 = time.time()
        try:
            te.batch_transfer_sync_read(
                session_id=peer_session,
                target_addr_list=[ptr],
                source_addr_list=[peer_addr],
                item_len_list=[transfer_len],
            )
            elapsed = time.time() - t0
            log.info(f"[client] batch_transfer_sync_read returned in {elapsed*1000:.1f} ms")
        except Exception as e:
            elapsed = time.time() - t0
            log.error(f"[client] batch_transfer_sync_read raised after {elapsed*1000:.1f} ms: {e}")
            traceback.print_exc()
            _ctrl_send(sock, {"status": "fail", "stage": "transfer", "error": repr(e)})
            return 2

        # 校验数据：先抽几个点打印（便于人眼判断），再做整 buffer 全字节扫描
        sample_offsets = [0, 1, 1024, transfer_len // 2, transfer_len - 2, transfer_len - 1]
        sample = {i: hex(buf.read_byte(i)) for i in sample_offsets if 0 <= i < transfer_len}
        log.info(f"[client] sample bytes after transfer: {sample}")

        first_bad = buf.find_first_byte_not_equal(magic)
        # 若 buffer 比 transfer_len 大（peer_len < nbytes），只校验已传输区间
        if first_bad is not None and first_bad >= transfer_len:
            first_bad = None

        if first_bad is None:
            log.info(f"[client] PASS — all {transfer_len} bytes == 0x{magic:02x} on {buf.device} ✓")
            _ctrl_send(sock, {"status": "ok", "bytes": transfer_len})
            return 0

        actual = buf.read_byte(first_bad)
        log.error(
            f"[client] FAIL — buffer mismatch at offset {first_bad}: "
            f"expected 0x{magic:02x}, got 0x{actual:02x} (device={buf.device})"
        )
        _ctrl_send(
            sock,
            {
                "status": "fail",
                "stage": "verify",
                "first_mismatch_offset": first_bad,
                "expected": magic,
                "actual": actual,
            },
        )
        return 3
    finally:
        sock.close()


# --------------------------- loopback 模式 ---------------------------


def run_loopback(args: argparse.Namespace, log: logging.Logger) -> int:
    """同进程起两个 TransferEngine 自联通：彻底排除跨机/防火墙/fabric 因素。

    如果 loopback 也失败，说明 transport 本身有问题（mooncake 配置 / 协议名 / so 版本）；
    如果 loopback 成功但跨机失败，问题在跨机网络/防火墙/对端 mooncake 版本不一致。
    """
    _dump_relevant_env(log)
    nbytes = args.buffer_mb * 1024 * 1024
    log.info(f"[loopback] buffer={args.buffer_mb} MiB device={args.device}")

    try:
        src_buf = _alloc_test_buffer(nbytes, args.device, log)
        dst_buf = _alloc_test_buffer(nbytes, args.device, log)
    except Exception as e:
        log.error(f"[loopback] buffer alloc failed: {e}")
        traceback.print_exc()
        return 1
    src_buf.fill(MAGIC_BYTE)
    dst_buf.fill(0x00)
    src_ptr, dst_ptr = src_buf.ptr, dst_buf.ptr
    log.info(
        f"[loopback] src buffer={hex(src_ptr)} (filled 0x{MAGIC_BYTE:02x}, device={src_buf.device}), "
        f"dst buffer={hex(dst_ptr)} (zero, device={dst_buf.device})"
    )

    # 起两个独立 TE。两端用同一 hostname + 不同 rpc port —— mooncake 是 P2PHANDSHAKE
    # 模式，每个 TE 在 hostname:rpc_port 唯一标识，session_id 也由这两者拼成。
    log.info(f"[loopback] building server TE on {args.bind_host}…")
    try:
        te_srv = _build_te(args.bind_host, args.ib_device, log)
    except Exception as e:
        log.error(f"[loopback] server TE init failed: {e}")
        traceback.print_exc()
        return 1

    log.info(f"[loopback] building client TE on {args.bind_host}…")
    try:
        te_cli = _build_te(args.bind_host, args.ib_device, log)
    except Exception as e:
        log.error(f"[loopback] client TE init failed: {e}")
        traceback.print_exc()
        return 1

    if te_srv.get_session_id() == te_cli.get_session_id():
        log.error(
            f"[loopback] both TE got SAME session_id={te_srv.get_session_id()} —— "
            f"mooncake 没分配出独立 rpc port，无法 loopback；试着设 MC_HANDSHAKE_PORT "
            f"或换不同 bind-host 再跑"
        )
        return 1

    if not args.no_register:
        try:
            te_srv.register(src_ptr, nbytes)
            te_cli.register(dst_ptr, nbytes)
            log.info(f"[loopback] both sides registered ok")
        except Exception as e:
            log.error(f"[loopback] register failed: {e}")
            traceback.print_exc()
            return 1
    else:
        log.info(f"[loopback] --no-register set, skipping te.register on both sides")

    # client 从 server 拉数据
    log.info(
        f"[loopback] client→server batch_transfer_sync_read: "
        f"src_session={te_srv.get_session_id()} src_addr={hex(src_ptr)} "
        f"dst_addr={hex(dst_ptr)} len={nbytes}"
    )
    t0 = time.time()
    try:
        te_cli.batch_transfer_sync_read(
            session_id=te_srv.get_session_id(),
            target_addr_list=[dst_ptr],
            source_addr_list=[src_ptr],
            item_len_list=[nbytes],
        )
        elapsed = time.time() - t0
        log.info(f"[loopback] sync_read returned in {elapsed*1000:.1f} ms")
    except Exception as e:
        elapsed = time.time() - t0
        log.error(f"[loopback] sync_read raised after {elapsed*1000:.1f} ms: {e}")
        traceback.print_exc()
        return 2

    # 校验
    sample_offsets = [0, 1, 1024, nbytes // 2, nbytes - 2, nbytes - 1]
    sample = {i: hex(dst_buf.read_byte(i)) for i in sample_offsets if 0 <= i < nbytes}
    log.info(f"[loopback] sample dst bytes after transfer: {sample}")

    first_bad = dst_buf.find_first_byte_not_equal(MAGIC_BYTE)
    if first_bad is None:
        log.info(f"[loopback] PASS — RDMA 自联通 OK on device={dst_buf.device} ✓")
        return 0
    log.error(
        f"[loopback] FAIL — buffer mismatch at offset {first_bad}: "
        f"expected 0x{MAGIC_BYTE:02x}, got 0x{dst_buf.read_byte(first_bad):02x} "
        f"(device={dst_buf.device})"
    )
    return 3


# --------------------------- entry ---------------------------


def main() -> int:
    log = _setup_logging()
    parser = argparse.ArgumentParser(
        description="standalone RDMA loopback test for omni_flow.data_flow.transfer_engine"
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    # 公共参数
    def _common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--bind-host",
            required=True,
            help="本机对外可达的 IP，会作为 TransferEngine.hostname 传给 mooncake；"
            "和生产 MM 用的 self.ip 取法保持一致（本机网卡的实际 IP）",
        )
        p.add_argument(
            "--ctrl-port",
            type=int,
            default=18888,
            help="server 监听 / client 连接的 TCP 控制端口（不是 RDMA 端口）",
        )
        p.add_argument(
            "--ib-device",
            default=None,
            help="可选：强制指定 InfiniBand 设备名，例如 mlx5_8。"
            "不传时 mooncake 自动选（生产 MM 默认行为）。"
            "出现 'Failed to modify QP to RTR' 时把两端都改成相同的设备名再跑，"
            "能验证是否是网卡对错的问题",
        )
        p.add_argument(
            "--buffer-mb",
            type=int,
            default=DEFAULT_BUFFER_MB,
            help="测试 buffer 大小（MB）",
        )
        p.add_argument(
            "--timeout",
            type=float,
            default=120.0,
            help="控制端口握手超时（秒）",
        )
        p.add_argument(
            "--no-register",
            action="store_true",
            help="跳过 te.register —— RDMA 后端必须 register，开此开关传输大概率会失败，"
            "但能区分报错是出在 register 阶段还是 transfer 阶段。",
        )
        p.add_argument(
            "--device",
            default="cpu",
            help="测试 buffer 设备：cpu / cuda / cuda:0 / cuda:1...。生产 MM 的 "
            "kv_cache 在 cuda:0，跨机 RDMA 必须能搬 GPU 显存才能用。CPU 通常先通；"
            "CPU OK 而 cuda 不通通常是 GPUDirect RDMA / nv_peer_mem / mlx_compat "
            "驱动没装好。两端 --device 可以不同（测试 GPU↔CPU 跨设备 RDMA）。",
        )

    p_srv = sub.add_parser("server", help="server 模式：分配 buffer + 写魔数 + 等 client 拉")
    _common(p_srv)

    p_cli = sub.add_parser("client", help="client 模式：连 server，发 batch_transfer_sync_read")
    p_cli.add_argument(
        "--server-host",
        required=True,
        help="server 端的 bind-host —— 和 server 进程那边 --bind-host 完全一致",
    )
    _common(p_cli)

    p_loop = sub.add_parser(
        "loopback",
        help="单进程 loopback：在同进程起两个 TE 实例自连自传，验证 transport 本身可用",
    )
    _common(p_loop)
    p_loop.add_argument(
        "--server-rpc-port",
        type=int,
        default=0,
        help="server TE rpc port，0 表示让 mooncake 自选（默认）",
    )

    args = parser.parse_args()

    if args.mode == "server":
        return run_server(args, log)
    if args.mode == "client":
        return run_client(args, log)
    if args.mode == "loopback":
        return run_loopback(args, log)
    parser.error(f"unknown mode {args.mode!r}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
