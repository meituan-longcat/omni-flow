"""Async kernel-pipe log relay for regular-file stdout/stderr redirections.

When a launcher process (``serve --no-daemon``, daemon, or ``NodeAgent``)
writes stdout/stderr to a regular file — especially on network or FUSE
filesystems such as BeeGFS/NFS/3FS — inheriting that file descriptor directly
into multiple role/worker/MM subprocesses serializes every unbuffered write
behind synchronous filesystem locks/RPCs, stalling GPU schedulers and event
loops by milliseconds per log line.

``AsyncLogRelay`` replaces regular-file stdio descriptors (fd 1/2) with an
enlarged kernel pipe inherited by all child processes and drains that pipe in
coalesced batches from a single background thread back to the original file
descriptor(s). TTYs and existing pipes are left untouched.
"""

from __future__ import annotations

import errno
import fcntl
import os
import select
import stat
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple
from omni_flow.deploy.launch.defaults import (
    LINUX_F_SETPIPE_SZ as _LINUX_F_SETPIPE_SZ,
    LOG_RELAY_BATCH_BYTES as _DEFAULT_BATCH_BYTES,
    LOG_RELAY_FLUSH_INTERVAL_S as _DEFAULT_FLUSH_INTERVAL_S,
    LOG_RELAY_PIPE_BYTES as _DEFAULT_PIPE_BYTES,
    LOG_RELAY_READ_CHUNK_BYTES as _READ_CHUNK_BYTES,
)


def _write_all(fd: int, data: bytes | bytearray | memoryview) -> None:
    view = memoryview(data)
    offset = 0
    total = len(view)
    while offset < total:
        try:
            written = os.write(fd, view[offset:])
        except InterruptedError:
            continue
        if written <= 0:
            break
        offset += written


def _set_pipe_capacity(fd: int, target_bytes: int) -> None:
    if sys.platform != "linux":
        return
    for candidate in (target_bytes, 256 * 1024):
        if candidate <= 0:
            continue
        try:
            fcntl.fcntl(fd, _LINUX_F_SETPIPE_SZ, candidate)
            return
        except OSError:
            continue


def _is_regular_file_fd(fd: int) -> Optional[Tuple[int, int]]:
    try:
        info = os.fstat(fd)
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return (info.st_dev, info.st_ino)


class _PipeChannel:
    """Drains one kernel pipe into one saved regular-file descriptor."""

    def __init__(
        self,
        *,
        target_fds: List[int],
        saved_fd: int,
        pipe_bytes: int,
        batch_bytes: int,
        flush_interval_s: float,
    ) -> None:
        self.target_fds = list(target_fds)
        self.saved_fd = saved_fd
        self.batch_bytes = max(4096, int(batch_bytes))
        self.flush_interval_s = max(0.005, float(flush_interval_s))
        self.read_fd, write_fd = os.pipe()
        os.set_inheritable(self.read_fd, False)
        os.set_inheritable(self.saved_fd, False)
        _set_pipe_capacity(write_fd, pipe_bytes)
        try:
            for target_fd in self.target_fds:
                os.dup2(write_fd, target_fd, inheritable=True)
        finally:
            os.close(write_fd)
        self._stop = threading.Event()
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            name=f"omni-log-relay-fd{self.target_fds[0]}",
            daemon=True,
        )
        self._thread.start()

    def _flush(self, buf: bytearray) -> None:
        if not buf:
            return
        try:
            _write_all(self.saved_fd, buf)
        except OSError:
            pass
        buf.clear()

    def _run(self) -> None:
        buf = bytearray()
        last_flush = time.monotonic()
        try:
            while True:
                if self._stop.is_set():
                    self._drain_nonblocking(buf)
                    self._flush(buf)
                    break
                timeout = self.flush_interval_s if buf else 0.25
                try:
                    readable, _, _ = select.select([self.read_fd], [], [], timeout)
                except InterruptedError:
                    continue
                except (OSError, ValueError):
                    break
                if readable:
                    try:
                        chunk = os.read(self.read_fd, _READ_CHUNK_BYTES)
                    except InterruptedError:
                        continue
                    except OSError as exc:
                        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                            continue
                        break
                    if not chunk:
                        self._flush(buf)
                        break
                    buf.extend(chunk)
                    now = time.monotonic()
                    if len(buf) >= self.batch_bytes or (now - last_flush) >= self.flush_interval_s:
                        self._flush(buf)
                        last_flush = now
                else:
                    if buf:
                        self._flush(buf)
                        last_flush = time.monotonic()
                    if self._stop.is_set():
                        self._drain_nonblocking(buf)
                        self._flush(buf)
                        break
        finally:
            self._flush(buf)
            try:
                os.close(self.read_fd)
            except OSError:
                pass

    def _drain_nonblocking(self, buf: bytearray) -> None:
        try:
            flags = fcntl.fcntl(self.read_fd, fcntl.F_GETFL)
            fcntl.fcntl(self.read_fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
        except OSError:
            return
        while True:
            try:
                chunk = os.read(self.read_fd, _READ_CHUNK_BYTES)
            except InterruptedError:
                continue
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                break
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) >= self.batch_bytes:
                self._flush(buf)

    def close(self, timeout: float = 2.0) -> None:
        if self._closed:
            return
        self._closed = True
        for stream in (sys.stdout, sys.stderr):
            try:
                if stream is not None:
                    stream.flush()
            except Exception:
                pass
        # Restore original descriptors so this process drops its write end of
        # the pipe. When all child processes have exited, the reader sees EOF.
        for target_fd in self.target_fds:
            try:
                os.dup2(self.saved_fd, target_fd, inheritable=True)
            except OSError:
                pass
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            self._stop.set()
            self._thread.join(timeout=max(0.5, timeout))
        if not self._thread.is_alive():
            try:
                os.close(self.saved_fd)
            except OSError:
                pass


class AsyncLogRelay:
    """Context manager installing kernel-pipe relays on regular-file stdio FDs."""

    def __init__(
        self,
        *,
        fds: Tuple[int, ...] = (1, 2),
        pipe_bytes: int = _DEFAULT_PIPE_BYTES,
        batch_bytes: int = _DEFAULT_BATCH_BYTES,
        flush_interval_s: float = _DEFAULT_FLUSH_INTERVAL_S,
    ) -> None:
        self._fds = fds
        self._pipe_bytes = pipe_bytes
        self._batch_bytes = batch_bytes
        self._flush_interval_s = flush_interval_s
        self._channels: List[_PipeChannel] = []

    def start(self) -> "AsyncLogRelay":
        if self._channels:
            return self
        if os.environ.get("OMNI_FLOW_DISABLE_ASYNC_LOG_RELAY", "").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            return self
        grouped: Dict[Tuple[int, int], List[int]] = {}
        for fd in self._fds:
            identity = _is_regular_file_fd(fd)
            if identity is not None:
                grouped.setdefault(identity, []).append(fd)
        for target_fds in grouped.values():
            try:
                saved_fd = os.dup(target_fds[0])
            except OSError:
                continue
            try:
                channel = _PipeChannel(
                    target_fds=target_fds,
                    saved_fd=saved_fd,
                    pipe_bytes=self._pipe_bytes,
                    batch_bytes=self._batch_bytes,
                    flush_interval_s=self._flush_interval_s,
                )
            except OSError:
                try:
                    os.close(saved_fd)
                except OSError:
                    pass
                continue
            self._channels.append(channel)
        return self

    @property
    def active(self) -> bool:
        return bool(self._channels)

    def close(self, timeout: float = 2.0) -> None:
        channels = list(self._channels)
        self._channels.clear()
        for channel in channels:
            channel.close(timeout=timeout)

    def __enter__(self) -> "AsyncLogRelay":
        return self.start()

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()
