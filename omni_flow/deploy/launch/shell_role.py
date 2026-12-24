"""ShellRoleActor —— 以子进程方式启动 shell / python 脚本的 Ray Actor 壳。

当 ``resource.yaml`` 里某 role 的 ``role_class`` 指向一个脚本文件
（以 ``.sh`` / ``.py`` 结尾）时，框架不再用 ``RayWorkerGroup`` 把
``role_class`` 反射成 Python 类实例化，而是用 ``ShellRoleActor`` 在
目标 PG bundle 上以 ``subprocess.Popen`` 启动该脚本。

ShellRoleActor 本身只是一个「进程保姆」：
  - 按 ``.sh`` → ``bash <script>``、``.py`` → ``python <script>`` 启动子进程
  - 把框架注入的环境变量（graph_path / redis / MM 发现 / 分布式参数 /
    CUDA_VISIBLE_DEVICES 等）透传给子进程
  - 后台线程监控子进程，进程退出时打 error 日志
  - ``is_alive()`` 同时校验 Ray Actor 自身与子进程存活

真正的 RoleImpl 逻辑在子进程内自行实现（例如 tritonserver 的 python
backend ``model.py`` 派生 RoleImpl，在 ``initialize`` 里读环境变量
实例化自己并 ``start()``，``execute`` 时直接 ``graph_call``）。
"""

import os
from functools import partial
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

from omni_flow.control_flow import native
from omni_flow.utils import logging
from omni_flow.utils.cpu_affinity import parse_cpu_list

logger = logging.getLogger('omni_flow.launch.shell_role')


def _is_ready_status_response(resp: object) -> bool:
    """Interpret RoleImpl status replies across protocol generations."""
    if not isinstance(resp, dict):
        return False
    if resp.get("healthy") is False or resp.get("alive") is False:
        return False
    status = resp.get("status")
    if isinstance(status, str):
        return status.lower() == "ready"
    # Compatibility with external/older shell roles that returned a boolean.
    return resp.get("ready") is True


def _is_healthy_status_response(resp: object) -> Optional[bool]:
    """Return explicit False if ``/_role_status_`` reports unhealthy, True if healthy, None if inconclusive."""
    if not isinstance(resp, dict):
        return None
    if resp.get("healthy") is False or resp.get("alive") is False:
        return False
    if resp.get("healthy") is True or resp.get("alive") is True:
        return True
    status = resp.get("status")
    if isinstance(status, str) and status.lower() in {"failed", "stopped", "unhealthy"}:
        return False
    return True


def _child_preexec(affinity=None) -> None:
    """在子进程 fork 后、exec 前执行：让子进程随 ShellRoleActor 进程一起死。

    Ray 用 ``ray.kill`` 终止 ShellRoleActor 时只杀 actor 进程本身，Popen
    拉起的脚本子进程（如 tritonserver）会被 init 收养并继续持有 GPU 显存。
    通过 Linux ``PR_SET_PDEATHSIG`` 设置父死信号（SIGKILL），保证 actor 崩溃 /
    被 kill 时内核立即回收子进程，避免重启时显存泄漏 / 端口占用。
    仅 Linux 有效；其他平台静默跳过。
    """
    try:
        import ctypes
        import signal

        PR_SET_PDEATHSIG = 1
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
    except Exception:
        pass
    if affinity is not None:
        os.sched_setaffinity(0, affinity)
        if set(os.sched_getaffinity(0)) != affinity:
            raise RuntimeError("shell role CPU affinity was clamped")


class ShellRoleActor:
    """脚本启动型 role 的 Ray Actor 保姆。

    在 ``PlacementGroupSchedulingStrategy`` 指定的 bundle 上调度，
    ``__init__`` 即 Popen 启动脚本，子进程随 actor 存活。
    """

    def __init__(
        self,
        role_name: str,
        script_path: str,
        env_vars: Dict[str, str],
        cwd: Optional[str] = None,
        name: Optional[str] = None,
    ) -> None:
        native()
        self.role_name = role_name
        self.script_path = script_path
        self.env_vars = dict(env_vars or {})
        self.cwd = cwd or os.getcwd()
        self._actor_name = name or f"shell_role_{role_name}"
        self._proc: Optional[subprocess.Popen] = None
        self._monitor_thread: Optional[threading.Thread] = None
        self._exit_code: Optional[int] = None
        self._started = False

        # ── ZMQ /status 判活相关 ────────────────────────────────────────
        # 冷启动宽限期：进程活着但 RoleImpl 还没 start() 完成时（如 tritonserver
        # 加载模型 / RoleImpl 建 ServiceRegistry），只要子进程存活就判 alive；
        # 超过宽限期仍无法从 ZMQ /status 读到 ready，才判死触发重启。
        self._ready_grace_sec = float(
            self.env_vars.get("OMNI_FLOW_SHELL_READY_GRACE_SEC", "300")
        )
        self._proc_start_ts = time.time()
        # 一旦经 ZMQ /status 观测到 ready，就缓存下来，之后只依赖进程存活快判。
        self._observed_ready = False
        self._consecutive_probe_timeouts = 0
        self._cached_role_addr = None
        # 从注入 env 取 redis 参数与角色名，供 is_alive 查服务发现拿子进程 ip:port。
        self._redis_host = self.env_vars.get("OMNI_FLOW_REDIS_HOST", "127.0.0.1")
        self._redis_port = int(self.env_vars.get("OMNI_FLOW_REDIS_PORT", "6379"))
        self._redis_db = int(self.env_vars.get("OMNI_FLOW_REDIS_DB", "0"))
        self._redis_password = self.env_vars.get("OMNI_FLOW_REDIS_PASSWORD") or None

        # 解析启动命令：.sh → bash；.py → 当前解释器
        lower = script_path.lower()
        if lower.endswith(".sh"):
            cmd = ["bash", script_path]
        elif lower.endswith(".py"):
            cmd = [sys.executable, script_path]
        else:
            # 兜底：交给 bash 执行（带 +x 语义），保持向前兼容
            cmd = ["bash", script_path]

        # 合并环境变量：继承 actor 进程环境 + 框架注入 env_vars
        env = os.environ.copy()
        for ssh_key in ("SSH_CLIENT", "SSH2_CLIENT"):
            env.pop(ssh_key, None)
        env.update(self.env_vars)
        for ssh_key in ("SSH_CLIENT", "SSH2_CLIENT"):
            env.pop(ssh_key, None)
        affinity_spec = env.get("OMNI_FLOW_CPU_AFFINITY", "").strip()
        affinity = parse_cpu_list(affinity_spec) if affinity_spec else None

        # 日志文件：与 Python role 一致；显式目录优先，未配置时保持旧路径。
        log_dir = env.get("OMNI_FLOW_LOG_DIR") or (
            f"/tmp/omni-flow/user-{os.getuid()}/roles"
        )
        os.makedirs(log_dir, exist_ok=True)
        log_file = self.env_vars.get(
            "OMNI_FLOW_LOG_FILE", f"{log_dir}/{self._actor_name}.log"
        )
        self._log_file = log_file
        self._log_fp = open(log_file, "w")

        logger.info(
            f"[ShellRoleActor {role_name}] starting script: {' '.join(cmd)} "
            f"cwd={self.cwd} log={log_file}"
        )
        # Linux PR_SET_PDEATHSIG triggers when the spawning thread (not just
        # process) exits. Spawn Popen inside the long-lived monitor thread so
        # short-lived ThreadPoolExecutor launch workers exiting do not SIGKILL
        # the child while keeping parent-process death cleanup intact.
        spawn_done = threading.Event()
        spawn_error: list[BaseException] = []

        def _spawn_and_monitor() -> None:
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=self._log_fp,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=self.cwd,
                    preexec_fn=partial(_child_preexec, affinity),
                )
                self._proc = proc
                self._started = True
            except BaseException as exc:
                spawn_error.append(exc)
                return
            finally:
                spawn_done.set()
            self._monitor()

        self._monitor_thread = threading.Thread(
            target=_spawn_and_monitor, name=f"shell-role-{role_name}", daemon=True,
        )
        self._monitor_thread.start()
        spawn_done.wait()
        if spawn_error:
            self._log_fp.close()
            err = spawn_error[0]
            raise RuntimeError(
                f"[ShellRoleActor {role_name}] failed to start script "
                f"'{script_path}': {err}"
            ) from err

        logger.info(
            f"[ShellRoleActor {role_name}] script started pid={self._proc.pid}"
        )

    def _monitor(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            ret = proc.wait()
        except Exception:
            ret = -1
        self._exit_code = ret
        logger.error(
            f"[ShellRoleActor {self.role_name}] script exited code={ret} "
            f"pid={proc.pid}"
        )

    def is_alive(self) -> bool:
        """Ray Actor 健康检查：进程存活 且（宽限期后）RoleImpl 已 ready 才算存活。

        判活分两段：
          1. **进程死** → 直接 False（``_exit_code`` 非 None / ``poll()`` 非 None），
             触发框架 GroupRestartMonitor 的整组角色重启。快路径，无网络开销。
          2. **进程活** → 尝试通过 ZMQ ``/status`` 问子进程内 RoleImpl 的真实状态：
             - 已观测到 ready（缓存）→ 直接 True；
             - 查到 ready → 缓存并 True；
             - 查不到 / 未 ready：**冷启动宽限期内**（进程刚拉起、模型还在加载）
               返回 True 容忍；超过宽限期仍非 ready → False（判定卡死，触发重启）。
          ZMQ / 服务发现查询任何异常都吞掉，按「进程存活即容忍（宽限内）」降级，
          避免网络抖动误杀正常角色。
        """
        # ── 进程死：快路径 ──
        if not self._started:
            return False
        if self._exit_code is not None:
            return False
        if self._proc is None:
            return False
        if self._proc.poll() is not None:
            return False

        # ── 进程活：ZMQ /status 判 ready ──
        if self._observed_ready:
            healthy = self._query_role_healthy()
            if healthy is False:
                logger.error(
                    f"[ShellRoleActor {self.role_name}] is_alive=False: RoleImpl reported unhealthy on /status"
                )
                return False
            if healthy is True:
                self._consecutive_probe_timeouts = 0
                return True
            timeouts = int(getattr(self, "_consecutive_probe_timeouts", 0)) + 1
            self._consecutive_probe_timeouts = timeouts
            max_timeouts = int(getattr(self, "_max_consecutive_probe_timeouts", 3))
            if timeouts >= max_timeouts:
                logger.error(
                    f"[ShellRoleActor {self.role_name}] is_alive=False: RoleImpl /status probe "
                    f"failed/timed out {timeouts} consecutive times"
                )
                return False
            return True
        ready = self._query_role_ready()
        if ready:
            self._observed_ready = True
            return True
        # 未 ready：宽限期内容忍（仍在 starting），超期判死。
        if time.time() - self._proc_start_ts <= self._ready_grace_sec:
            return True
        logger.error(
            f"[ShellRoleActor {self.role_name}] is_alive=False: RoleImpl not ready "
            f"within grace {self._ready_grace_sec}s (process alive but /status not ready)"
        )
        return False

    def _query_role_ready(self) -> bool:
        """经服务发现拿子进程 RoleImpl 的 ip:port，再用裸 pyzmq DEALER 问 /status。

        正式协议以 ``status == "ready"`` 表示就绪，同时兼容旧式
        ``ready == True`` 回包。任何一步失败都返回 False（由调用方结合
        宽限期决定是否容忍），本函数不抛异常。
        """
        try:
            addr = self._resolve_role_address()
            if addr is None:
                return False
            ip, port = addr
            resp = self._zmq_status_request(ip, port, timeout=3.0)
            return _is_ready_status_response(resp)
        except Exception as e:
            logger.debug(
                f"[ShellRoleActor {self.role_name}] _query_role_ready error: {e}"
            )
            return False

    def _query_role_healthy(self) -> Optional[bool]:
        """Post-ready lightweight health probe via ZMQ ``/_role_status_``."""
        try:
            addr = getattr(self, "_cached_role_addr", None)
            if addr is None:
                addr = self._resolve_role_address()
                if addr is not None:
                    self._cached_role_addr = addr
            if addr is None:
                return None
            ip, port = addr
            resp = self._zmq_status_request(ip, port, timeout=3.0)
            result = _is_healthy_status_response(resp)
            if result is None:
                self._cached_role_addr = None
            return result
        except Exception as e:
            self._cached_role_addr = None
            logger.debug(
                f"[ShellRoleActor {self.role_name}] _query_role_healthy error: {e}"
            )
            return None

    def _resolve_role_address(self):
        """从 Redis 服务发现查本角色任一存活实例的 (ip, port)。查不到返回 None。"""
        from omni_flow.control_flow._native import NativeServiceRegistry as ServiceRegistry

        raw_sv = str(self.env_vars.get("OMNI_FLOW_SERVICE_VERSION") or "").strip()
        service_version = int(raw_sv) if raw_sv.isdigit() and int(raw_sv) >= 1 else None
        cluster_id = (
            self.env_vars.get("OMNI_FLOW_CLUSTER_ID")
            or self.env_vars.get("OMNI_DEPLOYMENT_ID")
            or None
        )
        reg = ServiceRegistry.connect(
            role_name=self.role_name,
            ip=ServiceRegistry.deployment_member_ip() or "0.0.0.0",
            port=0,
            dp_size=0,
            redis_host=self._redis_host,
            redis_port=self._redis_port,
            redis_db=self._redis_db,
            redis_password=self._redis_password,
            redis_connection=self.env_vars.get("OMNI_FLOW_REDIS_CONNECTION"),
            query_interval=-1,   # 直接读 Redis，不起后台缓存线程
            service_version=service_version,
            cluster_id=cluster_id,
        )
        try:
            metas = None
            get_all = getattr(reg, "get_all_role_metas", None) or getattr(reg, "get_role_metas", None)
            if callable(get_all):
                try:
                    metas = get_all(self.role_name)
                except Exception:
                    metas = None
            meta = None
            preferred_ip = self.env_vars.get("OMNI_FLOW_MASTER_ADDR")
            if metas:
                candidates = list(metas.values()) if isinstance(metas, dict) else list(metas)
                if preferred_ip:
                    for item in candidates:
                        if getattr(item, "ip", None) == preferred_ip and getattr(item, "port", None):
                            meta = item
                            break
                if meta is None and candidates:
                    meta = candidates[0]
            if meta is None:
                meta = reg.get_role_meta(self.role_name)
        finally:
            stop = getattr(reg, "stop", None)
            if stop is not None:
                try:
                    stop()
                except Exception:
                    pass
        if meta is None or not meta.ip or not meta.port:
            return None
        return meta.ip, int(meta.port)

    def _zmq_status_request(self, ip: str, port: int, timeout: float = 3.0):
        """裸 pyzmq DEALER 向 ip:port 的 ZmqServer 发 ROUTE_STATUS 请求，返回回包 dict。

        与 ZmqServer 的 TCP 帧格式对齐：发送 ``[b"", json({__path__,data,__ts__})]``，
        ROUTER 回 ``[identity, b"", json(resp)]``，DEALER 收到取 frames[-1]。
        不复用 ZmqServer.send_request（其依赖已 start 的 zmq context）。
        """
        import json as _json
        import zmq
        from omni_flow.control_flow.sdk.transport import ROUTE_STATUS

        ctx = zmq.Context()
        dealer = ctx.socket(zmq.DEALER)
        try:
            dealer.setsockopt(zmq.LINGER, 0)
            dealer.connect(f"tcp://{ip}:{port}")
            frame = {"__path__": ROUTE_STATUS, "data": {}, "__ts__": time.time()}
            dealer.send_multipart([b"", _json.dumps(frame).encode("utf-8")])
            poller = zmq.Poller()
            poller.register(dealer, zmq.POLLIN)
            events = dict(poller.poll(timeout=int(timeout * 1000)))
            if dealer not in events:
                return None
            parts = dealer.recv_multipart()
            return _json.loads(parts[-1].decode("utf-8"))
        finally:
            dealer.close(linger=0)
            ctx.term()

    def get_pid(self) -> Optional[int]:
        if self._proc is None:
            return None
        return self._proc.pid

    def get_log_file(self) -> str:
        return self._log_file

    def stop(self) -> None:
        """优雅停止：SIGTERM 子进程，等待退出后关闭日志句柄。"""
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            except Exception:
                logger.exception(
                    f"[ShellRoleActor {self.role_name}] stop failed"
                )
        try:
            self._log_fp.close()
        except Exception:
            pass
