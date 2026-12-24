"""
Omni-flow Daemon 进程管理。

以 detached subprocess 方式启动后台常驻进程，
launch kwargs（redis 参数等）通过环境变量 JSON 传递。
"""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from omni_flow.utils import logging
from omni_flow.deploy.launch.defaults import (
    DAEMON_GRACEFUL_SHUTDOWN_TIMEOUT_S as _GRACEFUL_SHUTDOWN_TIMEOUT,
    DAEMON_STARTUP_TIMEOUT_S as _DAEMON_STARTUP_TIMEOUT,
    ENV_DAEMON_LOG_FILE as _DAEMON_LOG_FILE_ENV,
    ENV_LAUNCH_KWARGS_FILE as _LAUNCH_KWARGS_FILE_ENV,
)
logger = logging.getLogger('omni_flow.daemon')


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def _log_dir() -> Path:
    # v2 用独立目录，避免和旧 launch 共享 pid / log 撞车
    d = Path(tempfile.gettempdir()) / 'omni-flow-v2' / f'user-{os.getuid()}'
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    # 目录可能由旧版本以更宽权限创建，主动收紧以保护 kwargs 临时文件名等元数据。
    try:
        d.chmod(0o700)
    except OSError:
        pass
    return d

def _pid_file() -> Path:
    return _log_dir() / 'omni-flow-daemon.pid'

def _daemon_log_file() -> Path:
    configured = os.environ.get(_DAEMON_LOG_FILE_ENV, '').strip()
    if not configured:
        return _log_dir() / 'omni-flow-daemon.log'
    path = Path(configured).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.resolve()

def _write_pid(pid: int) -> None:
    try:
        _pid_file().write_text(str(pid))
    except Exception as e:
        logger.warning(f"Failed to write PID file: {e}")

def _remove_pid() -> None:
    try:
        _pid_file().unlink(missing_ok=True)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Daemon subprocess entry point
# ---------------------------------------------------------------------------

def _run_daemon_process(graph_config, resource_config: str):  # graph_config: str | List[str]
    """子进程入口：调用 launch() 并持续运行直到收到信号。"""
    from omni_flow.utils import logging as _logging
    _logging.setup_logging()
    logger.info("=" * 60)
    logger.info(f"Omni-flow Daemon  PID={os.getpid()}")
    logger.info(f"  graph:    {graph_config}")
    logger.info(f"  resource: {resource_config}")
    logger.info("=" * 60)

    _write_pid(os.getpid())

    extra_kwargs: Dict[str, Any] = {}
    raw = ""
    kwargs_file = os.environ.pop(_LAUNCH_KWARGS_FILE_ENV, "")
    if kwargs_file:
        try:
            raw = Path(kwargs_file).read_text()
        except Exception as e:
            logger.warning(f"Failed to read launch kwargs file: {e}")
        finally:
            try:
                Path(kwargs_file).unlink(missing_ok=True)
            except Exception:
                pass
    if raw:
        try:
            extra_kwargs = json.loads(raw)
        except Exception as e:
            logger.warning(f"Failed to parse launch kwargs: {e}")

    result = None
    from omni_flow.deploy.launch.log_relay import AsyncLogRelay
    with AsyncLogRelay() as log_relay:
        def _shutdown(signum, _frame):
            raise KeyboardInterrupt(f"signal {signum}")

        signal.signal(signal.SIGTERM, _shutdown)
        signal.signal(signal.SIGINT, _shutdown)

        try:
            from omni_flow.deploy.launch.launch import launch
            result = launch(graph_config, resource_config, **extra_kwargs)
            logger.info(f"Launch complete: {len(result.get('roles', {}))} role(s), "
                        f"{len(result.get('monitors', []))} monitor(s)")
            # role 日志默认写到 /tmp，显式设置 OMNI_FLOW_LOG_DIR 时与 worker
            # 使用同一个目录。
            configured_log_dir = os.environ.get("OMNI_FLOW_LOG_DIR")
            roles_log_dir = (
                Path(configured_log_dir)
                if configured_log_dir
                else Path(tempfile.gettempdir())
                / 'omni-flow'
                / f'user-{os.getuid()}'
                / 'roles'
            )
            logger.info(f"Role logs: {roles_log_dir}/<role>_replica<N>_rank<N>.log")
            logger.info("Daemon running. Use 'omni-flow shutdown' to stop.")
            while True:
                time.sleep(60)
        except (KeyboardInterrupt, SystemExit):
            logger.info("Daemon received shutdown signal – cleaning up.")
            from omni_flow.deploy.launch.launch import shutdown_launch_result
            shutdown_launch_result(result)
            _remove_pid()
        except Exception as e:
            logger.error(f"Daemon error: {e}", exc_info=True)
            from omni_flow.deploy.launch.launch import shutdown_launch_result
            shutdown_launch_result(result)
            _remove_pid()
            sys.exit(1)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def start_daemon(
    graph_config, resource_config: str,  # graph_config: str | List[str]
    launch_kwargs: Optional[Dict[str, Any]] = None,
) -> int:
    """以 detached subprocess 方式启动 daemon，返回 PID。"""
    existing = find_daemon_processes()
    if existing:
        raise RuntimeError(
            f"Daemon already running (PID: {existing[0]}). Run 'omni-flow shutdown' first."
        )

    log_file   = _daemon_log_file()
    # 多图模式下 graph_config 是 list[str]：每个元素都转绝对路径
    if isinstance(graph_config, (list, tuple)):
        graph_abs = [os.path.abspath(p) for p in graph_config]
    else:
        graph_abs = os.path.abspath(graph_config)
    res_abs    = os.path.abspath(resource_config)
    module_root = Path(__file__).parent.parent.parent.parent

    code = '\n'.join([
        'import sys',
        f'sys.path.insert(0, {repr(str(module_root))})',
        'from omni_flow.deploy.launch.daemon import _run_daemon_process',
        f'_run_daemon_process({repr(graph_abs)}, {repr(res_abs)})',
    ])

    env = os.environ.copy()
    kwargs_file: Optional[str] = None
    if launch_kwargs:
        # launch kwargs 可能包含 Redis 密码。使用 0600 临时文件代替环境变量，
        # 子进程读取后立即删除，避免凭证长期暴露在 /proc/<pid>/environ。
        fd, kwargs_file = tempfile.mkstemp(
            prefix='launch-kwargs-', suffix='.json', dir=str(_log_dir()), text=True,
        )
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, 'w') as fh:
                json.dump(launch_kwargs, fh)
        except Exception:
            Path(kwargs_file).unlink(missing_ok=True)
            raise
        env[_LAUNCH_KWARGS_FILE_ENV] = kwargs_file

    log_fh = open(log_file, 'a')
    try:
        proc = subprocess.Popen(
            [sys.executable, '-c', code],
            stdout=log_fh, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
            cwd=os.getcwd(), env=env,
        )
    except Exception:
        if kwargs_file:
            Path(kwargs_file).unlink(missing_ok=True)
        raise
    finally:
        log_fh.close()

    time.sleep(_DAEMON_STARTUP_TIMEOUT)
    if proc.poll() is not None:
        if kwargs_file:
            Path(kwargs_file).unlink(missing_ok=True)
        try:
            lines = log_file.read_text().splitlines()[-20:]
            for line in lines:
                logger.error(line)
        except Exception:
            pass
        raise RuntimeError(f"Daemon failed to start. Check logs: {log_file}")

    logger.info(f"Daemon started (PID: {proc.pid}), log: {log_file}")
    return proc.pid


def find_daemon_processes() -> List[int]:
    """查找运行中的 daemon PIDs（PID 文件优先，fallback 进程扫描）。"""
    pf = _pid_file()
    if pf.exists():
        try:
            pid = int(pf.read_text().strip())
            os.kill(pid, 0)
            result = subprocess.run(['ps', '-p', str(pid), '-o', 'cmd='],
                                    capture_output=True, text=True, timeout=2)
            if result.returncode == 0 and '_run_daemon_process' in result.stdout:
                return [pid]
            _remove_pid()
        except (ProcessLookupError, PermissionError, ValueError):
            _remove_pid()
        except Exception:
            _remove_pid()

    try:
        result = subprocess.run(['ps', 'aux'], capture_output=True, text=True, timeout=5)
        pids = []
        for line in result.stdout.split('\n'):
            if 'python' in line.lower() and '_run_daemon_process' in line:
                parts = line.split()
                if len(parts) > 1:
                    try:
                        pids.append(int(parts[1]))
                    except ValueError:
                        pass
        return pids
    except Exception:
        return []


def stop_daemon(timeout: float = _GRACEFUL_SHUTDOWN_TIMEOUT) -> int:
    """停止所有 daemon 进程，返回已停止数。"""
    pids = find_daemon_processes()
    if not pids:
        return 0

    stopped = 0
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + float(timeout)
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                    time.sleep(0.1)
                except ProcessLookupError:
                    stopped += 1
                    break
            else:
                # Daemon starts with start_new_session=True, so kill the full
                # process group on SIGKILL escalation to prevent orphan workers/MMs.
                try:
                    pgid = os.getpgid(pid)
                    if pgid != os.getpgid(0):
                        os.killpg(pgid, signal.SIGKILL)
                    else:
                        os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except Exception:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                stopped += 1
        except ProcessLookupError:
            pass
        except Exception as e:
            logger.error(f"Error stopping PID {pid}: {e}")

    if stopped:
        _remove_pid()
    return stopped


def get_daemon_status() -> Dict[str, Any]:
    pids     = find_daemon_processes()
    log_file = str(_daemon_log_file())
    if not pids:
        return {'running': False, 'count': 0, 'log_file': log_file}
    return {'running': True, 'count': len(pids), 'pids': pids, 'log_file': log_file}
