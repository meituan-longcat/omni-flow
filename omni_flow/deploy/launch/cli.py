"""
Omni-flow CLI

用法：
  omni-flow serve --graph-config g.yaml --resource-config r.yaml          # daemon 模式（单机，自动探测资源）
  omni-flow serve --graph-config g.yaml --resource-config r.yaml --no-daemon   # 前台运行
  omni-flow serve ... --resource-group llm_group                           # 直接启动指定组
  omni-flow serve ... --ray-address 192.168.1.1:6380                       # 连接已有 Ray 集群
  omni-flow start --head                                                    # Ray 集群管理
  omni-flow stop
  omni-flow status
  omni-flow shutdown
"""

import time
import click
import ray
from ray.scripts.scripts import start as ray_start
from ray.scripts.scripts import stop as ray_stop
from ray.scripts.scripts import status as ray_status

from omni_flow.deploy.launch.launch import launch
from omni_flow.deploy.launch.daemon import start_daemon, stop_daemon, get_daemon_status
from omni_flow.deploy.launch.ray_env_guard import ray_env_guard
from omni_flow.utils import logging

logging.setup_logging()
logger = logging.getLogger('omni_flow.cli')


# ---------------------------------------------------------------------------
# Ray pass-through helpers
# ---------------------------------------------------------------------------

def _inject_ray_params(ray_cmd):
    def decorator(cmd):
        existing = {p.name for p in cmd.params}
        for p in ray_cmd.params:
            if p.name not in existing:
                cmd.params.append(p)
        return cmd
    return decorator


def _extract_ray_kwargs(ray_cmd, kwargs):
    names = {p.name for p in ray_cmd.params}
    return {k: v for k, v in kwargs.items() if k in names}


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------

@click.group()
@click.option('--verbose', '-v', is_flag=True)
@click.option('--quiet', '-q', is_flag=True)
@click.pass_context
def cli(ctx, verbose, quiet):
    """Omni-flow CLI — 分布式工作流编排。"""
    ctx.ensure_object(dict)
    # 未显式传 -v/-q 时,level=None,让 setup_logging 从环境变量 OMNI_FLOW_LOG_LEVEL
    # 读取(否则硬编码 "INFO" 会覆盖上游脚本 export 的 DEBUG)。
    level = "ERROR" if quiet else "DEBUG" if verbose else None
    logging.setup_logging(level=level)


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--graph-config",    required=True,  type=str, multiple=True,
              help="Graph 配置文件路径；可重复传以加载多图（图内 graph_call name 跨图必须唯一）")
@click.option("--resource-config", required=True,  type=str, help="资源配置文件路径")
@click.option("--config-path",     default=None,   type=str,
              help="应用配置文件路径（config.yaml），内容按角色名切割后传入各 Role")
@click.option("--resource-group",  default=None,   type=str, help="直接模式：指定资源组名称")
@click.option("--redis-host",      default="127.0.0.1", type=str)
@click.option("--redis-port",      default=6379,   type=int)
@click.option("--redis-db",        default=0,      type=int)
@click.option("--redis-password",  default=None,   type=str)
@click.option("--ray-address",     default=None,   type=str,
              help="Ray 集群 head 地址（如 '192.168.1.1:6380'）。"
                   "不指定则自动尝试连接已有集群，连接失败时启动单机模式")
@click.option("--wait-timeout",    default=600,    type=int,
              help="自动模式等待 Ray 资源就绪的最大秒数（默认 600）")
@click.option("--daemon/--no-daemon", default=True, help="是否以 daemon 模式运行（默认 true）")
@click.pass_context
def serve(ctx, graph_config, resource_config, config_path, resource_group,
          redis_host, redis_port, redis_db, redis_password,
          ray_address, wait_timeout, daemon):
    """启动 Omni-flow 应用。

    \b
    Ray 集群模式：
      指定 --ray-address 连接已有 Ray 集群（多机分布式）
      不指定则自动尝试连接，失败时以单机模式启动 Ray

    \b
    启动模式：
      自动模式（默认）：等待所有 Ray 资源就绪后再启动
      直接模式（--resource-group NAME）：跳过等待，直接启动指定资源组

    \b
    示例：
      # 单图
      omni-flow serve --graph-config g.yaml --resource-config r.yaml

      # 多图（每个图的 graph_call name 跨图必须唯一）
      omni-flow serve --graph-config understand.py --graph-config generate.py \\
                      --resource-config r.yaml

      # 连接已有 Ray 集群（多机）
      omni-flow serve --graph-config g.yaml --resource-config r.yaml --ray-address 192.168.1.1:6380

      # 前台调试
      omni-flow serve --graph-config g.yaml --resource-config r.yaml --no-daemon
    """
    # click multiple=True 给的是 tuple；下游 launch/Role 接受 list[str] 或 str。
    # 单值时剥成 str（语义干净，老调用方无差别）；多值时保留 list。
    graph_config_list = list(graph_config)
    graph_config_arg = graph_config_list[0] if len(graph_config_list) == 1 else graph_config_list
    logger.info(f"Graph:    {graph_config_arg}")
    logger.info(f"Resource: {resource_config}")
    logger.info(f"Mode:     {'direct (' + resource_group + ')' if resource_group else 'auto'}")

    extra_kwargs = dict(
        redis_host=redis_host, redis_port=redis_port,
        redis_db=redis_db, redis_password=redis_password,
        resource_group_name=resource_group,
        ray_address=ray_address,
        app_config_path=config_path,
    )

    if daemon:
        # daemon 模式：父进程不初始化 Ray，由子进程自己初始化，
        # 避免父进程退出后 Ray 随之关闭导致子进程的 raylet 断联。
        pid = start_daemon(graph_config_arg, resource_config, extra_kwargs)
        logger.info(f"Daemon started (PID: {pid})")
        logger.info("Use 'omni-flow shutdown' to stop  |  'omni-flow status' to check")
    else:
        # 前台模式：在本进程初始化 Ray，并等待资源就绪后启动。
        _init_ray(ray_address)
        if resource_group is None:
            _wait_for_resources(resource_config, wait_timeout)
        logger.info("Starting in foreground (Ctrl+C to stop)...")
        result = launch(graph_config_arg, resource_config, **extra_kwargs)
        logger.info("Omni-flow is running!")
        try:
            while True:
                time.sleep(60)
        except KeyboardInterrupt:
            logger.info("Interrupted, shutting down...")
            for mon in result.get('monitors', []):
                mon.stop()


def _init_ray(ray_address: str | None) -> None:
    """初始化 Ray 集群连接。

    策略：
      1. 指定 ray_address → 直接连接远程集群（多机分布式）
      2. 未指定 ray_address → 先尝试连接本地已有集群（address='auto'），
         失败则以单机模式初始化新集群（CPU/GPU 自动探测）
    """
    if ray.is_initialized():
        logger.info("Ray already initialized, skipping.")
        return

    with ray_env_guard():
        if ray_address:
            # 连接指定的 Ray head 节点
            logger.info(f"Connecting to Ray cluster at '{ray_address}'...")
            try:
                ray.init(address=ray_address, ignore_reinit_error=True)
                logger.info(f"Connected to Ray cluster: {ray_address}")
            except Exception as e:
                raise RuntimeError(
                    f"Failed to connect to Ray cluster at '{ray_address}': {e}\n"
                    "请确认 head 节点已通过 'ray start --head' 启动"
                ) from e
        else:
            # 先尝试连接本地已有集群
            try:
                ray.init(address="auto", ignore_reinit_error=True)
                logger.info("Connected to existing local Ray cluster.")
            except Exception:
                # 未找到已有集群，单机启动（CPU/GPU 自动探测，无需手动指定）
                logger.info("No existing Ray cluster found. Starting local single-node Ray (auto-detecting resources)...")
                ray.init(ignore_reinit_error=True)
                logger.info("Local Ray cluster started.")

    # 打印集群信息
    try:
        nodes = [n for n in ray.nodes() if n.get("Alive")]
        logger.info(f"Ray cluster ready: {len(nodes)} node(s)")
        for n in nodes:
            res = n.get("Resources", {})
            logger.info(f"  {n.get('NodeManagerAddress')} "
                        f"GPU={res.get('GPU', 0)} CPU={res.get('CPU', 0)}")
    except Exception:
        pass


def _wait_for_resources(resource_config: str, timeout: int) -> None:
    """等待 Ray 集群拥有足够资源。"""
    import ray
    from omni_flow.deploy.launch.config import parse_resource_config

    logger.info(f"Auto mode: waiting up to {timeout}s for Ray resources...")
    raw    = parse_resource_config(resource_config)
    groups = raw.get('resources', {}).get('resource_groups', [])

    # v2: 资源需求从 parse_resource_config 注入的 _layout 推算
    # （PG 形状），而非已删除的 v1 字段 accelerators_per_node/num_nodes/group_replicas。
    required: dict = {}
    for g in groups:
        layout = g.get('_layout', {})
        kind_raw = g.get('accelerator_kind', 'GPU')
        kind = kind_raw.value if hasattr(kind_raw, 'value') else str(kind_raw)
        acc_per_node = layout.get('acc_per_node', 0)
        num_nodes    = layout.get('num_nodes', 0)
        total = acc_per_node * num_nodes
        if total > 0:
            required[kind] = required.get(kind, 0) + total
        # bundle CPU 资源（cpu_per_node）× bundle 数
        cpus = layout.get('cpu_per_node', 0) * num_nodes
        if cpus > 0:
            required['CPU'] = required.get('CPU', 0) + cpus

    if not required:
        logger.info("No explicit resource requirements; proceeding immediately.")
        return

    logger.info(f"Required: {required}")
    # Ray 应已由 _init_ray() 在 serve 入口初始化，此处作保底
    if not ray.is_initialized():
        try:
            ray.init(address="auto", ignore_reinit_error=True)
        except Exception:
            ray.init(ignore_reinit_error=True)

    deadline = time.time() + timeout
    while time.time() < deadline:
        available = {k: ray.cluster_resources().get(k, 0) for k in required}
        if all(available.get(k, 0) >= v for k, v in required.items()):
            logger.info(f"Resources ready: {available}")
            return
        logger.info(f"Waiting... available={available} need={required} "
                    f"{int(deadline - time.time())}s left")
        time.sleep(10)

    raise TimeoutError(
        f"Ray resources not ready after {timeout}s. Required: {required}."
    )


# ---------------------------------------------------------------------------
# Ray cluster pass-through
# ---------------------------------------------------------------------------

@_inject_ray_params(ray_start)
@cli.command(context_settings=dict(allow_extra_args=True))
@click.pass_context
def start(ctx, **kwargs):
    """启动 Ray 集群节点（透传到 'ray start'）。"""
    try:
        ctx.invoke(ray_start, **_extract_ray_kwargs(ray_start, kwargs))
        logger.info("Ray node started.")
    except Exception as e:
        logger.error(f"Failed to start Ray node: {e}")
        raise


@_inject_ray_params(ray_stop)
@cli.command(context_settings=dict(allow_extra_args=True))
@click.pass_context
def stop(ctx, **kwargs):
    """停止 Ray 集群（透传到 'ray stop'）。"""
    try:
        ctx.invoke(ray_stop, **_extract_ray_kwargs(ray_stop, kwargs))
    except Exception as e:
        logger.warning(f"Ray stop error (non-fatal): {e}")


# ---------------------------------------------------------------------------
# status / shutdown
# ---------------------------------------------------------------------------

@cli.command()
@click.pass_context
def status(ctx):
    """查看 daemon 和 Ray 集群状态。"""
    logger.info("=" * 60)
    logger.info("Omni-flow Status")
    logger.info("=" * 60)

    ds = get_daemon_status()
    logger.info("\n[Daemon]")
    if ds['running']:
        logger.info(f"  Status : Running")
        logger.info(f"  PID(s) : {', '.join(map(str, ds['pids']))}")
        logger.info(f"  Log    : {ds['log_file']}")
    else:
        logger.info("  Status : Not running")

    logger.info("\n[Ray Cluster]")
    try:
        ctx.invoke(ray_status)
    except Exception as e:
        logger.warning(f"  Failed to get Ray status: {e}")

    logger.info("=" * 60)


@cli.command()
def shutdown():
    """关闭 Omni-flow daemon。"""
    logger.info("Shutting down Omni-flow...")
    n = stop_daemon()
    if n > 0:
        logger.info(f"Stopped {n} daemon process(es).")
    else:
        logger.warning("No Omni-flow daemon found.")


def main():
    return cli(obj={})


if __name__ == "__main__":
    main()
