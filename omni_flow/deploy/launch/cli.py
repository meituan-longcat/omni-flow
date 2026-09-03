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
from click.core import ParameterSource
import ray
from ray.scripts.scripts import start as ray_start
from ray.scripts.scripts import stop as ray_stop
from ray.scripts.scripts import status as ray_status

from omni_flow.deploy.launch.launch import launch, initialize_ray, shutdown_launch_result
from omni_flow.deploy.launch.config import (
    DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES,
)
from omni_flow.deploy.launch.daemon import start_daemon, stop_daemon, get_daemon_status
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


def _ray_start_kwargs(ctx, kwargs):
    """Apply the bounded local-Ray policy unless the operator overrides it."""

    ray_kwargs = _extract_ray_kwargs(ray_start, kwargs)
    if ctx.get_parameter_source("object_store_memory") in {
        None,
        ParameterSource.DEFAULT,
    }:
        ray_kwargs["object_store_memory"] = (
            DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES
        )
    return ray_kwargs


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
        _init_ray(ray_address, resource_config)
        if resource_group is None:
            _wait_for_resources(resource_config, wait_timeout)
        logger.info("Starting in foreground (Ctrl+C to stop)...")
        result = None
        try:
            result = launch(graph_config_arg, resource_config, **extra_kwargs)
            logger.info("Omni-flow is running!")
            while True:
                time.sleep(60)
        except KeyboardInterrupt:
            logger.info("Interrupted, shutting down...")
        finally:
            shutdown_launch_result(result)


def _init_ray(ray_address: str | None, resource_config: str | None = None) -> None:
    """初始化 Ray 集群连接（前台模式）。

    统一走 launch.initialize_ray：与 daemon 子进程共用同一入口，行为一致
    （都包 ray_env_guard，都支持 resources.ray 里的 num_cpus / connect_existing）。
    Ray 相关参数来自 resource_config 的 resources.ray 段（全默认值，用户无需配置）；
    CLI --ray-address 优先级最高，覆盖 config.ray.address。
    """
    ray_cfg = {}
    if resource_config:
        from omni_flow.deploy.launch.config import parse_resource_config
        # 配置无效时必须在产生 Ray 连接/本地集群等副作用前失败。
        ray_cfg = parse_resource_config(resource_config).get(
            'resources', {}).get('ray', {})

    initialize_ray(ray_cfg, address_override=ray_address)


def _required_resources(groups) -> dict:
    """汇总全部 group 实例的加速卡与逐 bundle CPU 需求。"""
    required: dict = {}
    for g in groups:
        layout = g.get('_layout', {})
        kind_raw = g.get('accelerator_kind', 'GPU')
        kind = kind_raw.value if hasattr(kind_raw, 'value') else str(kind_raw)
        acc_per_node = layout.get('acc_per_node', 0)
        num_nodes    = layout.get('num_nodes', 0)
        instance_count = int(g.get('min_group_count', 1))
        total = acc_per_node * num_nodes * instance_count
        if total > 0:
            required[kind] = required.get(kind, 0) + total
        # 每个资源组实例都会创建独立 PG；CPU 按各 bundle 的精确需求求和。
        cpu_per_bundle = layout.get('cpu_per_bundle')
        if cpu_per_bundle is not None:
            cpus_per_instance = sum(float(cpu) for cpu in cpu_per_bundle)
        else:
            cpus_per_instance = sum(layout['cpu_per_bundle'])
        cpus = cpus_per_instance * instance_count
        if cpus > 0:
            required['CPU'] = required.get('CPU', 0) + cpus
    return required


def _wait_for_resources(resource_config: str, timeout: int) -> None:
    """等待 Ray 集群拥有足够资源。"""
    import ray
    from omni_flow.deploy.launch.config import parse_resource_config

    logger.info(f"Auto mode: waiting up to {timeout}s for Ray resources...")
    raw = parse_resource_config(resource_config)
    groups = raw.get('resources', {}).get('resource_groups', [])
    required = _required_resources(groups)

    if not required:
        logger.info("No explicit resource requirements; proceeding immediately.")
        return

    logger.info(f"Required: {required}")
    # Ray 应已由 _init_ray() 在 serve 入口初始化。若连接意外丢失，继续执行会
    # 连接错误集群或启动不符合配置的本地 Ray，因此直接失败。
    if not ray.is_initialized():
        raise RuntimeError("Ray connection was lost before resource readiness check")

    deadline = time.time() + timeout
    while time.time() < deadline:
        # readiness 应反映当前未被其它作业/PG 占用的资源，而非集群总容量。
        available = {k: ray.available_resources().get(k, 0) for k in required}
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
    """启动 Ray 集群节点；默认限制本节点的 Ray object store。"""
    try:
        ctx.invoke(ray_start, **_ray_start_kwargs(ctx, kwargs))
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
