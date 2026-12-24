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

import signal
import time
import click
from omni_flow.deploy.launch.daemon import start_daemon, stop_daemon, get_daemon_status
from omni_flow.deploy.launch.defaults import (
    DEFAULT_RAY_WAIT_TIMEOUT_S,
    DEFAULT_REDIS_DB,
    DEFAULT_REDIS_HOST,
    DEFAULT_REDIS_PORT,
)
from omni_flow.control_flow import native
from omni_flow.utils import logging

logging.setup_logging()
logger = logging.getLogger('omni_flow.cli')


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
@click.option("--redis-mode", type=click.Choice(["remote", "resource", "local"]), default=None)
@click.option("--redis-service", default=None, help="Application-wide Redis service shared by all resource groups")
@click.option("--redis-sentinel", "redis_sentinels", multiple=True,
              help="Sentinel host:port or URL (repeatable or comma-separated); port also inferred for local Sentinel")
@click.option("--redis-bootstrap", is_flag=True, help="Explicitly create a NEW resource Redis service on the initial master")
@click.option("--redis-max-memory", default=None, type=str,
              help="Optional Redis maxmemory cap (e.g. '4gb', '512mib', or bytes) with startup safe-page budget check")
@click.option("--redis-host",      default=DEFAULT_REDIS_HOST, type=str,
              help="Redis host / initial master IP / comma-separated candidate cluster peer IPs (default 127.0.0.1)")
@click.option("--redis-peers",     multiple=True, type=str,
              help="Available cluster node IP list (repeatable or comma-separated) for auto-discovering the active Redis master")
@click.option("--redis-port",      default=DEFAULT_REDIS_PORT,   type=int)
@click.option("--redis-db",        default=DEFAULT_REDIS_DB,     type=int)
@click.option("--redis-password",  default=None,   type=str)
# Deprecated aliases kept hidden for backward compatibility with existing scripts.
@click.option("--redis-master-ip", default=None, hidden=True)
@click.option("--redis-sentinel-port", default=None, type=int, hidden=True)
@click.option("--redis-state-dir", default=None, hidden=True)
@click.option("--ray-address",     default=None,   type=str,
              help="Ray 集群 head 地址（如 '192.168.1.1:6380'）。"
                   "不指定则自动尝试连接已有集群，连接失败时启动单机模式")
@click.option("--wait-timeout",    default=DEFAULT_RAY_WAIT_TIMEOUT_S, type=int,
              help="自动模式等待 Ray 资源就绪的最大秒数（默认 600）")
@click.option("--enable-resource-conversion", is_flag=True, default=False,
              help="启用动态角色转换（注册 DeploymentInventory 并启动 ResourceConversionExecutor）")
@click.option("--deployment-id",   default=None,   type=str,
              help="部署作用域 ID（用于 ClusterScheduler / ResourceOperations）")
@click.option("--model-version",   default=None,   type=str,
              help="覆盖 resource.yaml 中的 resources.version.model_version（不变复用缓存，修改废弃旧缓存）")
@click.option("--service-version", default=None,   type=int,
              help="显式指定控制面 service_version（正整数；省略则由 Redis 自动单调递增分配）")
@click.option("--daemon/--no-daemon", default=True, help="是否以 daemon 模式运行（默认 true）")
@click.pass_context
def serve(ctx, graph_config, resource_config, config_path, resource_group,
          redis_host, redis_peers, redis_port, redis_db, redis_password,
          ray_address, wait_timeout, daemon, redis_mode, redis_master_ip, redis_service,
          redis_sentinels, redis_sentinel_port, redis_state_dir, redis_bootstrap,
          redis_max_memory, enable_resource_conversion, deployment_id,
          model_version, service_version):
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
    native()
    # click multiple=True 给的是 tuple；下游 launch/Role 接受 list[str] 或 str。
    # 单值时剥成 str（语义干净，老调用方无差别）；多值时保留 list。
    graph_config_list = list(graph_config)
    graph_config_arg = graph_config_list[0] if len(graph_config_list) == 1 else graph_config_list
    logger.info(f"Graph:    {graph_config_arg}")
    logger.info(f"Resource: {resource_config}")
    logger.info(f"Mode:     {'direct (' + resource_group + ')' if resource_group else 'auto'}")

    expanded_sentinels = [
        item.strip()
        for raw in redis_sentinels
        for item in str(raw).split(",")
        if item.strip()
    ]
    if redis_peers:
        from omni_flow.utils.redis_management.deployment import parse_peer_hosts
        peer_hosts = parse_peer_hosts(redis_peers)
        if peer_hosts:
            existing_hosts = parse_peer_hosts(redis_host)
            merged_hosts = list(dict.fromkeys([
                *peer_hosts,
                *(h for h in existing_hosts if h not in ("127.0.0.1", "localhost", "::1")),
            ]))
            redis_host = ",".join(merged_hosts)
    extra_kwargs = dict(
        redis_host=redis_host, redis_port=redis_port,
        redis_db=redis_db, redis_password=redis_password,
        redis_mode=redis_mode, redis_master_ip=redis_master_ip, redis_service=redis_service,
        redis_sentinels=expanded_sentinels, redis_sentinel_port=redis_sentinel_port,
        redis_state_dir=redis_state_dir, redis_bootstrap=redis_bootstrap,
        redis_max_memory=redis_max_memory,
        resource_group_name=resource_group,
        ray_address=ray_address,
        app_config_path=config_path,
        enable_resource_conversion=enable_resource_conversion,
        deployment_id=deployment_id,
        model_version=model_version,
        service_version=service_version,
    )

    if daemon:
        pid = start_daemon(graph_config_arg, resource_config, extra_kwargs)
        logger.info(f"Daemon started (PID: {pid})")
        logger.info("Use 'omni-flow shutdown' to stop  |  'omni-flow status' to check")
    else:
        from omni_flow.deploy.launch.launch import launch, shutdown_launch_result
        from omni_flow.deploy.launch.log_relay import AsyncLogRelay
        logger.info("Starting in foreground (Ctrl+C to stop)...")
        result = None

        def handle_termination(signum, frame):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            raise KeyboardInterrupt

        previous_termination_handler = signal.signal(signal.SIGTERM, handle_termination)
        previous_interrupt_handler = signal.signal(signal.SIGINT, handle_termination)
        with AsyncLogRelay():
            try:
                result = launch(graph_config_arg, resource_config, **extra_kwargs)
                logger.info("Omni-flow is running!")
                while True:
                    time.sleep(60)
            except KeyboardInterrupt:
                logger.info("Interrupted, shutting down...")
            finally:
                try:
                    shutdown_launch_result(result)
                finally:
                    signal.signal(signal.SIGTERM, previous_termination_handler)
                    signal.signal(signal.SIGINT, previous_interrupt_handler)


# ---------------------------------------------------------------------------
# status / shutdown
# ---------------------------------------------------------------------------

@cli.command()
def status():
    """查看 daemon 状态。"""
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


@cli.command("node-agent")
@click.option("--redis-connection", default=None, help="Redis URL or Sentinel JSON config (optional if --redis-host is given).")
@click.option("--redis-host", default=None, help="Any surviving cluster node IP (or comma-separated peer IP list); auto-discovers current Redis master & Sentinel topology.")
@click.option("--redis-peers", multiple=True, type=str, help="Available cluster node IP list (repeatable or comma-separated) for auto-discovering the active Redis master.")
@click.option("--redis-service", default=None, help="Optional Redis Sentinel service name.")
@click.option("--redis-port", default=6379, type=int)
@click.option("--redis-sentinel-port", default=26379, type=int)
@click.option("--redis-password", default=None, type=str)
@click.option("--redis-db", default=0, type=int)
@click.option("--namespace", default="default", show_default=True, help="Cluster scheduler namespace.")
@click.option("--node-id", default=None, help="Stable node identifier (defaults to hostname+suffix).")
@click.option("--host-ip", default=None, help="Advertised host IP.")
@click.option("--health-host", default="0.0.0.0", show_default=True, help="Node health HTTP bind host.")
@click.option("--health-port", default=18080, type=int, show_default=True, help="Node health HTTP bind port (0 to disable).")
@click.option("--heartbeat-ttl", default=15, type=int, show_default=True)
@click.option("--lease-ttl-ms", default=10000, type=int, show_default=True)
@click.option("--drain-timeout", default=25.0, type=float, show_default=True,
              help="Graceful drain budget (seconds) on SIGTERM/SIGINT before fenced Role->MM teardown.")
@click.option("--enable-leader-reconciler/--no-leader-reconciler", default=True, show_default=True,
              help="Run HA ClusterReconciler automatically whenever this NodeAgent holds the Leader lease.")
@click.option("--accelerator-kind", default=None, help="Override local accelerator kind (GPU/NPU/TPU).")
@click.option("--accelerator-ids", default=None, help="Comma-separated local accelerator IDs (e.g. 0,1,2,3).")
@click.option("--label", "label_items", multiple=True, help="Node label as KEY=VALUE (repeatable).")
def node_agent(redis_connection, redis_host, redis_peers, redis_service, redis_port, redis_sentinel_port,
               redis_password, redis_db, namespace, node_id, host_ip, health_host, health_port,
               heartbeat_ttl, lease_ttl_ms, drain_timeout, enable_leader_reconciler,
               accelerator_kind, accelerator_ids, label_items):
    """启动无 Ray 依赖的本地 NodeAgent（参与 Redis 自动选主与本机进程托管）。"""
    from omni_flow.deploy.launch.node_agent import NodeAgent
    from omni_flow.deploy.launch.cluster_reconciler import (
        ClusterReconciler,
        make_registry_metrics_provider,
    )
    from omni_flow.deploy.launch.log_relay import AsyncLogRelay
    from omni_flow.utils.redis_management.deployment import (
        discover_cluster_from_peers,
        parse_peer_hosts,
    )

    if not redis_connection:
        candidate_peers = parse_peer_hosts([*(redis_peers or ()), redis_host])
        if not candidate_peers:
            raise click.UsageError("Either --redis-connection, --redis-host, or --redis-peers is required")
        try:
            discovered = discover_cluster_from_peers(
                candidate_peers,
                service=redis_service,
                redis_port=redis_port,
                sentinel_port=redis_sentinel_port,
                password=redis_password,
                db=redis_db,
            )
            redis_connection = discovered["connection"]
        except Exception as exc:
            raise click.ClickException(f"Failed to discover Redis cluster from {candidate_peers}: {exc}") from exc

    labels = {}
    for item in label_items:
        if "=" not in item:
            raise click.UsageError(f"Invalid --label {item!r}; expected KEY=VALUE")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise click.UsageError(f"Invalid --label {item!r}; key must be non-empty")
        labels[key] = value.strip()
    scheduler = native().ClusterScheduler(redis_connection, namespace)
    parsed_accel_ids = None
    if accelerator_ids is not None:
        parsed_accel_ids = [
            int(tok.strip()) for tok in str(accelerator_ids).split(",") if tok.strip().isdigit()
        ]
    agent = NodeAgent(
        scheduler,
        node_id=node_id,
        host_ip=host_ip,
        accelerator_kind=accelerator_kind.strip().upper() if accelerator_kind else None,
        accelerator_ids=parsed_accel_ids,
        labels=labels,
        heartbeat_ttl_s=heartbeat_ttl,
        lease_ttl_ms=lease_ttl_ms,
        health_host=health_host,
        health_port=health_port if health_port > 0 else None,
        participate_leader_election=bool(enable_leader_reconciler),
    )
    if enable_leader_reconciler:
        reconciler = ClusterReconciler(
            scheduler,
            leader_id=agent.node_id,
            metrics_provider=make_registry_metrics_provider(
                redis_connection,
                local_ip=agent.host_ip,
            ),
            coordination_redis_url=redis_connection,
            coordination_namespace=namespace,
            version_registry=native().VersionRegistry(redis_connection, namespace),
            acquire_leader=False,
        )
        agent.attach_reconciler(reconciler)
    logger.info(
        "Starting Ray-free NodeAgent node_id=%s ip=%s health=%s:%s accel=%s:%s labels=%s",
        agent.node_id,
        agent.host_ip,
        health_host,
        health_port,
        agent.accelerator_kind,
        agent.accelerator_ids,
        labels,
    )
    with AsyncLogRelay():
        agent.start()

        def _handle_sig(_signum, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, _handle_sig)
        signal.signal(signal.SIGINT, _handle_sig)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            try:
                agent.graceful_drain(reason="sigterm", timeout_seconds=drain_timeout)
            except Exception:
                logger.warning("NodeAgent %s graceful_drain failed on shutdown", agent.node_id, exc_info=True)
            agent.stop(timeout=15.0)
            raise SystemExit(0)


@cli.command("versions")
@click.option("--redis-connection", default=None, type=str, help="完整 Redis / Sentinel 连接串（优先于 --redis-host）")
@click.option("--redis-host", default=DEFAULT_REDIS_HOST)
@click.option("--redis-port", default=DEFAULT_REDIS_PORT, type=int)
@click.option("--redis-db", default=DEFAULT_REDIS_DB, type=int)
@click.option("--redis-password", default=None, type=str)
@click.option("--redis-service", default=None, type=str, help="Redis Sentinel 服务名")
@click.option("--redis-sentinels", default=None, type=str, help="Redis Sentinel 节点列表（逗号分隔）")
@click.option("--redis-sentinel-port", default=None, type=int, help="Redis Sentinel 端口")
@click.option("--deployment-id", "--cluster-id", "cluster_id", default="default", type=str)
@click.option("--action", type=click.Choice(["status", "drain", "retire", "purge", "reap"]), default="status")
@click.option("--version", "target_version", default=None, type=int)
@click.option("--stale-after-seconds", default=600, type=int)
@click.option("--purge-orphaned-cache/--keep-cache", default=True)
def versions_cmd(
    redis_connection,
    redis_host,
    redis_port,
    redis_db,
    redis_password,
    redis_service,
    redis_sentinels,
    redis_sentinel_port,
    cluster_id,
    action,
    target_version,
    stale_after_seconds,
    purge_orphaned_cache,
):
    """查询或控制多版本滚动更新生命周期（status / drain / retire / purge / reap）。"""
    import json as _json
    from omni_flow.control_flow import native as cf_native
    from omni_flow.deploy.launch.launch import _resolve_cluster_redis_url

    sentinels = [s.strip() for s in (redis_sentinels or "").split(",") if s.strip()]
    url = _resolve_cluster_redis_url(
        redis_host=redis_host,
        redis_port=int(redis_port),
        redis_db=int(redis_db),
        redis_password=redis_password,
        redis_connection=redis_connection,
        redis_service=redis_service,
        redis_sentinels=sentinels,
        redis_sentinel_port=redis_sentinel_port,
    )
    vreg = cf_native().VersionRegistry(url, cluster_id)
    if action == "status":
        payload = {
            "cluster_id": cluster_id,
            "latest_registered": vreg.latest_registered(),
            "latest_ready": vreg.latest_ready(),
            "versions": vreg.list_versions(),
            "active_cache_fingerprints": vreg.active_cache_fingerprints(),
        }
    elif action == "reap":
        sched = cf_native().ClusterScheduler(url, cluster_id)
        allocs = sched.list_allocations() or {}
        allocated_versions = sorted(
            {
                int(a["service_version"])
                for a in allocs.values()
                if a.get("service_version") is not None
            }
        )
        payload = {
            "cluster_id": cluster_id,
            "stale_after_seconds": max(0, int(stale_after_seconds)),
            "reaped": vreg.reap_stale_versions(
                max(0, int(stale_after_seconds)),
                10.0,
                allocated_versions,
                purge_orphaned_cache,
            ),
        }
    else:
        if target_version is None or target_version < 1:
            raise click.UsageError("--version (>= 1) is required for drain/retire/purge")
        if action == "drain":
            payload = vreg.transition_version(target_version, "draining")
        elif action == "retire":
            payload = vreg.transition_version(target_version, "retired")
        else:
            payload = vreg.purge_retired_version(target_version, purge_orphaned_cache)
    click.echo(_json.dumps(payload, indent=2, ensure_ascii=False))


def main():
    return cli(obj={})


if __name__ == "__main__":
    main()
