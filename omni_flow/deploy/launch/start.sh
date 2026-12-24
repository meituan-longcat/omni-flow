#!/bin/bash
# ==============================================================================
# Omni-flow 通用启动脚本
#
# 职责：
#   1. 启动 Redis（本地，若未运行）
#   2. 清理旧进程
#   3. 调用 omni-flow serve（自动初始化 Ray 单机/集群）
#
# 用法（从项目根目录执行）：
#   # Data Flow 使用 V2 Rust MM
#   # 单机 daemon 模式（默认）
#   bash omni_flow/deploy/launch/start.sh \
#       --graph-config  <graph.py>      \
#       --resource-config <resource.yaml>
#
#   # 连接已有 Ray 集群（多机）
#   bash omni_flow/deploy/launch/start.sh \
#       --graph-config  <graph.py>      \
#       --resource-config <resource.yaml> \
#       --ray-address  192.168.1.1:6380
#
#   # 前台调试（不以 daemon 运行）
#   bash omni_flow/deploy/launch/start.sh \
#       --graph-config  <graph.py>      \
#       --resource-config <resource.yaml> \
#       --foreground
#
#   # 停止 / 查看状态
#   bash omni_flow/deploy/launch/start.sh --stop
#   bash omni_flow/deploy/launch/start.sh --status
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

# ==============================================================================
# 默认参数
# ==============================================================================
# GRAPH_CONFIGS 是 array：每次 --graph-config 都 append。多图场景下
# 把多个 .py 路径并列传给底层 ``omni-flow serve``（cli.py 用
# click.option(multiple=True) 接收）。
GRAPH_CONFIGS=()
REDIS_MODE_ARGS=()
RESOURCE_CONFIG=""
CONFIG_PATH=""                  # 应用配置文件路径（config.yaml），内容按角色名切割后传入各 Role
RESOURCE_GROUP=""
REDIS_HOST="${REDIS_HOST:-127.0.0.1}"
REDIS_PORT="${REDIS_PORT:-6379}"
REDIS_PASSWORD="${REDIS_PASSWORD:-}"
RAY_ADDRESS=""                  # 空 = 单机自动（CPU/GPU 自动探测）；非空 = 连接指定 head
WAIT_TIMEOUT=600
MODE="daemon"                   # daemon | foreground
ENABLE_RESOURCE_CONVERSION=0
DEPLOYMENT_ID=""
MODEL_VERSION=""
SERVICE_VERSION=""

# ==============================================================================
# 解析命令行参数
# ==============================================================================
while [[ $# -gt 0 ]]; do
    case "$1" in
        --graph-config|-g)
            GRAPH_CONFIGS+=("$2"); shift 2 ;;
        --resource-config|-r)
            RESOURCE_CONFIG="$2"; shift 2 ;;
        --config-path|-c)
            CONFIG_PATH="$2"; shift 2 ;;
        --resource-group)
            RESOURCE_GROUP="$2"; shift 2 ;;
        --redis-mode|--redis-service|--redis-sentinel|--redis-peers|--redis-max-memory|--redis-master-ip|--redis-sentinel-port|--redis-state-dir)
            REDIS_MODE_ARGS+=("$1" "$2"); shift 2 ;;
        --redis-bootstrap)
            REDIS_MODE_ARGS+=("$1"); shift ;;
        --redis-host)
            REDIS_HOST="$2"; shift 2 ;;
        --redis-port)
            REDIS_PORT="$2"; shift 2 ;;
        --redis-password)
            REDIS_PASSWORD="$2"; shift 2 ;;
        --ray-address)
            RAY_ADDRESS="$2"; shift 2 ;;
        --wait-timeout)
            WAIT_TIMEOUT="$2"; shift 2 ;;
        --enable-resource-conversion)
            ENABLE_RESOURCE_CONVERSION=1; shift ;;
        --deployment-id)
            DEPLOYMENT_ID="$2"; shift 2 ;;
        --model-version)
            MODEL_VERSION="$2"; shift 2 ;;
        --service-version)
            SERVICE_VERSION="$2"; shift 2 ;;
        --foreground|-f)
            MODE="foreground"; shift ;;
        --stop)
            echo "==== 停止 omni-flow 服务 ===="
            # cli shutdown/status 依赖 ray 等依赖包，必须先激活用户 env；
            # 否则回落到系统 python 会 ModuleNotFoundError。
            source omni_flow/deploy/create_env.sh
            ${PYTHON:-python} -m omni_flow.deploy.launch.cli shutdown
            exit 0
            ;;
        --status)
            source omni_flow/deploy/create_env.sh
            ${PYTHON:-python} -m omni_flow.deploy.launch.cli status
            exit 0
            ;;
        -h|--help)
            cat << 'EOF'
用法: bash omni_flow/deploy/launch/start.sh [选项]

必填选项:
  --graph-config,    -g PATH    Graph 配置文件路径（.py 或 .yaml）
  --resource-config, -r PATH    资源配置文件路径（resource.yaml）

可选选项:
  --config-path,     -c PATH    应用配置文件路径（config.yaml），按角色名切割后传入各 Role
  --resource-group NAME         直接模式：只启动指定资源组，跳过资源等待
  --redis-mode MODE             remote | resource | local（未指定时 loopback 默认 local）
  --redis-host HOST             Redis 地址 / 初始主节点或存活节点 IP（默认 127.0.0.1，也可用 REDIS_HOST）
  --redis-port PORT             Redis 端口（默认 6379，也可用环境变量 REDIS_PORT）
  --redis-password PASS         Redis 密码（可选）
  --redis-service NAME          跨资源组共享的应用级 Redis 服务名（resource/sentinel 模式）
  --redis-sentinel HOST:PORT    Sentinel 种子（支持逗号分隔或重复指定）
  --redis-bootstrap             显式创建全新 resource 集群（仅首次）
  --redis-max-memory SIZE       Redis maxmemory 上限（如 4gb / 512mib），启动时评估安全页预算
                                （其余高级项如 state_dir/appendonly/gpage_buckets 见 resource.yaml 的 resources.redis）

  --ray-address HOST:PORT       连接已有 Ray head 节点（多机集群模式）
                                不指定时：自动尝试 address=auto，失败则单机启动（CPU/GPU 自动探测）
  --wait-timeout SEC            自动模式等待资源就绪的超时秒数（默认 600）

  --foreground, -f              前台运行（调试用，Ctrl+C 停止）
  --stop                        停止后台 daemon
  --status                      查看 daemon 和 Ray 集群状态
  -h, --help                    显示此帮助信息

示例:
  # 单机 daemon 启动（CPU/GPU 自动探测）
  bash omni_flow/deploy/launch/start.sh \
      -g omni_flow/examples/deepseek_v2_llm_only/graph.py \
      -r omni_flow/examples/deepseek_v2_llm_only/resource.yaml

  # 连接 Ray 集群（多机），指定资源组，前台调试
  bash omni_flow/deploy/launch/start.sh \
      -g graph.py -r resource.yaml \
      --ray-address 192.168.1.1:6380 \
      --resource-group llm_group \
      --foreground
EOF
            exit 0
            ;;
        *)
            echo "未知选项: $1，使用 --help 查看帮助"
            exit 1
            ;;
    esac
done

# ==============================================================================
# 参数校验
# ==============================================================================
if [[ ${#GRAPH_CONFIGS[@]} -eq 0 ]]; then
    echo "错误: 必须指定 --graph-config（可重复指定以加载多张图）" >&2
    echo "使用 --help 查看帮助" >&2
    exit 1
fi
if [[ -z "${RESOURCE_CONFIG}" ]]; then
    echo "错误: 必须指定 --resource-config" >&2
    echo "使用 --help 查看帮助" >&2
    exit 1
fi

# ==============================================================================


# ==============================================================================
# 1. 激活 Python 环境
# ==============================================================================
if [ "${OMNI_FLOW_USE_FLUENTLLM:-0}" = "1" ]; then
    source omni_flow/deploy/create_env_fluentllm.sh
    export OMNI_FLOW_USE_FLUENTLLM=1
else
    source omni_flow/deploy/create_env.sh
fi

# 将注册的本地 sglang 子模块注入 PYTHONPATH。fluentllm 与
# megatron-mlp 是迁移参考 checkout，不得仅因目录存在就进入模型运行闭包。
# legacy 部署必须通过对应显式开关选择它们。
_PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "${_PROJ_ROOT}/omni_flow/deploy/llm_runtime_paths.sh" || exit 1
if [[ "${OMNI_FLOW_ENABLE_MEGATRON_MLP:-0}" == "1" ]]; then
    _OMNI_FLOW_RUNTIME_PY_PATHS+=("${_PROJ_ROOT}/megatron-mlp")
fi
for _extra_py_path in "${_OMNI_FLOW_RUNTIME_PY_PATHS[@]}"; do
    if [[ -d "${_extra_py_path}" ]]; then
        export PYTHONPATH="${_extra_py_path}:${PYTHONPATH}"
    fi
done

# ==============================================================================
# 2. Redis ownership is resolved by the launcher on the actual resource nodes.
# ==============================================================================
# 2. 清理旧的相关进程（逻辑抽到 cleanup_stale.sh，供各 start 脚本复用）
# ==============================================================================
source "${SCRIPT_DIR}/cleanup_stale.sh"
omni_flow_cleanup_stale "${PROJECT_ROOT}"

# ==============================================================================
# 3. 构建 omni-flow serve 参数
# ==============================================================================
SERVE_ARGS=()
for _gc in "${GRAPH_CONFIGS[@]}"; do
    SERVE_ARGS+=("--graph-config" "${_gc}")
done
SERVE_ARGS+=(
    "--resource-config" "${RESOURCE_CONFIG}"
    "${REDIS_MODE_ARGS[@]}"
    "--redis-host"      "${REDIS_HOST}"
    "--redis-port"      "${REDIS_PORT}"
    "--wait-timeout"    "${WAIT_TIMEOUT}"
)
[[ -n "${CONFIG_PATH}" ]]     && SERVE_ARGS+=("--config-path"   "${CONFIG_PATH}")
[[ -n "${REDIS_PASSWORD}" ]]  && SERVE_ARGS+=("--redis-password" "${REDIS_PASSWORD}")
[[ -n "${RESOURCE_GROUP}" ]]  && SERVE_ARGS+=("--resource-group" "${RESOURCE_GROUP}")
[[ -n "${RAY_ADDRESS}" ]]     && SERVE_ARGS+=("--ray-address"    "${RAY_ADDRESS}")
[[ "${ENABLE_RESOURCE_CONVERSION}" == "1" ]] && SERVE_ARGS+=("--enable-resource-conversion")
[[ -n "${DEPLOYMENT_ID}" ]]   && SERVE_ARGS+=("--deployment-id" "${DEPLOYMENT_ID}")
[[ -n "${MODEL_VERSION}" ]]   && SERVE_ARGS+=("--model-version" "${MODEL_VERSION}")
[[ -n "${SERVICE_VERSION}" ]] && SERVE_ARGS+=("--service-version" "${SERVICE_VERSION}")

if [[ "${MODE}" == "foreground" ]]; then
    SERVE_ARGS+=("--no-daemon")
else
    SERVE_ARGS+=("--daemon")
fi

# ==============================================================================
# 4. 启动服务
# ==============================================================================
echo ""
echo "==== 启动 Omni-flow 服务 ===="
echo "  Graph config(s): ${GRAPH_CONFIGS[*]}"
echo "  Resource config: ${RESOURCE_CONFIG}"
[[ -n "${CONFIG_PATH}" ]] && echo "  Config path:     ${CONFIG_PATH}"
if (( ${#REDIS_MODE_ARGS[@]} > 0 )); then
    echo "  Redis:           ${REDIS_MODE_ARGS[*]} (fallback=${REDIS_HOST}:${REDIS_PORT})"
else
    echo "  Redis:           ${REDIS_HOST}:${REDIS_PORT}"
fi
echo "  Ray:             ${RAY_ADDRESS:-单机自动模式}"
echo "  Mode:            ${MODE}"
[[ -n "${RESOURCE_GROUP}" ]] && echo "  Resource group:  ${RESOURCE_GROUP}"
echo ""

if [[ "${MODE}" == "foreground" ]]; then
    exec "${PYTHON:-python}" -m omni_flow.deploy.launch.cli serve "${SERVE_ARGS[@]}"
else
    "${PYTHON:-python}" -m omni_flow.deploy.launch.cli serve "${SERVE_ARGS[@]}"

    # ==========================================================================
    # 5. daemon 模式下打印操作提示
    # ==========================================================================
    echo ""
    echo "✅ 服务已在后台启动"
    echo ""
    echo "常用命令："
    echo "  查看状态:  bash $0 --status"
    echo "  停止服务:  bash $0 --stop"
    LOG_FILE=$(${PYTHON:-python} -c "
from omni_flow.deploy.launch.daemon import get_daemon_status
print(get_daemon_status()['log_file'])
" 2>/dev/null || echo "（日志路径获取失败，请手动查看 /tmp/omni-flow/）")
    echo "  查看日志:  tail -f ${LOG_FILE}"
fi
