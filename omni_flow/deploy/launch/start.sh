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
RESOURCE_CONFIG=""
CONFIG_PATH=""                  # 应用配置文件路径（config.yaml），内容按角色名切割后传入各 Role
RESOURCE_GROUP=""
REDIS_HOST="${REDIS_HOST:-127.0.0.1}"
REDIS_PORT="${REDIS_PORT:-6379}"
REDIS_PASSWORD="${REDIS_PASSWORD:-}"
RAY_ADDRESS=""                  # 空 = 单机自动（CPU/GPU 自动探测）；非空 = 连接指定 head
WAIT_TIMEOUT=600
MODE="daemon"                   # daemon | foreground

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
  --redis-host HOST             Redis 地址（默认 127.0.0.1，也可用环境变量 REDIS_HOST）
  --redis-port PORT             Redis 端口（默认 6379，也可用环境变量 REDIS_PORT）
  --redis-password PASS         Redis 密码（可选）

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
# 1. 激活 Python 环境（Redis 检测需要 redis-cli，从 Python redis-server 包查找）
# ==============================================================================
if [ "${OMNI_FLOW_USE_FLUENTLLM:-0}" = "1" ]; then
    source omni_flow/deploy/create_env_fluentllm.sh
    export OMNI_FLOW_USE_FLUENTLLM=1
else
    source omni_flow/deploy/create_env.sh
fi

# 将项目内的 Python 子包路径注入 PYTHONPATH
# driver 进程在加载 role_class 时（importlib）需要能找到这些包
_PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
for _extra_py_path in \
    "${_PROJ_ROOT}/fluentllm/python" \
    "${_PROJ_ROOT}/sglang/python"; do
    if [[ -d "${_extra_py_path}" ]]; then
        export PYTHONPATH="${_extra_py_path}:${PYTHONPATH}"
    fi
done

# ==============================================================================
# 2. 启动 Redis（如果尚未运行）
# ==============================================================================
# redis-cli 可能不在系统 PATH，从 Python redis-server 包中自动查找
_REDIS_CLI=$(command -v redis-cli 2>/dev/null \
    || find "${HOME}" -name "redis-cli" -path "*/redis_server/bin/*" -type f 2>/dev/null | head -1 \
    || echo "redis-cli")
# 找到后将其目录加入 PATH（redis-server 同目录，start_redis.sh 也能用）
[[ -x "${_REDIS_CLI}" && "${_REDIS_CLI}" != "redis-cli" ]] \
    && export PATH="$(dirname "${_REDIS_CLI}"):${PATH}"

REDIS_CLI_ARGS="-h ${REDIS_HOST} -p ${REDIS_PORT}"
[[ -n "${REDIS_PASSWORD}" ]] && REDIS_CLI_ARGS="${REDIS_CLI_ARGS} -a ${REDIS_PASSWORD}"

if ${_REDIS_CLI} ${REDIS_CLI_ARGS} ping &>/dev/null 2>&1; then
    echo "==== Redis 已在 ${REDIS_HOST}:${REDIS_PORT} 运行 ===="
else
    echo "==== Redis 未运行 !!!... ===="
    exit 1
fi

# ==============================================================================
# 2. 清理旧的相关进程
# ==============================================================================
echo "==== 清理旧进程 ===="
pgrep -u "$(id -u)" -f "omni_flow.data_flow.memory_manager" \
    | grep -v "^$$"'$' | xargs -r kill -9 || true
pgrep -u "$(id -u)" -f "omni_flow.control_flow.roles.role" \
    | grep -v "^$$"'$' | xargs -r kill -9 || true
# 注意：之前是 `pkill -f sglang` 全字面匹配，会误杀 ray 集群——
# 因为 ray 装在 sglangenv venv 里，gcs_server/raylet/dashboard_agent/各 worker 进程
# 的完整命令行都含 "/sglangenv/" 路径，导致每次 cleanup 把 head/raylet 一起 SIGKILL。
# 改为只匹配真正以 `python ... -m sglang` 方式启动的 SGLang 进程。
pgrep -u "$(id -u)" -f "python.* -m sglang" \
    | grep -v "^$$"'$' | xargs -r kill -9 || true
sleep 1

# ==============================================================================
# 3. 构建 omni-flow serve 参数
# ==============================================================================
SERVE_ARGS=()
for _gc in "${GRAPH_CONFIGS[@]}"; do
    SERVE_ARGS+=("--graph-config" "${_gc}")
done
SERVE_ARGS+=(
    "--resource-config" "${RESOURCE_CONFIG}"
    "--redis-host"      "${REDIS_HOST}"
    "--redis-port"      "${REDIS_PORT}"
    "--wait-timeout"    "${WAIT_TIMEOUT}"
)
[[ -n "${CONFIG_PATH}" ]]     && SERVE_ARGS+=("--config-path"   "${CONFIG_PATH}")
[[ -n "${REDIS_PASSWORD}" ]]  && SERVE_ARGS+=("--redis-password" "${REDIS_PASSWORD}")
[[ -n "${RESOURCE_GROUP}" ]]  && SERVE_ARGS+=("--resource-group" "${RESOURCE_GROUP}")
[[ -n "${RAY_ADDRESS}" ]]     && SERVE_ARGS+=("--ray-address"    "${RAY_ADDRESS}")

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
echo "  Redis:           ${REDIS_HOST}:${REDIS_PORT}"
echo "  Ray:             ${RAY_ADDRESS:-单机自动模式}"
echo "  Mode:            ${MODE}"
[[ -n "${RESOURCE_GROUP}" ]] && echo "  Resource group:  ${RESOURCE_GROUP}"
echo ""

${PYTHON:-python} -m omni_flow.deploy.launch.cli serve "${SERVE_ARGS[@]}"

# ==============================================================================
# 5. daemon 模式下打印操作提示
# ==============================================================================
if [[ "${MODE}" == "daemon" ]]; then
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
