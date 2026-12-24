#!/bin/bash
# ==============================================================================
# Omni-Flow Redis 启动脚本
# ==============================================================================
# 功能：启动 Redis 服务器，供分布式 MetaManager / ServiceRegistry 使用
#
# 使用方式：
#   1. 本地 Redis：  ./start_discovery.sh
#   2. Docker Redis: ./start_discovery.sh --docker
#   3. 自定义端口：  ./start_discovery.sh --port 6380
#   4. 指定数据目录：./start_discovery.sh --dir /data/redis
#
# 环境变量（可选）：
#   REDIS_PORT       - Redis 监听端口（默认 6379）
#   REDIS_PASSWORD   - Redis 密码（默认无密码）
#   REDIS_BIND       - 监听地址（默认 127.0.0.1）
#   REDIS_DATA_DIR   - 数据持久化目录（默认 ./redis_data）
#   REDIS_MAX_MEMORY - 最大内存限制，如 "2gb"（默认不限制）
# ==============================================================================
set -e
. "$(dirname "${BASH_SOURCE[0]}")/version.sh"
SCRIPT_DIR="${OMNI_FLOW_PROJECT_ROOT:?}/omni_flow/deploy"
bash "${SCRIPT_DIR}/create_env.sh"

# Discover the shared installation produced by install_redis.sh. Keeping this
# here means callers do not have to modify PATH or LD_LIBRARY_PATH themselves.
# Match the shared image installation path used by docker/install_redis.sh.
REDIS_HOME="${OMNI_FLOW_REDIS_HOME:-/opt/omni-flow/redis}"
if [[ -x "${REDIS_HOME}/usr/bin/redis-server" ]]; then
    export PATH="${REDIS_HOME}/usr/bin:${PATH}"
    export LD_LIBRARY_PATH="${REDIS_HOME}/usr/lib/x86_64-linux-gnu:${REDIS_HOME}/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    export LUA_CPATH="${REDIS_HOME}/usr/lib/x86_64-linux-gnu/lua/5.1/?.so;${REDIS_HOME}/usr/lib/aarch64-linux-gnu/lua/5.1/?.so;;"
fi
# 默认配置
REDIS_PORT="${REDIS_PORT:-6379}"
REDIS_PASSWORD="${REDIS_PASSWORD:-}"
REDIS_BIND="${REDIS_BIND:-127.0.0.1}"
REDIS_DATA_DIR="${REDIS_DATA_DIR:-/tmp/omni_flow_redis}"
REDIS_MAX_MEMORY="${REDIS_MAX_MEMORY:-}"
USE_DOCKER=false

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case "$1" in
        --docker)
            USE_DOCKER=true
            shift
            ;;
        --port)
            REDIS_PORT="$2"
            shift 2
            ;;
        --password)
            REDIS_PASSWORD="$2"
            shift 2
            ;;
        --bind)
            REDIS_BIND="$2"
            shift 2
            ;;
        --dir)
            REDIS_DATA_DIR="$2"
            shift 2
            ;;
        --max-memory)
            REDIS_MAX_MEMORY="$2"
            shift 2
            ;;
        -h|--help)
            cat << EOF
用法: $0 [选项]

选项:
  --docker              使用 Docker 容器运行 Redis（需要 Docker 环境）
  --port PORT           Redis 监听端口（默认 6379）
  --password PASSWORD   设置 Redis 密码（默认无密码）
  --bind ADDRESS        监听地址（默认 127.0.0.1）
  --dir DIR             数据持久化目录（默认 ./redis_data）
  --max-memory SIZE     最大内存限制，如 "2gb"（默认不限制）
  -h, --help            显示此帮助信息

环境变量:
  REDIS_PORT            同 --port
  REDIS_PASSWORD        同 --password
  REDIS_BIND            同 --bind
  REDIS_DATA_DIR        同 --dir
  REDIS_MAX_MEMORY      同 --max-memory

示例:
  # 本地启动，默认配置
  $0

  # Docker 启动，自定义端口和密码
  $0 --docker --port 6380 --password mypassword

  # 本地启动，限制内存 4GB
  $0 --max-memory 4gb --dir /data/redis
EOF
            exit 0
            ;;
        *)
            echo "未知选项: $1"
            echo "使用 --help 查看帮助"
            exit 1
            ;;
    esac
done

case "${REDIS_BIND}" in
    127.0.0.1|localhost|::1) ;;
    *)
        if [[ -z "${REDIS_PASSWORD}" ]]; then
            echo "错误: Redis 监听非本地地址时必须配置密码。" >&2
            exit 1
        fi
        ;;
esac

case "${REDIS_BIND}" in
    0.0.0.0|::|localhost) REDIS_CONNECT_HOST="127.0.0.1" ;;
    *) REDIS_CONNECT_HOST="${REDIS_BIND}" ;;
esac
if [[ "${REDIS_DATA_DIR}" != /* ]]; then
    REDIS_DATA_DIR="$(pwd)/${REDIS_DATA_DIR}"
fi
mkdir -p "${REDIS_DATA_DIR}"

# ==============================================================================
# 1. Docker 模式
# ==============================================================================
if [ "$USE_DOCKER" = true ]; then
    echo "==== 使用 Docker 启动 Redis ===="

    # 检查 Docker 是否可用
    if ! command -v docker &> /dev/null; then
        echo "错误: 未找到 Docker 命令，请先安装 Docker"
        exit 1
    fi

    CONTAINER_NAME="omni-flow-redis"

    # 停止并删除旧容器（如果存在）
    if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        echo "错误: 容器 ${CONTAINER_NAME} 已存在；拒绝替换共享 Redis 容器" >&2
        exit 1
    fi

    # 使用数组保留参数边界，避免密码或路径中的 shell 字符被二次解释。
    DOCKER_BIND="${REDIS_BIND}"
    [[ "${DOCKER_BIND}" == "localhost" ]] && DOCKER_BIND="127.0.0.1"
    if [[ "${DOCKER_BIND}" == *:* ]]; then
        DOCKER_PUBLISH="[${DOCKER_BIND}]:${REDIS_PORT}:6379"
    else
        DOCKER_PUBLISH="${DOCKER_BIND}:${REDIS_PORT}:6379"
    fi
    DOCKER_CMD=(
        docker run -d --name "${CONTAINER_NAME}"
        -p "${DOCKER_PUBLISH}"
        -v "${REDIS_DATA_DIR}:/data"
        --restart unless-stopped
    )

    # 构建 Redis 配置参数
    REDIS_ARGS=()
    if [ -n "$REDIS_PASSWORD" ]; then
        REDIS_ARGS+=(--requirepass "${REDIS_PASSWORD}")
    fi
    if [ -n "$REDIS_MAX_MEMORY" ]; then
        REDIS_ARGS+=(--maxmemory "${REDIS_MAX_MEMORY}")
        REDIS_ARGS+=(--maxmemory-policy noeviction)
    fi
    REDIS_ARGS+=(--save 60 1000)  # RDB: 60秒内有1000次写入则持久化
    REDIS_ARGS+=(--appendonly yes)  # AOF 持久化

    # 启动容器
    echo "启动 Redis 容器..."
    "${DOCKER_CMD[@]}" "redis:${REDIS_VERSION}-alpine" "${REDIS_ARGS[@]}"

    # 等待容器启动
    sleep 2

    # 检查容器状态
    if docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        echo ""
        echo "✅ Redis 容器启动成功！"
        echo ""
        echo "连接信息："
        echo "  主机: ${REDIS_CONNECT_HOST}"
        echo "  端口: ${REDIS_PORT}"
        if [ -n "$REDIS_PASSWORD" ]; then echo "  认证: 已启用"; fi
        echo "  数据目录: ${REDIS_DATA_DIR}"
        echo ""
        echo "查看日志: docker logs -f ${CONTAINER_NAME}"
        echo "停止容器: docker stop ${CONTAINER_NAME}"
        echo "删除容器: docker rm ${CONTAINER_NAME}"
    else
        echo "❌ Redis 容器启动失败，请检查 Docker 日志"
        docker logs "${CONTAINER_NAME}" 2>&1 | tail -20
        exit 1
    fi

# ==============================================================================
# 2. 本地模式
# ==============================================================================
else
    echo "==== 使用本地 Redis 服务器 ===="

    # 检查 Redis 是否已安装
    if ! command -v redis-server &> /dev/null; then
        # 遍历常见 Python 版本的 redis-server 包目录查找二进制文件
        REDIS_SERVER_BIN=""
        for _py_pkg_dir in \
            "${HOME}/.local/lib/python3.9/site-packages/redis_server/bin" \
            "${HOME}/.local/lib/python3.10/site-packages/redis_server/bin" \
            "${HOME}/.local/lib/python3.11/site-packages/redis_server/bin" \
            "${HOME}/myenv/lib/python3.11/site-packages/redis_server/bin"; do
            if [[ -x "${_py_pkg_dir}/redis-server" ]]; then
                REDIS_SERVER_BIN="${_py_pkg_dir}/redis-server"
                break
            fi
        done
        # fallback：通过 python3 -c import 查找（兼容旧方式）
        if [[ -z "${REDIS_SERVER_BIN}" ]]; then
            REDIS_SERVER_BIN=$(python3 -c "import redis_server; print(redis_server.REDIS_SERVER_PATH)" 2>/dev/null || true)
        fi
        if [ -n "$REDIS_SERVER_BIN" ] && [ -x "$REDIS_SERVER_BIN" ]; then
            echo "使用 Python redis_server 包中的 redis-server: ${REDIS_SERVER_BIN}"
            # 将目录加入 PATH（同时让 redis-cli 也可用）
            _BIN_DIR="$(dirname "${REDIS_SERVER_BIN}")"
            export PATH="${_BIN_DIR}:${PATH}"
            # 创建软链接到用户 bin 目录，方便后续直接调用
            mkdir -p ~/bin
            ln -sf "$REDIS_SERVER_BIN" ~/bin/redis-server
            [[ -x "${_BIN_DIR}/redis-cli" ]] && ln -sf "${_BIN_DIR}/redis-cli" ~/bin/redis-cli || true
        else
            echo "错误: 未找到 redis-server 命令"
            echo ""
            echo "请先安装 Redis："
            echo "  bash ${SCRIPT_DIR}/../../docker/install_redis.sh"
            echo "  Ubuntu/Debian: sudo apt-get install redis-server"
            echo "  CentOS/RHEL:   sudo yum install redis"
            echo "  macOS:         brew install redis"
            echo ""
            echo "或使用 Docker 模式: $0 --docker"
            exit 1
        fi
    fi

    # 杀掉旧的 Redis 进程（谨慎：只杀掉监听相同端口的）
    echo "检查旧的 Redis 进程（端口 ${REDIS_PORT}）..."
    # 优先用 ss（速度快，不扫描挂载点），其次 fuser，最后带超时的 lsof 兜底
    # 注意：lsof 在 NFS/网络文件系统挂载环境下会长时间卡住，故不作首选
    REDIS_PID=""
    if command -v ss &>/dev/null; then
        REDIS_PID=$(ss -tlnp "sport = :${REDIS_PORT}" 2>/dev/null \
            | awk 'NR>1 {match($0, /pid=([0-9]+)/, a); if (a[1]) print a[1]}' \
            | head -1)
    fi
    if [ -z "$REDIS_PID" ] && command -v fuser &>/dev/null; then
        REDIS_PID=$(fuser "${REDIS_PORT}/tcp" 2>/dev/null | awk '{print $1}' | head -1)
    fi
    if [ -z "$REDIS_PID" ]; then
        # lsof 兜底，加 5 秒超时防止卡住
        REDIS_PID=$(timeout 5 lsof -ti ":${REDIS_PORT}" 2>/dev/null | head -1 || true)
    fi
    if [ -n "$REDIS_PID" ]; then
        echo "错误: 端口 ${REDIS_PORT} 已被占用，拒绝停止未知进程 PID=${REDIS_PID}" >&2
        exit 1
    fi

    # 生成临时配置文件
    REDIS_CONF="${REDIS_DATA_DIR}/redis.conf"
    cat > "${REDIS_CONF}" << EOF
# Omni-Flow Redis 配置（自动生成）
port ${REDIS_PORT}
dir ${REDIS_DATA_DIR}
daemonize yes
supervised no
pidfile ${REDIS_DATA_DIR}/redis.pid
logfile ${REDIS_DATA_DIR}/redis.log
loglevel notice

# 持久化
save 60 1000
appendonly yes
appendfilename "appendonly.aof"

# 持久化（在网络文件系统上禁用 AOF，避免 "No such file or directory" 错误）
# save ""
# appendonly no

# 网络
# 默认仅监听 loopback。多机部署必须显式设置 REDIS_BIND，并配置密码。
bind ${REDIS_BIND}
protected-mode yes
timeout 0
tcp-keepalive 300

EOF
    chmod 600 "${REDIS_CONF}"

    # 添加密码配置
    if [ -n "$REDIS_PASSWORD" ]; then
        echo "requirepass ${REDIS_PASSWORD}" >> "${REDIS_CONF}"
    fi

    # 添加内存限制
    if [ -n "$REDIS_MAX_MEMORY" ]; then
        cat >> "${REDIS_CONF}" << EOF
maxmemory ${REDIS_MAX_MEMORY}
maxmemory-policy noeviction
EOF
    fi

    # 启动 Redis
    echo "启动 Redis 服务器..."
    echo "配置文件: ${REDIS_CONF}"
    "${PYTHON:-python3}" -m omni_flow.utils.redis_management server "${REDIS_CONF}"

    # Redis daemonize 后由 pidfile 获取真实服务 PID，并用 PING 验证服务可用。
    REDIS_PID=""
    REDIS_READY=false
    for _attempt in {1..30}; do
        if [[ -s "${REDIS_DATA_DIR}/redis.pid" ]]; then
            REDIS_PID="$(<"${REDIS_DATA_DIR}/redis.pid")"
        fi
        if [[ -n "${REDIS_PASSWORD}" ]]; then
            if REDISCLI_AUTH="${REDIS_PASSWORD}" "${PYTHON:-python3}" -m omni_flow.utils.redis_management client -h "${REDIS_CONNECT_HOST}" -p "${REDIS_PORT}" ping 2>/dev/null | grep -q '^PONG$'; then
                if [[ -n "${REDIS_PID}" ]] && kill -0 "${REDIS_PID}" 2>/dev/null; then
                    REDIS_READY=true
                    break
                fi
            fi
        elif "${PYTHON:-python3}" -m omni_flow.utils.redis_management client -h "${REDIS_CONNECT_HOST}" -p "${REDIS_PORT}" ping 2>/dev/null | grep -q '^PONG$'; then
            if [[ -n "${REDIS_PID}" ]] && kill -0 "${REDIS_PID}" 2>/dev/null; then
                REDIS_READY=true
                break
            fi
        fi
        sleep 0.2
    done

    if [[ "${REDIS_READY}" == true && -n "${REDIS_PID}" ]] && kill -0 "$REDIS_PID" 2>/dev/null; then
        echo ""
        echo "✅ Redis 服务器启动成功！"
        echo ""
        echo "连接信息："
        echo "  主机: ${REDIS_CONNECT_HOST}"
        echo "  端口: ${REDIS_PORT}"
        if [ -n "$REDIS_PASSWORD" ]; then echo "  认证: 已启用"; fi
        echo "  PID: ${REDIS_PID}"
        echo "  数据目录: ${REDIS_DATA_DIR}"
        echo "  日志文件: ${REDIS_DATA_DIR}/redis.log"
        echo ""
        echo "停止服务: kill ${REDIS_PID}"
        echo "查看日志: tail -f ${REDIS_DATA_DIR}/redis.log"
        echo ""
        echo "测试连接:"
        if [ -n "$REDIS_PASSWORD" ]; then
            echo "  使用 REDISCLI_AUTH 环境变量进行认证"
        else
            echo "  redis-cli -p ${REDIS_PORT} ping"
        fi
    else
        echo "❌ Redis 启动失败，请检查日志："
        cat "${REDIS_DATA_DIR}/redis.log" 2>&1 | tail -20
        exit 1
    fi
fi

echo ""
echo "提示：其他服务需要配置 Redis 连接参数："
echo "  --redis-host ${REDIS_CONNECT_HOST}"
echo "  --redis-port ${REDIS_PORT}"
if [ -n "$REDIS_PASSWORD" ]; then
    echo "  REDIS_PASSWORD=<configured secret>"
fi
exit 0
