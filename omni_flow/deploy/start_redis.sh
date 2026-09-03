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
#   REDIS_DATA_DIR   - 数据持久化目录（默认 ./redis_data）
#   REDIS_MAX_MEMORY - 最大内存限制，如 "2gb"（默认不限制）
# ==============================================================================
set -e
bash omni_flow/deploy/create_env.sh
# 默认配置
REDIS_PORT="${REDIS_PORT:-6379}"
REDIS_PASSWORD="${REDIS_PASSWORD:-}"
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
  --dir DIR             数据持久化目录（默认 ./redis_data）
  --max-memory SIZE     最大内存限制，如 "2gb"（默认不限制）
  -h, --help            显示此帮助信息

环境变量:
  REDIS_PORT            同 --port
  REDIS_PASSWORD        同 --password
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
        echo "停止并删除旧容器 ${CONTAINER_NAME}..."
        docker stop "${CONTAINER_NAME}" 2>/dev/null || true
        docker rm "${CONTAINER_NAME}" 2>/dev/null || true
        sleep 1
    fi
    
    # 构建 Docker 启动命令
    DOCKER_CMD="docker run -d --name ${CONTAINER_NAME}"
    DOCKER_CMD="${DOCKER_CMD} -p ${REDIS_PORT}:6379"
    DOCKER_CMD="${DOCKER_CMD} -v ${REDIS_DATA_DIR}:/data"
    DOCKER_CMD="${DOCKER_CMD} --restart unless-stopped"
    
    # 构建 Redis 配置参数
    REDIS_ARGS=""
    if [ -n "$REDIS_PASSWORD" ]; then
        REDIS_ARGS="${REDIS_ARGS} --requirepass ${REDIS_PASSWORD}"
    fi
    if [ -n "$REDIS_MAX_MEMORY" ]; then
        REDIS_ARGS="${REDIS_ARGS} --maxmemory ${REDIS_MAX_MEMORY}"
        REDIS_ARGS="${REDIS_ARGS} --maxmemory-policy allkeys-lru"
    fi
    REDIS_ARGS="${REDIS_ARGS} --save 60 1000"  # RDB: 60秒内有1000次写入则持久化
    REDIS_ARGS="${REDIS_ARGS} --appendonly yes"  # AOF 持久化
    
    # 启动容器
    echo "启动 Redis 容器..."
    echo "命令: ${DOCKER_CMD} redis:7-alpine ${REDIS_ARGS}"
    eval "${DOCKER_CMD} redis:7-alpine ${REDIS_ARGS}"
    
    # 等待容器启动
    sleep 2
    
    # 检查容器状态
    if docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        echo ""
        echo "✅ Redis 容器启动成功！"
        echo ""
        echo "连接信息："
        echo "  主机: 127.0.0.1"
        echo "  端口: ${REDIS_PORT}"
        if [ -n "$REDIS_PASSWORD" ]; then echo "  密码: ${REDIS_PASSWORD}"; fi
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
            echo "  pip install redis-server -i http://pypi.sankuai.com/simple --trusted-host pypi.sankuai.com"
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
        echo "发现旧进程 PID=${REDIS_PID}，正在终止..."
        kill -TERM "$REDIS_PID" 2>/dev/null || true
        sleep 1
        # 强制杀掉
        if kill -0 "$REDIS_PID" 2>/dev/null; then
            kill -9 "$REDIS_PID" 2>/dev/null || true
        fi
    fi
    
    # 创建数据目录（使用绝对路径，避免 Redis 找不到相对路径）
    REDIS_DATA_DIR="$(cd "$(dirname "${REDIS_DATA_DIR}")" 2>/dev/null && pwd)/$(basename "${REDIS_DATA_DIR}")" || REDIS_DATA_DIR="$(pwd)/${REDIS_DATA_DIR}"
    mkdir -p "${REDIS_DATA_DIR}"
    
    # 生成临时配置文件
    REDIS_CONF="${REDIS_DATA_DIR}/redis.conf"
    cat > "${REDIS_CONF}" << EOF
# Omni-Flow Redis 配置（自动生成）
port ${REDIS_PORT}
dir ${REDIS_DATA_DIR}
daemonize no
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
# bind 0.0.0.0 表示监听所有网卡，允许来自其他机器的连接
# 如需限制只允许特定 IP 段访问，请改为具体 IP，如：bind 192.168.1.100
bind 0.0.0.0
# protected-mode 仅在 bind 127.0.0.1 且无密码时才有意义，
# 开放外部访问时需关闭，否则 Redis 会拒绝远程连接
protected-mode no
timeout 0
tcp-keepalive 300

EOF
    
    # 添加密码配置
    if [ -n "$REDIS_PASSWORD" ]; then
        echo "requirepass ${REDIS_PASSWORD}" >> "${REDIS_CONF}"
    fi
    
    # 添加内存限制
    if [ -n "$REDIS_MAX_MEMORY" ]; then
        cat >> "${REDIS_CONF}" << EOF
maxmemory ${REDIS_MAX_MEMORY}
maxmemory-policy allkeys-lru
EOF
    fi
    
    # 启动 Redis
    echo "启动 Redis 服务器..."
    echo "配置文件: ${REDIS_CONF}"
    redis-server "${REDIS_CONF}" &
    REDIS_PID=$!
    
    # 等待启动
    sleep 2
    
    # 检查进程是否存在
    if kill -0 "$REDIS_PID" 2>/dev/null; then
        echo ""
        echo "✅ Redis 服务器启动成功！"
        echo ""
        echo "连接信息："
        echo "  主机: 127.0.0.1"
        echo "  端口: ${REDIS_PORT}"
        if [ -n "$REDIS_PASSWORD" ]; then echo "  密码: ${REDIS_PASSWORD}"; fi
        echo "  PID: ${REDIS_PID}"
        echo "  数据目录: ${REDIS_DATA_DIR}"
        echo "  日志文件: ${REDIS_DATA_DIR}/redis.log"
        echo ""
        echo "停止服务: kill ${REDIS_PID}"
        echo "查看日志: tail -f ${REDIS_DATA_DIR}/redis.log"
        echo ""
        echo "测试连接:"
        if [ -n "$REDIS_PASSWORD" ]; then
            echo "  redis-cli -p ${REDIS_PORT} -a '${REDIS_PASSWORD}' ping"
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
echo "  --redis-host 127.0.0.1"
echo "  --redis-port ${REDIS_PORT}"
if [ -n "$REDIS_PASSWORD" ]; then
    echo "  --redis-password '${REDIS_PASSWORD}'"
fi
exit 0