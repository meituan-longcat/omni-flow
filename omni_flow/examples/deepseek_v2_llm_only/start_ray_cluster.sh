#!/bin/bash
# ==============================================================================
# Ray 集群拉起脚本（两机版）
#
# 用法:
#   # 在 head 机器(10.10.10.10) 上:
#   bash start_ray_cluster.sh head
#
#   # 在 worker 机器(10.238.31.192) 上:
#   bash start_ray_cluster.sh worker
#
#   # 停掉本机的 ray:
#   bash start_ray_cluster.sh stop
#
#   # 查看状态:
#   bash start_ray_cluster.sh status
#
# 可用环境变量覆盖默认值:
#   RAY_HEAD_IP    (worker 加入时必填; head 模式下若不设则自动检测本机 IP)
#   RAY_PORT       (默认 6380, 避开 redis 6379)
#   NUM_GPUS       (默认 4)
# ==============================================================================
set -euo pipefail

RAY_PORT="${RAY_PORT:-6380}"
NUM_GPUS="${NUM_GPUS:-4}"

# 节点 label：resource.yaml 里 group.label_selector 通过这个匹配节点。
# head 跑 prefill_group, worker 跑 decode_group。
RAY_HEAD_LABEL="${RAY_HEAD_LABEL:-omni_flow.role=prefill}"
RAY_WORKER_LABEL="${RAY_WORKER_LABEL:-omni_flow.role=decode}"

ROLE="${1:-}"
if [[ -z "${ROLE}" ]]; then
    echo "用法: $0 {head|worker|stop|status}" >&2
    exit 1
fi

# 复用 omni-flow 项目同款 python 环境
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
if [[ -f "${PROJECT_ROOT}/sglangenv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/sglangenv/bin/activate"
fi

# ray_env_guard 同款保护: 防止 NFS 上的 LD_PRELOAD / PYTHONPATH 把 worker 卡死
# (跟 cli.py 里 ray_env_guard 做的事一致, 这里在外层先剥一遍, 起得稳)
_strip_nfs_from_path() {
    local var="$1"
    local val="${!var:-}"
    [[ -z "${val}" ]] && return
    local IFS=':'
    local out=()
    for p in ${val}; do
        case "${p}" in
            /mnt/*|*dolphinfs*) ;;  # 丢掉
            *) out+=("${p}") ;;
        esac
    done
    export "${var}"="$(IFS=:; echo "${out[*]}")"
}
_strip_nfs_from_path LD_PRELOAD
_strip_nfs_from_path PYTHONPATH

detect_local_ip() {
    # 优先用默认路由出口的 IP(对接外网/对端 IP 都是这条路由),
    # 兜底回退到 hostname -I 第一个非回环地址。
    local ip=""
    ip="$(ip route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src"){print $(i+1); exit}}')"
    if [[ -z "${ip}" ]]; then
        ip="$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -E '^[0-9]+\.' | grep -v '^127\.' | head -n1)"
    fi
        echo "${ip}"
}

# ray 命令行入口: 优先用 venv 里的 ray 脚本; 若该 console-script 缺失
# (uv/pip 重装 venv 时经常不重新生成 entry-point 脚本, 之前就因此报
#  "ray: command not found"), 回退到等价的 `python -m ray.scripts.scripts`
#  (ray 的 entry_points 就是 ray = ray.scripts.scripts:main, 两者完全等价)。
# 这样只要 ray 包可导入, 脚本就能跑, 不依赖易被擦掉的 bin/ray 文件。
if command -v ray >/dev/null 2>&1; then
    RAY_CMD=(ray)
else
    RAY_CMD=(python -m ray.scripts.scripts)
fi
# 新节点统一经 OmniFlow 的公共 Ray 启动入口创建。该入口提供有界的
# object-store 默认值；高级运维仍可直接调用 CLI 显式覆盖。
OMNI_RAY_START_CMD=(python -m omni_flow.deploy.launch.cli start)

case "${ROLE}" in
    head)
        echo "==== 停掉残留 ray ===="
        "${RAY_CMD[@]}" stop || true

        RAY_HEAD_IP="${RAY_HEAD_IP:-$(detect_local_ip)}"
        if [[ -z "${RAY_HEAD_IP}" ]]; then
            echo "无法自动检测本机 IP, 请通过 RAY_HEAD_IP=xxx 显式指定" >&2
            exit 1
        fi
        echo "==== 本机检测 IP: ${RAY_HEAD_IP} ===="

        echo "==== 启动 Ray head: ${RAY_HEAD_IP}:${RAY_PORT} (GPU=${NUM_GPUS}, label=${RAY_HEAD_LABEL}) ===="
        "${OMNI_RAY_START_CMD[@]}" --head \
            --node-ip-address="${RAY_HEAD_IP}" \
            --port="${RAY_PORT}" \
            --num-gpus="${NUM_GPUS}" \
            --labels="${RAY_HEAD_LABEL}" \
            --disable-usage-stats

        echo
        echo "==== Ray head 已启动 ===="
        "${RAY_CMD[@]}" status || true
        echo
        echo "下一步:"
        echo "  1) 在 worker 机器上执行: RAY_HEAD_IP=${RAY_HEAD_IP} bash $0 worker"
        echo "  2) 等 ray status 显示 2 nodes 后, 在 head 机器执行:"
        echo "       bash ${SCRIPT_DIR}/start_pd_2node.sh --ray-address ${RAY_HEAD_IP}:${RAY_PORT}"
        ;;

    worker)
        echo "==== 停掉残留 ray ===="
        "${RAY_CMD[@]}" stop || true

        if [[ -z "${RAY_HEAD_IP:-}" ]]; then
            echo "worker 模式需要 RAY_HEAD_IP=<head_ip> 显式指定" >&2
            exit 1
        fi

        local_ip="$(detect_local_ip)"
        if [[ -z "${local_ip}" ]]; then
            echo "无法自动检测本机 IP" >&2
            exit 1
        fi
        echo "==== 本机检测 IP: ${local_ip} ===="

        echo "==== Join Ray: head=${RAY_HEAD_IP}:${RAY_PORT}, self=${local_ip}, GPU=${NUM_GPUS}, label=${RAY_WORKER_LABEL} ===="
        "${OMNI_RAY_START_CMD[@]}" \
            --address="${RAY_HEAD_IP}:${RAY_PORT}" \
            --node-ip-address="${local_ip}" \
            --num-gpus="${NUM_GPUS}" \
            --labels="${RAY_WORKER_LABEL}" \
            --disable-usage-stats

        echo
        echo "==== Worker 已加入 ===="
        "${RAY_CMD[@]}" status || true
        ;;

    stop)
        echo "==== 停止本机 ray ===="
        "${RAY_CMD[@]}" stop || true
        ;;

    status)
        "${RAY_CMD[@]}" status || true
        ;;

    *)
        echo "未知 ROLE: ${ROLE}" >&2
        echo "用法: $0 {head|worker|stop|status}" >&2
        exit 1
        ;;
esac
