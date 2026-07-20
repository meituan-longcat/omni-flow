#!/bin/bash
# omni-flow 1P1D 两机启动薄包装: 复用 start_pd_2node.sh + start_ray_cluster.sh.
#
# 拓扑:
#   head   (RAY_HEAD_IP, label omni_flow.role=prefill) -- 跑 prefill_group + entry (HTTP 8181)
#   worker (label omni_flow.role=decode)               -- 跑 decode_group
#
# 使用流程:
#   # 1) 在两台机器上 export 共同环境
#   export OMNI_FLOW_MODEL_ROOT=/path/to/DeepSeek-V2-Lite
#   export OMNI_FLOW_IB_DEVICE=mlx5_7      # 视机器改
#   export RAY_HEAD_IP=10.10.10.10         # head 机 IP
#
#   # 2) 起 Ray 集群
#   bash start_omniflow_1p1d_2node.sh ray-head       # 在 head 机跑
#   bash start_omniflow_1p1d_2node.sh ray-worker     # 在 worker 机跑
#
#   # 3) head 机上起 omni-flow (前台 / daemon 由 start_pd_2node.sh 决定)
#   bash start_omniflow_1p1d_2node.sh start          # 只在 head 机执行
#
#   # 4) 停止
#   bash start_omniflow_1p1d_2node.sh stop           # head 机: 停 omni-flow
#   bash start_omniflow_1p1d_2node.sh ray-stop       # 两台机器都执行, 清理 ray
#
#   # 5) 状态
#   bash start_omniflow_1p1d_2node.sh status
#
# 环境变量:
#   OMNI_FLOW_MODEL_ROOT   模型路径 (必填, 透传给 config.yaml)
#   OMNI_FLOW_IB_DEVICE    RDMA NIC, 默认 mlx5_7
#   RAY_HEAD_IP            head 机 IP (worker 加入时必填)
#   RAY_PORT               默认 6380
#   NUM_GPUS               每机 GPU 数, 默认 4 (start_ray_cluster.sh 内部使用)
#   LOG_FILE               omni-flow 主日志, 默认 logs/omniflow_1p1d_2node.log

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
EXAMPLE_DIR="${PROJECT_ROOT}/omni_flow/examples/deepseek_v2_llm_only"

export OMNI_FLOW_IB_DEVICE="${OMNI_FLOW_IB_DEVICE:-mlx5_7}"
export RAY_PORT="${RAY_PORT:-6380}"
export NUM_GPUS="${NUM_GPUS:-4}"

LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "${LOG_DIR}"
export LOG_FILE="${LOG_FILE:-${LOG_DIR}/omniflow_1p1d_2node.log}"

MODE="${1:-}"

if [[ -z "${MODE}" ]]; then
  echo "用法: $0 {ray-head|ray-worker|ray-stop|start|stop|status}" >&2
  exit 1
fi

echo "==== [omniflow-2node] MODE=${MODE}"
echo "==== [omniflow-2node] MODEL_ROOT=${OMNI_FLOW_MODEL_ROOT:-<unset>}"
echo "==== [omniflow-2node] IB_DEVICE=${OMNI_FLOW_IB_DEVICE}"
echo "==== [omniflow-2node] RAY_HEAD_IP=${RAY_HEAD_IP:-<unset>}  RAY_PORT=${RAY_PORT}"
echo "==== [omniflow-2node] LOG_FILE=${LOG_FILE}"

cd "${PROJECT_ROOT}"

case "${MODE}" in
  ray-head)
    exec bash "${EXAMPLE_DIR}/start_ray_cluster.sh" head
    ;;
  ray-worker)
    if [[ -z "${RAY_HEAD_IP:-}" ]]; then
      echo "[error] ray-worker 需要 RAY_HEAD_IP=<head_ip>" >&2
      exit 1
    fi
    exec bash "${EXAMPLE_DIR}/start_ray_cluster.sh" worker
    ;;
  ray-stop)
    exec bash "${EXAMPLE_DIR}/start_ray_cluster.sh" stop
    ;;
  status)
    bash "${EXAMPLE_DIR}/start_ray_cluster.sh" status || true
    exit 0
    ;;
  start)
    if [[ -z "${RAY_HEAD_IP:-}" ]]; then
      echo "[error] start 需要 RAY_HEAD_IP=<head_ip> 来对接 ray 集群" >&2
      exit 1
    fi
    if [[ -z "${OMNI_FLOW_MODEL_ROOT:-}" ]]; then
      echo "[error] 需要 export OMNI_FLOW_MODEL_ROOT=/path/to/model" >&2
      exit 1
    fi
    # start_pd_2node.sh 内部已 exec 到 deploy/launch/start.sh, 透传 --ray-address
    exec bash "${EXAMPLE_DIR}/start_pd_2node.sh" \
      --ray-address "${RAY_HEAD_IP}:${RAY_PORT}"
    ;;
  stop)
    exec bash "${EXAMPLE_DIR}/start_pd_2node.sh" --stop
    ;;
  *)
    echo "未知 MODE: ${MODE}" >&2
    echo "用法: $0 {ray-head|ray-worker|ray-stop|start|stop|status}" >&2
    exit 1
    ;;
esac
