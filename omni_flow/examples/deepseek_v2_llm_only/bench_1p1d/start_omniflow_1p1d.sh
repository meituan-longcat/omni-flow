#!/bin/bash
# omni-flow 1P1D 启动薄包装: 复用 start_pd_1node.sh, 只做日志重定向。
# 用法:
#   bash start_omniflow_1p1d.sh          # 前台启动
#   bash start_omniflow_1p1d.sh --debug  # DEBUG 日志级别启动(所有 DEBUG)
#   bash start_omniflow_1p1d.sh --dataflow  # 只开 omni_flow.dataflow.* 业务详细日志
#   bash start_omniflow_1p1d.sh --stop   # 停止
#   bash start_omniflow_1p1d.sh --status # 查看状态

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${PROJECT_ROOT}"

export OMNI_FLOW_IB_DEVICE="${OMNI_FLOW_IB_DEVICE:-mlx5_7}"
export LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/logs/omniflow_1p1d.log}"
mkdir -p "$(dirname "${LOG_FILE}")"

echo "==== [omniflow] MODEL_ROOT=${OMNI_FLOW_MODEL_ROOT}"
echo "==== [omniflow] IB_DEVICE=${OMNI_FLOW_IB_DEVICE}"
echo "==== [omniflow] LOG_FILE=${LOG_FILE}"

# --debug 由下游 start_pd_1node.sh 统一识别并剥离
exec bash omni_flow/examples/deepseek_v2_llm_only/start_pd_1node.sh "$@"
