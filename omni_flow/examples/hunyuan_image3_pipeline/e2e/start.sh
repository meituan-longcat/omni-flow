#!/bin/bash
# ==============================================================================
# HunyuanImage-3 e2e 启动入口（多轮理解 + 多轮生成）。
#
# 四 graph 一起跑：
#   - graph_understand.py: 纯 LLM 理解链路（TI2T）
#   - graph_generate.py:   entry 直发 t2i / ti2i 生图（不走 LLM AR，task=generate）
#   - graph_auto_llm.py:   auto 拆分的 LLM/CoT 阶段（task=auto_split，name=auto_llm）
#   - graph_auto_dit.py:   auto 拆分的 diffusion 阶段（task=auto_split，name=auto_dit）
#                          ——本图为定义图，声明全部 Role / GlobalParameters。
#
# 共享同一组 Role：understanding LLM (TP=2, cards 0-1) + Diffusion
# LLM-backbone (TP=2, cards 2-3) + Vision + Decoder + Entry HTTP。
# 最少 4 张 H20-3e。
# 与 understanding/start.sh 的环境变量约定保持一致：所有参数透传给通用脚本。
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${PROJECT_ROOT}"

# 拆图：各 graph 各自承担一段独立流程，避免靠 inputs_or 多组合 / 信号
# 字段在同一张图内做模式分流。framework 的 multi-graph 一致性校验允许
# 同名 interface 跨图共用（视为同一 backend handler）。
GRAPH_CONFIG_UNDERSTAND="omni_flow/examples/hunyuan_image3_pipeline/e2e/graph_understand.py"
GRAPH_CONFIG_GENERATE="omni_flow/examples/hunyuan_image3_pipeline/e2e/graph_generate.py"
# auto 拆分（task=auto_split）：LLM/CoT 阶段 (auto_llm) + diffusion 阶段 (auto_dit)，
# 由 entry 两步派发。graph_auto_dit.py 为定义图，声明全部 Role / GlobalParameters。
GRAPH_CONFIG_AUTO_LLM="omni_flow/examples/hunyuan_image3_pipeline/e2e/graph_auto_llm.py"
GRAPH_CONFIG_AUTO_DIT="omni_flow/examples/hunyuan_image3_pipeline/e2e/graph_auto_dit.py"
RESOURCE_CONFIG="omni_flow/examples/hunyuan_image3_pipeline/e2e/resource.yaml"
CONFIG_PATH="omni_flow/examples/hunyuan_image3_pipeline/e2e/config.yaml"

echo "==== 初始化 Python 环境（注入 omni-flow/sglang fork 到 PYTHONPATH 最前） ===="
source omni_flow/deploy/create_env.sh

echo "==== 检查 sglang 实际加载路径 ===="
python3 - <<'PY'
import sglang
print(f"[sglang] file    : {sglang.__file__}")
print(f"[sglang] version : {sglang.__version__}")
PY

LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/omni_flow.log}"
echo "==== 日志文件 ===="
echo "${LOG_FILE}"

# 共享内存前缀（多用户隔离）
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"

# daemon/worker 日志和 PID 目录
export OMNI_FLOW_LOG_DIR="${OMNI_FLOW_LOG_DIR:-${HOME}/.omni-flow/log}"

# launcher 的 worker-ready 等待超时（hdfs FUSE 顺序读 158G 权重 ~15min）
export OMNI_FLOW_WORKER_READY_TIMEOUT="${OMNI_FLOW_WORKER_READY_TIMEOUT:-1800}"

# Hunyuan 模型路径（默认本地权重 /tmp/hunyuan-image3-local，外部可覆盖）
export OMNI_FLOW_HUNYUAN3_MODEL_ROOT="${OMNI_FLOW_HUNYUAN3_MODEL_ROOT:-${PROJECT_ROOT}/HunyuanImage-3-Instruct}"
export OMNI_FLOW_IB_DEVICE="${OMNI_FLOW_IB_DEVICE:-mlx5_0}"

# diffusion 自起 sglang Engine 用的 caching-allocator hint（与 image_generate
# 一致，allow expandable segments，避免 fragmented 池子拒绝大块 attention 分配）
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# 关掉 sglang 的 TP "显存不均衡" 检查（init_torch_distributed 里
# pre_model_load_memory < local_gpu_memory*0.9 就 raise）。本 e2e 是 llm /
# diffusion / vae 同卡 co-locate 的多进程部署，各进程启动/分配时序不对齐，
# 建 TP 通信时各卡空闲显存本就不严格均衡，该检查会偶发误报 RuntimeError
# "The memory capacity is unbalanced" 导致启动崩。设 0 后只 warning 不 raise。
export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK="${SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK:-0}"

# E2E TI2I cond image 路径需要 decoder Role 同时加载 VAE encoder 分支（默认
# image_generate 例子只加载 decoder 部分以节省 HBM）。
# 多加 ~1.5GB HBM/卡用于 encoder.* 权重；提供 encode_cond_image RPC。
export OMNI_FLOW_HUNYUAN3_VAE_WITH_ENCODER="${OMNI_FLOW_HUNYUAN3_VAE_WITH_ENCODER:-1}"

# mRoPE 2D 位置编码（与 understanding/start.sh 一致）
export OMNI_FLOW_HUNYUAN_MROPE="${OMNI_FLOW_HUNYUAN_MROPE:-1}"

# vision/vae encode 跨请求 LRU 缓存（默认开）。底层 tmp_buffer_memory_pool 的
# 缓存块保留判定已修复（按 offset->key 反向表，零拷贝下游 cache-less 句柄 free
# 不再误释放仍活的缓存块）。如需排查可 export OMNI_FLOW_VISION_ENCODE_CACHE=0。
export OMNI_FLOW_VISION_ENCODE_CACHE="${OMNI_FLOW_VISION_ENCODE_CACHE:-1}"

# cond image VAE encode 走**分块 tiling**（复用 decode 省显存开的 spatial
# tiling），峰值大幅下降、无需为整图 encode 调低 mem_fraction_static，避免
# 同卡 co-locate 多进程显存偏紧导致的启动不均衡报错。代价是 overlap 拼接
# 边界与官方整图 encode 略有差异（latent rel_err ~0.04）。如需严格对齐官方
# 整图 encode，改设 HYI3_VAE_ENCODE_TILE=0（并确保显存足够）。
export HYI3_VAE_ENCODE_TILE="${HYI3_VAE_ENCODE_TILE:-1}"

# decoder Role 写 PNG 的默认目录：e2e/output/（外部可 export 覆盖）。
# 用 SCRIPT_DIR 而不是 ./output，以便 ray actor 不论 cwd 在哪都落到这里。
export OMNI_FLOW_DIFFUSION_OUTPUT_DIR="${OMNI_FLOW_DIFFUSION_OUTPUT_DIR:-${SCRIPT_DIR}/output}"
mkdir -p "${OMNI_FLOW_DIFFUSION_OUTPUT_DIR}"

exec bash omni_flow/deploy/launch/start.sh \
    --graph-config    "${GRAPH_CONFIG_UNDERSTAND}"  \
    --graph-config    "${GRAPH_CONFIG_GENERATE}"  \
    --graph-config    "${GRAPH_CONFIG_AUTO_LLM}"  \
    --graph-config    "${GRAPH_CONFIG_AUTO_DIT}"  \
    --resource-config "${RESOURCE_CONFIG}" \
    --config-path     "${CONFIG_PATH}" \
    --resource-group  e2e_group \
    --redis-host      127.0.0.1 \
    --redis-port      6379 \
    --foreground \
    "$@" > "${LOG_FILE}" 2>&1
