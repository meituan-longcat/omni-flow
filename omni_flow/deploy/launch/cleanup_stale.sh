#!/bin/bash
# ==============================================================================
# Omni-flow 残留进程清理脚本（供各 start 脚本复用）
#
# 职责：清理上一轮启动可能残留、会占用端口/显存/共享内存而阻塞新实例的进程：
#   - MemoryManager 子进程
#   - RoleImpl（Python Ray Actor 内的 role）子进程
#   - 以 `python -m sglang` 启动的 SGLang 进程
#   - tritonserver + triton_python_backend_stub（脚本型 role run_triton.sh 拉起，
#     ray driver 非正常终止时会残留，继续占用 grpc/whale-rpc 端口
#     26384/26381/26382，导致新实例 "Fail to listen 0.0.0.0:26381" 起不来，
#     而崩溃残留的旧 stub 仍 accept 连接却不回包 → 客户端 hang）
#
# 用法：
#   source omni_flow/deploy/launch/cleanup_stale.sh            # 项目路径由脚本自身推导
#   omni_flow_cleanup_stale [PROJECT_ROOT]                     # 显式传入项目根（可选）
#
# 说明：
#   - 只清理当前用户（id -u）自己的进程，不动共享机上其它人的进程。
#   - tritonserver / stub 用 PROJECT_ROOT 限定命令行匹配，避免误杀同机上其它
#     无关的 tritonserver。
# ==============================================================================

omni_flow_cleanup_stale() {
    # CI owns the processes it starts; other runs may share this Unix user.
    if [[ "${OMNI_FLOW_SKIP_STALE_CLEANUP:-0}" == "1" ]]; then
        return 0
    fi

    # 项目根：优先用参数，其次按本脚本位置推导（launch/ 上溯三级到仓库根）
    local project_root="${1:-}"
    if [[ -z "${project_root}" ]]; then
        project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
    fi

    echo "==== 清理旧进程 ===="

    pgrep -u "$(id -u)" -f "(^|/)omni-data-flow-v2([[:space:]]|$)" \
        | grep -v "^$$"'$' | xargs -r kill -9 || true
    pgrep -u "$(id -u)" -f "omni_flow.control_flow.sdk.role" \
        | grep -v "^$$"'$' | xargs -r kill -9 || true
    # 注意：之前是 `pkill -f sglang` 全字面匹配，会误杀 ray 集群——
    # 因为 ray 装在 sglangenv venv 里，gcs_server/raylet/dashboard_agent/各 worker 进程
    # 的完整命令行都含 "/sglangenv/" 路径，导致每次 cleanup 把 head/raylet 一起 SIGKILL。
    # 改为只匹配真正以 `python ... -m sglang` 方式启动的 SGLang 进程。
    pgrep -u "$(id -u)" -f "python.* -m sglang" \
        | grep -v "^$$"'$' | xargs -r kill -9 || true
    # tritonserver + python backend stub：按 project_root 限定匹配，避免误杀
    # 共享机上其它无关的 tritonserver。
    pgrep -u "$(id -u)" -f "tritonserver.*${project_root}" \
        | grep -v "^$$"'$' | xargs -r kill -9 || true
    pgrep -u "$(id -u)" -f "triton_python_backend_stub.*${project_root}" \
        | grep -v "^$$"'$' | xargs -r kill -9 || true

    sleep 1
}

# 允许直接执行（非 source）：bash cleanup_stale.sh [PROJECT_ROOT]
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    omni_flow_cleanup_stale "$@"
fi
