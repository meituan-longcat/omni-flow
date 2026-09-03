#!/bin/bash
# 并发请求调度器：把 request_*.sh 当作单发原语，按参数并行拉起若干个。
#
# 用法
#   bash omni_flow/examples/longcat_next/request/concurrent.sh <type1> [type2] [type3] ...
#
# 支持的 type（对应目录里的 request_*.sh）:
#   text     -> request.sh           (纯文本理解)
#   img      -> request_img.sh       (图像理解)
#   aud      -> request_aud.sh       (音频理解)
#   img_gen  -> request_img_gen.sh   (图像生成)
#   aud_tts  -> request_aud_tts.sh   (音频 TTS)
#   multi    -> request_multi_round.sh (多轮对话)
#
# 每个子请求独立随机 session_id（$$-并发序号-纳秒），互不干扰。
# 各子请求 stdout 前缀 [type#N] 便于识别；exit code 汇总，任一子请求非零 → 整体非零。
#
# 环境变量
#   SHOW_WAIT=1  显示每帧 wait（流式 token 帧）。默认 0，只保留 finish / error /
#                非 JSON 行，避免混合并发时输出爆屏、finish 帧被 wait 淹没。
#
# 示例
#   bash omni_flow/examples/longcat_next/request/concurrent.sh text text text            # 3 个文本并发
#   bash omni_flow/examples/longcat_next/request/concurrent.sh img_gen aud_tts           # 生图 + TTS 并发
#   bash omni_flow/examples/longcat_next/request/concurrent.sh text img aud img_gen aud_tts multi   # 6 种全上
#   SHOW_WAIT=1 bash omni_flow/examples/longcat_next/request/concurrent.sh text          # 需要看完整流式帧

set -u

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_SHOW_WAIT="${SHOW_WAIT:-0}"

# type → 脚本文件名
declare -A _SCRIPT_MAP=(
    [text]="request.sh"
    [img]="request_img.sh"
    [aud]="request_aud.sh"
    [img_gen]="request_img_gen.sh"
    [aud_tts]="request_aud_tts.sh"
    [multi]="request_multi_round.sh"
)

_usage() {
    echo "Usage: bash $0 <type1> [type2] ..." >&2
    echo "Types: ${!_SCRIPT_MAP[*]}" >&2
    exit 2
}

if [ "$#" -eq 0 ]; then
    _usage
fi

# 校验所有 type
for t in "$@"; do
    if [ -z "${_SCRIPT_MAP[$t]:-}" ]; then
        echo "[concurrent.sh] unknown type: $t" >&2
        _usage
    fi
done

echo "[concurrent.sh] launching $# concurrent requests: $*"

_pids=()
_types=()
_idx=0
for t in "$@"; do
    _idx=$((_idx + 1))
    _script="${_SCRIPT_DIR}/${_SCRIPT_MAP[$t]}"
    _tag="${t}#${_idx}"
    # 每个子请求独占 session_id，避免不同并发共用 session 干扰状态。
    # 组合：type-pid-idx-ns-rand16
    #   - $$ (父 shell PID) 区分不同 concurrent.sh 调用（PID 复用有小概率碰撞，故仍需 rand）
    #   - _idx 保证本次调用内部同 type 多并发不撞
    #   - date +%s%N 纳秒时间戳（bash for 循环两个 iter 间隔通常 > 1μs，几乎不重复）
    #   - $RANDOM 0-32767 抗 PID/时间同时重合的极端场景
    _sid="${t}-${$}-${_idx}-$(date +%s%N)-${RANDOM}"
    # 子 shell 里 export SESSION_ID，让 request_*.sh 里 `${SESSION_ID:-...}` 拾取
    (
        export SESSION_ID="${_sid}"
        # 子输出前缀 [tag]；stderr 也走同一条 pipeline。
        # SHOW_WAIT=0（默认）过滤掉 `"kind": "wait"` 流式帧，避免混合并发时
        # finish 帧被淹没。SHOW_WAIT=1 时全量透传。
        if [ "${_SHOW_WAIT}" = "1" ]; then
            bash "${_script}" 2>&1 | sed "s|^|[${_tag}] |"
        else
            bash "${_script}" 2>&1 | grep -v '"kind": "wait"' | sed "s|^|[${_tag}] |"
        fi
        exit "${PIPESTATUS[0]}"
    ) &
    _pids+=("$!")
    _types+=("${_tag}")
done

# 等所有子进程，收集 exit code
_fail=0
for i in "${!_pids[@]}"; do
    _pid="${_pids[$i]}"
    _tag="${_types[$i]}"
    if wait "${_pid}"; then
        echo "[concurrent.sh] ${_tag} OK"
    else
        _rc=$?
        echo "[concurrent.sh] ${_tag} FAILED (exit=${_rc})" >&2
        _fail=1
    fi
done

if [ "${_fail}" -ne 0 ]; then
    echo "[concurrent.sh] some requests failed" >&2
    exit 1
fi
echo "[concurrent.sh] all ${#_pids[@]} requests OK"
