#!/usr/bin/env bash
# 依次跑本目录（omni_flow/data_flow）下所有 test_*.py，每个输出到 <basename>.log。
# 用法（从任意目录）: bash omni_flow/data_flow/run_all_data_flow_tests.sh
set -u

# 脚本所在目录即 data_flow（log 落在这里）；pytest 必须从项目根跑以保证
# `from omni_flow...` 能 import。
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJ_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJ_ROOT"
source sglangenv/bin/activate

# pytest 路径相对仓库根；log 落在 data_flow 目录下
TESTS=(
  omni_flow/data_flow/test_pd_key_alignment.py
  omni_flow/data_flow/test_transfer_engine_pair.py
  omni_flow/data_flow/test_shared_weight_allocator.py
  omni_flow/data_flow/test_memory_manager.py
  omni_flow/data_flow/tmp_buffer_memory_pool/test_memory_pool.py
  omni_flow/data_flow/global_params_memory_pool/test_meta_manager.py
  omni_flow/data_flow/global_params_memory_pool/test_paged_memory.py
  omni_flow/data_flow/global_params_memory_pool/kernels/test_layout_kernels.py
  omni_flow/data_flow/global_params_memory_pool/test_slots_manager.py
  omni_flow/data_flow/global_params_memory_pool/test_global_params_pool.py
)

SUMMARY_LOG="$SCRIPT_DIR/run_all_data_flow_tests.summary.log"
: > "$SUMMARY_LOG"

# 每个测试最长 20 分钟，避免单个 hang 拖死整轮
PER_TEST_TIMEOUT=1200

for tf in "${TESTS[@]}"; do
  base=$(basename "$tf" .py)
  log="$SCRIPT_DIR/${base}.log"
  echo "=== [$(date '+%H:%M:%S')] START $tf -> $log ===" | tee -a "$SUMMARY_LOG"
  t0=$(date +%s)
  timeout "$PER_TEST_TIMEOUT" python -m pytest "$tf" -v -s > "$log" 2>&1
  rc=$?
  t1=$(date +%s)
  dur=$((t1 - t0))
  if [[ $rc -eq 0 ]]; then
    status="PASS"
  elif [[ $rc -eq 5 ]]; then
    # pytest exit 5 = "no tests collected"。当文件用 pytest.skip(
    # allow_module_level=True) 全文 skip 时（script-only 文件），也会出 5。
    # 用 log 末行 "X skipped" 来区分"真的没东西可跑" vs "整文件已显式 skip"。
    if grep -qE '^=+ +[0-9]+ skipped' "$log"; then
      status="SKIP"
    else
      status="NO_TESTS(rc=5)"
    fi
  elif [[ $rc -eq 124 ]]; then
    status="TIMEOUT(${PER_TEST_TIMEOUT}s)"
  else
    status="FAIL(rc=$rc)"
  fi
  # 抓最后一行 pytest 汇总（含 passed/failed 数）
  last=$(grep -E '=+.*(passed|failed|error|no tests ran)' "$log" | tail -1)
  echo "=== [$(date '+%H:%M:%S')] END   $tf -> $log : $status (${dur}s) | $last" \
    | tee -a "$SUMMARY_LOG"
done

echo "" | tee -a "$SUMMARY_LOG"
echo "=== ALL DONE ===" | tee -a "$SUMMARY_LOG"
