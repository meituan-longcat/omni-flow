#!/usr/bin/env bash
set -euo pipefail

TOPO="${1:?usage: run_dist_tiered_stress.sh <pp2_to_tp2|dpa2_to_cp2|cp2_to_dpa2> [duration_s] [port_idx]}"
DURATION="${2:-600}"
IDX="${3:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${OMNI_FLOW_SOURCE_DIR:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
cd "${REPO_ROOT}"

ENV_SCRIPT="${OMNI_PD_ENV_SCRIPT:-}"
if [[ -n "${ENV_SCRIPT}" && -r "${ENV_SCRIPT}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_SCRIPT}"
fi

PYTHON="${OMNI_CI_PYTHON:-$(command -v python || command -v python3)}"
REDIS_SERVER_BIN="${REDIS_SERVER_BIN:-$(command -v redis-server)}"
PREFILL_HOST="${OMNI_PD_PREFILL_HOST:?set OMNI_PD_PREFILL_HOST}"
DECODE_HOST="${OMNI_PD_DECODE_HOST:?set OMNI_PD_DECODE_HOST}"
DECODE_SSH="${OMNI_PD_DECODE_SSH:?set OMNI_PD_DECODE_SSH}"
MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:?set OMNI_FLOW_MODEL_ROOT}"
GID_INDEX="${OMNI_PD_GID_INDEX:-7}"
SSH_CMD=(ssh -n -o BatchMode=yes -o StrictHostKeyChecking=no)
SCP_CMD=(scp -q -o BatchMode=yes -o StrictHostKeyChecking=no)
if [[ -n "${OMNI_PD_SSH_KNOWN_HOSTS:-}" ]]; then
  SSH_CMD=(ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=${OMNI_PD_SSH_KNOWN_HOSTS}")
  SCP_CMD=(scp -q -o BatchMode=yes -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=${OMNI_PD_SSH_KNOWN_HOSTS}")
fi
if [[ -n "${OMNI_PD_SSH_IDENTITY:-}" ]]; then
  SSH_CMD+=(-i "${OMNI_PD_SSH_IDENTITY}")
  SCP_CMD+=(-i "${OMNI_PD_SSH_IDENTITY}")
fi

ROOT_DIR="${OMNI_PD_RUN_ROOT:-/tmp/omni_pd_tiered_stress}"
RDIR="${ROOT_DIR}/${TOPO}"
SSD_DIR="${RDIR}/ssd_tier"
RPORT="${OMNI_PD_REDIS_PORT:-$((27600 + IDX * 10))}"
EPORT="${OMNI_PD_ENTRY_PORT:-$((28600 + IDX * 10))}"
OUTPUT_JSON="${OMNI_PD_OUTPUT_JSON:-${RDIR}/report.json}"
RPASS="pd_tier_${TOPO}_${IDX}"
GP_NS="pd_tier_${TOPO}_${IDX}"

rm -rf "${RDIR}"
mkdir -p "${RDIR}/logs" "${SSD_DIR}"
"${SSH_CMD[@]}" "${DECODE_SSH}" "rm -rf \"${RDIR}\" && mkdir -p \"${RDIR}/logs\" \"${SSD_DIR}\""

export OMNI_FLOW_MODEL_ROOT="${MODEL_ROOT}"
export OMNI_FLOW_SKIP_STALE_CLEANUP=1
export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=false
export OMNI_FLOW_TIMELINE_ENABLED=false
export OMNI_FLOW_REQUEST_TIMELINE_ENABLED=false
export OMNI_FLOW_WATERMARK_ENABLED=true
export OMNI_FLOW_WATERMARK_MAX_SLOTS_PER_TASK=64
export OMNI_FLOW_ENABLE_STAGED_PRELOAD=1
export OMNI_FLOW_TRANSFER_DIAGNOSTICS=1
export OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS=1
export PREFILL_MC_GID_INDEX="${GID_INDEX}"
export DECODE_MC_GID_INDEX="${GID_INDEX}"
export OMNI_FLOW_V2_REMOTE_PEER_IPS="${PREFILL_HOST},${DECODE_HOST}"
export OMNI_FLOW_REDIS_GPAGE_BUCKETS=65536
export OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS=8192
unset OMNI_FLOW_REDIS_MACRO_PAGE_COUNT || true

  ENGINE="sglang"
  MODEL_NAME="${OMNI_PD_MODEL_NAME:-deepseek-v2-llm-only-chat}"
  GRAPH_CFG="omni_flow/examples/deepseek_v2_llm_only/graph_pd_simple.py"
  RES_CFG="${RDIR}/resource_sglang_3tier.yaml"
  CFG_PATH="${RDIR}/config_sglang_tight.yaml"
  P_GROUP="pd_prefill_${TOPO}"
  D_GROUP="pd_decode_${TOPO}"
  SHORT_W=4; LONG_W=4; SHORT_WORDS=320; LONG_WORDS=5600
  export OMNI_FLOW_LLM_ENGINE="sglang"
  export OMNI_FLOW_MODEL_NAME="${MODEL_NAME}"

  eval "$("${PYTHON}" - "${TOPO}" << 'PY'
import sys
from omni_flow.examples.deepseek_v2_llm_only.pd_preflight import topology
topo_spec = topology(sys.argv[1])
prefill_en_cp = "true" if topo_spec.prefill_cp > 1 else "false"
prefill_cp_strat = "zigzag" if topo_spec.prefill_cp > 1 else "null"
prefill_attn = "fa3" if topo_spec.prefill_cp > 1 else "triton"
decode_attn = "flashinfer" if topo_spec.decode_cp > 1 else "triton"
prefill_max_req = 1 if topo_spec.prefill_cp > 1 else 64
print(f"export OMNI_FLOW_PREFILL_REPLICAS={topo_spec.prefill_replicas}")
print(f"export OMNI_FLOW_PREFILL_TP={topo_spec.prefill_tp}")
print(f"export OMNI_FLOW_PREFILL_PP={topo_spec.prefill_pp}")
print(f"export OMNI_FLOW_PREFILL_ATTN_DP={topo_spec.prefill_attention_dp}")
print(f"export OMNI_FLOW_PREFILL_CP={topo_spec.prefill_cp}")
print(f"export OMNI_FLOW_PREFILL_ACCELERATORS={topo_spec.prefill_tp * topo_spec.prefill_pp}")
print("export OMNI_FLOW_PREFILL_NODES=1")
print(f"export OMNI_FLOW_PREFILL_PAGE_SIZE={128 // topo_spec.decode_cp}")
print(f"export OMNI_FLOW_PREFILL_ENABLE_CP={prefill_en_cp}")
print(f"export OMNI_FLOW_PREFILL_CP_STRATEGY={prefill_cp_strat}")
print(f"export OMNI_FLOW_PREFILL_ATTENTION_BACKEND={prefill_attn}")
print(f"export OMNI_FLOW_PREFILL_ENGINE_MAX_REQUESTS={prefill_max_req}")
print(f"export OMNI_FLOW_DECODE_REPLICAS={topo_spec.decode_replicas}")
print(f"export OMNI_FLOW_DECODE_TP={topo_spec.decode_tp}")
print(f"export OMNI_FLOW_DECODE_PP={topo_spec.decode_pp}")
print(f"export OMNI_FLOW_DECODE_ATTN_DP={topo_spec.decode_attention_dp}")
print(f"export OMNI_FLOW_DECODE_CP={topo_spec.decode_cp}")
print(f"export OMNI_FLOW_DECODE_ACCELERATORS={topo_spec.decode_tp * topo_spec.decode_pp}")
print("export OMNI_FLOW_DECODE_NODES=1")
print(f"export OMNI_FLOW_DECODE_PAGE_SIZE={128 // topo_spec.decode_cp}")
print(f"export OMNI_FLOW_DECODE_ATTENTION_BACKEND={decode_attn}")
print("export OMNI_FLOW_DECODE_ENGINE_MAX_REQUESTS=64")
PY
)"
  export OMNI_FLOW_PD_PREFILL_GROUP="${P_GROUP}"
  export OMNI_FLOW_PD_DECODE_GROUP="${D_GROUP}"
  export OMNI_FLOW_PD_TMP_CPU_GB=4
  export OMNI_FLOW_PREFILL_PLACEMENT=PACK
  export OMNI_FLOW_DECODE_PLACEMENT=PACK
  export OMNI_FLOW_PREFILL_NODE_SELECTOR=prefill
  export OMNI_FLOW_DECODE_NODE_SELECTOR=decode

  "${PYTHON}" - "${REPO_ROOT}/omni_flow/examples/deepseek_v2_llm_only/resource_pd.yaml" "${RES_CFG}" "${SSD_DIR}" << 'PY'
import sys
src, dst, ssd = sys.argv[1], sys.argv[2], sys.argv[3]
txt = open(src, encoding="utf-8").read()
txt = txt.replace("global_params_cpu_radio: 2.0", "global_params_cpu_radio: 0.5")
txt = txt.replace("global_params_cpu_radio: 2", "global_params_cpu_radio: 0.5")
txt = txt.replace(
    "global_params_ssd_radio: 0.0",
    f'global_params_ssd_radio: 2.0\n        global_params_ssd_path: "{ssd}"',
)
txt = txt.replace("watermark_trigger_free_ratio: 0.10", "watermark_trigger_free_ratio: 0.40")
txt = txt.replace("watermark_target_free_ratio: 0.20", "watermark_target_free_ratio: 0.65")
open(dst, "w", encoding="utf-8").write(txt)
PY

  "${PYTHON}" - "${REPO_ROOT}/omni_flow/examples/deepseek_v2_llm_only/config_pd.yaml" "${CFG_PATH}" << 'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
txt = open(src, encoding="utf-8").read()
txt = txt.replace("mem_fraction_static: 0.75", "mem_fraction_static: 0.55")
txt = txt.replace("max_total_tokens: 131072", "max_total_tokens: 24576")
open(dst, "w", encoding="utf-8").write(txt)
PY

export OMNI_FLOW_GP_NAMESPACE="${GP_NS}"
export ENTRY_PORT="${EPORT}"
export OMNI_FLOW_ENTRY_HOST="0.0.0.0"
export OMNI_FLOW_ENTRY_PORT="${EPORT}"
export OMNI_FLOW_LOG_DIR="${RDIR}/logs"

"${SCP_CMD[@]}" "${RES_CFG}" "${DECODE_SSH}:${RES_CFG}"
"${SCP_CMD[@]}" "${CFG_PATH}" "${DECODE_SSH}:${CFG_PATH}"

"${REDIS_SERVER_BIN}" --bind "${PREFILL_HOST}" 127.0.0.1 --port "${RPORT}" --requirepass "${RPASS}" --save "" --appendonly no --dir "${RDIR}" > "${RDIR}/redis.log" 2>&1 < /dev/null &
RPID=$!
sleep 1

"${PYTHON}" - > "${RDIR}/topo.env" << 'PY'
import os, shlex
for key, val in sorted(os.environ.items()):
    if key.startswith(("OMNI_FLOW_", "PREFILL_MC_", "DECODE_MC_", "SGLANG_")) or key == "ENTRY_PORT":
        print(f"export {key}={shlex.quote(val)}")
PY
"${SCP_CMD[@]}" "${RDIR}/topo.env" "${DECODE_SSH}:${RDIR}/topo.env"

cleanup_case() {
  local ppid_val dpid_val
  ppid_val=$(cat "${RDIR}/prefill.pid" 2>/dev/null || true)
  dpid_val=$("${SSH_CMD[@]}" "${DECODE_SSH}" "cat \"${RDIR}/decode.pid\" 2>/dev/null || true" 2>/dev/null || true)
  if [[ -n "${ppid_val}" ]]; then
    kill -TERM -- "-${ppid_val}" 2>/dev/null || true
    sleep 3
    kill -9 -- "-${ppid_val}" 2>/dev/null || true
  fi
  if [[ -n "${dpid_val}" ]]; then
    "${SSH_CMD[@]}" "${DECODE_SSH}" "kill -TERM -- -${dpid_val} 2>/dev/null || true; sleep 3; kill -9 -- -${dpid_val} 2>/dev/null || true" 2>/dev/null || true
  fi
  kill -TERM "${RPID}" 2>/dev/null || true
  sleep 1
  kill -9 "${RPID}" 2>/dev/null || true
}
trap cleanup_case EXIT

REMOTE_ENV_CMD=""
if [[ -n "${ENV_SCRIPT}" ]]; then
  REMOTE_ENV_CMD="source \"${ENV_SCRIPT}\""
fi

"${SSH_CMD[@]}" "${DECODE_SSH}" "
  set -euo pipefail
  ${REMOTE_ENV_CMD}
  source \"${RDIR}/topo.env\"
  export OMNI_FLOW_HOST_IP=\"${DECODE_HOST}\"
  cd \"${REPO_ROOT}\"
  setsid \"\$(command -v python || command -v python3)\" -m omni_flow.deploy.launch.cli serve \
    --graph-config \"${GRAPH_CFG}\" \
    --resource-config \"${RES_CFG}\" \
    --config-path \"${CFG_PATH}\" \
    --resource-group \"${D_GROUP}\" \
    --service-version 1 \
    --redis-mode remote --redis-host \"${PREFILL_HOST}\" --redis-port \"${RPORT}\" --redis-password \"${RPASS}\" \
    --wait-timeout 900 --no-daemon > \"${RDIR}/decode.log\" 2>&1 < /dev/null &
  echo \$! > \"${RDIR}/decode.pid\"
"

(
  source "${RDIR}/topo.env"
  export OMNI_FLOW_HOST_IP="${PREFILL_HOST}"
  setsid "${PYTHON}" -m omni_flow.deploy.launch.cli serve \
    --graph-config "${GRAPH_CFG}" \
    --resource-config "${RES_CFG}" \
    --config-path "${CFG_PATH}" \
    --resource-group "${P_GROUP}" \
    --service-version 1 \
    --redis-mode remote --redis-host "${PREFILL_HOST}" --redis-port "${RPORT}" --redis-password "${RPASS}" \
    --wait-timeout 900 --no-daemon > "${RDIR}/prefill.log" 2>&1 < /dev/null &
  echo $! > "${RDIR}/prefill.pid"
)

READY=0
DEADLINE=$((SECONDS + 480))
while (( SECONDS < DEADLINE )); do
  if grep -q "Omni-flow is running!" "${RDIR}/prefill.log" 2>/dev/null \
    && "${SSH_CMD[@]}" "${DECODE_SSH}" "grep -q \"Omni-flow is running!\" \"${RDIR}/decode.log\"" 2>/dev/null \
    && curl --fail --silent "http://${PREFILL_HOST}:${EPORT}/ready" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if ! kill -0 "$(cat "${RDIR}/prefill.pid")" 2>/dev/null; then
    echo "FAIL [${TOPO}]: prefill exited early"
    tail -n 30 "${RDIR}/prefill.log" || true
    exit 1
  fi
  if ! "${SSH_CMD[@]}" "${DECODE_SSH}" "kill -0 \$(cat \"${RDIR}/decode.pid\")" 2>/dev/null; then
    echo "FAIL [${TOPO}]: decode exited early"
    "${SSH_CMD[@]}" "${DECODE_SSH}" "tail -n 30 \"${RDIR}/decode.log\"" || true
    exit 1
  fi
  sleep 4
done
if (( READY == 0 )); then
  echo "FAIL [${TOPO}] readiness timeout"
  tail -n 25 "${RDIR}/prefill.log" || true
  "${SSH_CMD[@]}" "${DECODE_SSH}" "tail -n 25 \"${RDIR}/decode.log\"" || true
  exit 1
fi

"${PYTHON}" -m omni_flow.ci.pd.tiered_stress \
  --tag "dist_3tier_${TOPO}" \
  --url "http://${PREFILL_HOST}:${EPORT}" \
  --model "${MODEL_NAME}" \
  --redis-host "${PREFILL_HOST}" \
  --redis-port "${RPORT}" \
  --redis-password "${RPASS}" \
  --remote-ssh "${DECODE_SSH}" \
  --remote-env-script "${ENV_SCRIPT}" \
  --ssd-path "${SSD_DIR}" \
  --log-dir "${RDIR}" \
  --remote-log-dir "${RDIR}" \
  --duration-s "${DURATION}" \
  --short-workers "${SHORT_W}" \
  --long-workers "${LONG_W}" \
  --short-words "${SHORT_WORDS}" \
  --long-words "${LONG_WORDS}" \
  --max-tokens 32 \
  --cancel-interval-s 15 \
  --require-ssd-activity \
  --require-layerwise-activity \
  --output "${OUTPUT_JSON}"
