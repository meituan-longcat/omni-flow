#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${OMNI_FLOW_QWEN3_OMNI_URL:=http://127.0.0.1:8181/v1/chat/completions}"
: "${OMNI_FLOW_QWEN3_OMNI_SESSION_ID:=qwen3-omni-test-$(date +%s)-$$}"
: "${OMNI_FLOW_QWEN3_OMNI_VOICE:=Ethan}"
: "${OMNI_FLOW_QWEN3_OMNI_MAX_NEW_TOKENS:=64}"
: "${OMNI_FLOW_QWEN3_OMNI_OUTPUT_DIR:=${SCRIPT_DIR}/request_output}"
: "${OMNI_FLOW_QWEN3_OMNI_RESULT_JSON:=${OMNI_FLOW_QWEN3_OMNI_OUTPUT_DIR}/client_result.json}"
: "${OMNI_FLOW_QWEN3_OMNI_ROUND1:=请用一句话介绍蓝鲸，并记住关键词海洋。}"
: "${OMNI_FLOW_QWEN3_OMNI_ROUND2:=请复述上一轮要求你记住的关键词。}"
: "${OMNI_FLOW_QWEN3_OMNI_IMAGE:=${SCRIPT_DIR}/../longcat_next/assets/image_test.png}"
: "${OMNI_FLOW_QWEN3_OMNI_AUDIO:=${SCRIPT_DIR}/../longcat_next/assets/aud_qa.wav}"

export OMNI_FLOW_QWEN3_OMNI_URL
export OMNI_FLOW_QWEN3_OMNI_SESSION_ID
export OMNI_FLOW_QWEN3_OMNI_VOICE
export OMNI_FLOW_QWEN3_OMNI_MAX_NEW_TOKENS
export OMNI_FLOW_QWEN3_OMNI_OUTPUT_DIR
export OMNI_FLOW_QWEN3_OMNI_RESULT_JSON
export OMNI_FLOW_QWEN3_OMNI_ROUND1
export OMNI_FLOW_QWEN3_OMNI_ROUND2
export OMNI_FLOW_QWEN3_OMNI_IMAGE
export OMNI_FLOW_QWEN3_OMNI_AUDIO

exec "${PYTHON:-python3}" -m omni_flow.examples.qwen3_omni.request
