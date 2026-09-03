#!/bin/bash
# Exercise one continuous codec-token generation and raw PCM streaming.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT="${1:-${SCRIPT_DIR}/qwen3_tts_long.pcm}"
TEXT="这是一个用于测试长文本流式语音合成的请求。整段文本只进入一次 talker，由语言模型持续生成 codec token，并立即交给下游 decoder。第一个 codec 音频块可以设置得更小，以便更快听到声音；后续音频使用固定大小的分块，并保留有限的左上下文，从而维持同一次生成内的音色和韵律连续性。这里继续加入更多句子，用来验证较长提示词仍然通过一个自回归生成过程处理。WebUI 和原生语音接口使用相同的连续生成路径，其中原生接口持续返回十六位单声道 PCM 字节，适合边接收边播放。最后一句用于确认所有 codec 分块都被顺序解码并正确结束。"

OMNI_FLOW_TTS_STREAM=1 \
OMNI_FLOW_TTS_STREAM_FORMAT=audio \
OMNI_FLOW_TTS_SPLIT_GRANULARITY=none \
OMNI_FLOW_TTS_MAX_SEGMENT_CHARS=0 \
OMNI_FLOW_TTS_INITIAL_CODEC_CHUNK_FRAMES=5 \
OMNI_FLOW_TTS_MAX_NEW_TOKENS=2048 \
  bash "${SCRIPT_DIR}/request.sh" "${TEXT}" "${OUTPUT}"

echo "Play with: ffplay -f s16le -ar 24000 -ac 1 '${OUTPUT}'"
