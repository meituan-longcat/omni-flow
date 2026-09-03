#!/bin/bash
# Exercise one-generation codec streaming with a long request.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT="${1:-${SCRIPT_DIR}/fish_speech_long.pcm}"
TEXT="这是一个用于测试长文本流式语音合成的请求。整段文本会作为同一个语义生成请求进入 talker，生成出的 codec token 持续分块送入 decoder。第一个 codec 音频块可以设置得更小，以便更快听到声音；后续音频使用固定大小的分块，并带有有限的左上下文，从而保持块边界连续。这里继续加入更多句子，用来验证模型能够保留跨句子的语义、韵律和音色上下文。原生语音接口持续返回十六位单声道 PCM 字节，适合边接收边播放。最后一句用于确认全部 codec 分块都被顺序处理并正确结束。"

OMNI_FLOW_TTS_STREAM=1 \
OMNI_FLOW_TTS_STREAM_FORMAT=audio \
OMNI_FLOW_TTS_SPLIT_GRANULARITY=none \
OMNI_FLOW_TTS_MAX_SEGMENT_CHARS=0 \
OMNI_FLOW_TTS_SEED=42 \
  bash "${SCRIPT_DIR}/request.sh" "${TEXT}" "${OUTPUT}"

echo "Play with: ffplay -f s16le -ar 44100 -ac 1 '${OUTPUT}'"
