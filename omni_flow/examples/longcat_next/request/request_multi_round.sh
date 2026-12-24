#!/bin/bash
# LongCat-Next 无状态多轮请求测试（全量 messages + replay_token）：
# 1. Text -> Text 两轮：第 2 轮传入完整 messages（含第 1 轮 assistant 文本），复用 KV 前缀；
# 2. Text -> Image -> Text 两轮（可选开启 TEST_IMAGE_REPLAY=1）：第 1 轮生成图像并提取
#    replay_token，第 2 轮在 assistant message 中回传 replay_token 继续追问。
#
# 用法：
#   bash omni_flow/examples/longcat_next/request/request_multi_round.sh
#   TEST_IMAGE_REPLAY=1 bash omni_flow/examples/longcat_next/request/request_multi_round.sh

set -euo pipefail

URL="${OMNI_CI_SERVICE_ENDPOINT:-http://127.0.0.1:8181/v1/chat/completions}"
TEST_IMAGE_REPLAY="${TEST_IMAGE_REPLAY:-0}"

python3 - "$URL" "$TEST_IMAGE_REPLAY" <<'PY'
import json
import sys
import urllib.request

url = sys.argv[1]
test_image = sys.argv[2] == "1"

def post_chat(payload: dict) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))

def extract_replay_token(message: dict) -> str | None:
    content = message.get("content")
    if isinstance(content, list):
        for part in content:
            if (
                isinstance(part, dict)
                and part.get("type") == "omni_event"
                and part.get("name") in ("replay_token", "replay_token_i", "replay_token_a")
                and isinstance(part.get("data"), str)
            ):
                return part["data"]
    return None

print("===== TEXT ROUND 0 =====")
r0 = post_chat({
    "model": "longcat-next-chat",
    "messages": [{"role": "user", "content": "给我一个随机素数"}],
    "sampling_params": {"max_new_tokens": 32, "temperature": 0.0},
    "stream": False,
})
a0 = r0["choices"][0]["message"]["content"]
print("Round 0 reply:", a0)

print("===== TEXT ROUND 1 (full messages) =====")
r1 = post_chat({
    "model": "longcat-next-chat",
    "messages": [
        {"role": "user", "content": "给我一个随机素数"},
        {"role": "assistant", "content": a0},
        {"role": "user", "content": "总结一下刚才的对话"},
    ],
    "sampling_params": {"max_new_tokens": 128, "temperature": 0.0},
    "stream": False,
})
print("Round 1 reply:", r1["choices"][0]["message"]["content"])

if test_image:
    print("===== IMAGE ROUND 0 =====")
    ir0 = post_chat({
        "model": "longcat-next-image",
        "messages": [{"role": "user", "content": "A cute red panda sitting on a wooden desk."}],
        "stream": False,
    })
    rt = extract_replay_token(ir0["choices"][0]["message"])
    assert rt and rt.startswith("omni_replay_v1:"), f"missing replay_token: {ir0}"
    print(f"Image Round 0 replay_token len={len(rt)}")

    print("===== IMAGE ROUND 1 (with replay_token) =====")
    ir1 = post_chat({
        "model": "longcat-next-chat",
        "messages": [
            {"role": "user", "content": "A cute red panda sitting on a wooden desk."},
            {"role": "assistant", "content": [{"type": "replay_token", "replay_token": rt}]},
            {"role": "user", "content": "What animal is in the image you just generated?"},
        ],
        "sampling_params": {"max_new_tokens": 64, "temperature": 0.0},
        "stream": False,
    })
    print("Image Round 1 reply:", ir1["choices"][0]["message"]["content"])
PY
