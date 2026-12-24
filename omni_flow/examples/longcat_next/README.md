# LongCat-Next

Full-modality conversational inference with LLM + Vision Encoder + Audio Encoder + Image Decoder + Audio Decoder (5 roles), using stateless `kv_cache`-only serving (no server-side `history_info` tensor persistence).

**Recommended GPUs:** 2–4 × H20 / H800

## Prerequisites

Complete steps 1–3 of the [top-level Quick Start](../../../README.md#quick-start) (Docker image, base installation, Redis) before proceeding.

## 1. Launch

LongCat-Next uses the same Python environment as OmniFlow. The encoder and decoder actors reuse the common `compute_flow` runtimes and backend-neutral modeling utilities; no dedicated virtual environment is created.

Set the model root directory and start the service:

```bash
export OMNI_FLOW_LONGCATNEXT_MODEL_ROOT=/path/to/longcat_next
bash omni_flow/examples/longcat_next/start.sh
```

The launchers keep remote decoder graph contexts alive for up to 1800 seconds
while the LLM produces image or audio tokens. This prevents a valid long
generation from crossing the control-flow default 30-second idle-retirement
window. Deployments with a stricter request deadline can override the value
with `OMNI_FLOW_LONGCAT_REMOTE_CONTEXT_IDLE_TTL_SEC`; temporary decoder buffers
are still released at genuine idle boundaries.

## 2. Send Single-Turn Requests

```bash
bash omni_flow/examples/longcat_next/request/request.sh         # text → text
bash omni_flow/examples/longcat_next/request/request_img.sh     # image + text → text
bash omni_flow/examples/longcat_next/request/request_aud.sh     # audio → text
bash omni_flow/examples/longcat_next/request/request_aud_tts.sh # audio + text → audio
bash omni_flow/examples/longcat_next/request/request_img_gen.sh # text → image
```

## 3. Multi-Turn Protocol & Client `replay_token` Contract（重要）

LongCat-Next **已彻底移除服务端 `history_info` 持久化**（不再在 Host 内存保留数十 GiB 稠密历史 embedding，也无需开启 `session_hold`）。所有多轮对话均采用 **OpenAI 无状态全量 `messages` 协议**：

- **纯文本 / 外部媒体理解多轮**：客户端只需每次传入完整的 `messages`（历史 `user` + `assistant` 文本与外部图片/音频 URL）。命中 `kv_cache` 时直接复用前缀；KV 被驱逐时服务端自动重算。
- **包含助手生成图像或语音的多轮（如文生图后多轮追问/编辑、语音生成后继续对话）**：
  - LongCat-Next 自回归生成图像/语音时，模型内部使用的是 8-codebook 离散视觉/音频 token 及步进控制量；解码后的 PNG/WAV 经过了 Flow-Matching Diffusion Refiner / Vocoder，**无法通过重新编码 PNG/WAV 无损还原出原始 8-codebook 离散序列**。
  - 因此，服务端在每次生成图像或语音的响应中会返回一个紧凑的、自包含的无状态 **`replay_token`**（格式 `omni_replay_v1:<url-safe-base64>`，单张 18×18 图约 2–5 KB，单段 512 帧音频约 4–9 KB）。
  - **客户端在后续多轮请求中，必须在对应历史 `assistant` 消息中回传该 `replay_token`**，才能保证：
    1. **热命中零重算**：若前轮 KV 仍在 `kv_cache` 中，Entry 通过 `replay_token` 还原出与生成时逐 token 完全一致的 `token_ids` 与 `content_hash_ids`，实现 **100% KV 前缀命中、零 GPU 重建开销**；
    2. **KV 驱逐后精确重算**：若前轮 KV 已被驱逐（或请求路由到了另一台无缓存副本/服务已重启），模型仅对未命中 KV 的区间调用轻量级查表 + 逐 token 投影（`VisualEmbeddingBridge` / `audio_embed_layers`，亚毫秒级），重建出与在线生成**比特等价**的 `input_embeds`。

### 3.1 如何从响应中获取 `replay_token`

当请求生成图像（`model: "longcat-next-image"` 或 `gen_image: true`）或语音（`model: "longcat-next-speech"` 或 `gen_audio: true`）时，响应 `choices[0].message.content`（非流式）或 SSE delta `choices[0].delta.content`（流式）中会包含一个 `omni_event` part：

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "model": "longcat-next-image",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": [
          {
            "type": "image_url",
            "image_url": { "url": "data:image/png;base64,..." }
          },
          {
            "type": "omni_event",
            "name": "replay_token",
            "data": "omni_replay_v1:eyJ2ZXJzaW9uIjoxLCJtb2RhbGl0eSI6ImltYWdlIi..."
          }
        ]
      },
      "finish_reason": "stop"
    }
  ]
}
```

> **说明**：在多 LLM 实例拓扑（`graph_multi_llm.py`）中，事件 `name` 可能为 `replay_token`、`replay_token_i`（图像）或 `replay_token_a`（语音），三种名称均可直接原样回传。纯文本生成不会返回 `replay_token`。

### 3.2 客户端回传 `replay_token` 的支持格式

在下一轮请求的完整 `messages` 中，对应历史 `assistant` 消息支持以下 **任意一种** 回传写法（三者等价，按客户端方便选择）：

1. **推荐（显式 `replay_token` part）**：
   ```json
   {
     "role": "assistant",
     "content": [
       { "type": "replay_token", "replay_token": "omni_replay_v1:..." }
     ]
   }
   ```
2. **直接透传响应中的 `omni_event` part**（最省事，直接把上一轮 `choices[0].message.content` 中的 `omni_event` 保留即可；若同 part 里还有 `image_url`/`audio_url`，可只留 `omni_event` 或把 `replay_token` 挂在媒体 part 上）：
   ```json
   {
     "role": "assistant",
     "content": [
       { "type": "omni_event", "name": "replay_token", "data": "omni_replay_v1:..." }
     ]
   }
   ```
3. **挂在 `image_url` / `audio_url` part 上**（当存在 `replay_token` 字段时，服务端自动跳过有损图像/音频编码器，走精确离散重放）：
   ```json
   {
     "role": "assistant",
     "content": [
       {
         "type": "image_url",
         "image_url": { "url": "data:image/png;base64,..." },
         "replay_token": "omni_replay_v1:..."
       }
     ]
   }
   ```
   也支持在 `assistant` 消息对象顶层直接附带 `"replay_token": "omni_replay_v1:..."`。

### 3.3 完整多轮示例（Python：第 1 轮文生图 → 第 2 轮基于生成图追问 / 继续生图）

```python
import requests

URL = "http://127.0.0.1:8181/v1/chat/completions"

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

# Round 1: 生成图像
r1 = requests.post(
    URL,
    json={
        "model": "longcat-next-image",
        "messages": [
            {"role": "user", "content": "A golden retriever sitting on a sunny beach."}
        ],
        "stream": False,
    },
    timeout=600,
).json()
assistant_msg = r1["choices"][0]["message"]
replay_token = extract_replay_token(assistant_msg)
assert replay_token and replay_token.startswith("omni_replay_v1:")

# Round 2: 回传完整 messages + replay_token（可无缝切换到理解模型或继续图生图）
r2 = requests.post(
    URL,
    json={
        "model": "longcat-next-chat",
        "messages": [
            {"role": "user", "content": "A golden retriever sitting on a sunny beach."},
            {
                "role": "assistant",
                "content": [
                    {"type": "replay_token", "replay_token": replay_token}
                ],
            },
            {"role": "user", "content": "What animal is in the image you just generated?"},
        ],
        "stream": False,
    },
    timeout=600,
).json()
print("Round 2 reply:", r2["choices"][0]["message"]["content"])
```

也可以直接运行仓库内置的多轮测试脚本：

```bash
bash omni_flow/examples/longcat_next/request/request_multi_round.sh
```

### 3.4 未回传 `replay_token` 时的行为与差异

- 如果客户端在多轮请求中**未回传 `replay_token`**：
  - 仅传回上一轮解码后的 PNG/WAV URL：服务端会将其作为普通外部媒体重新经过 Vision/Audio Encoder 编码，**无法命中前轮生成段的 KV 前缀**，且因 Refiner/Vocoder 有损变换会引入视觉/声学特征漂移；
  - 仅传空字符串或纯文本占位：模型将失去对上一轮生成图像/语音内容的上下文感知。
- 因此，生产客户端对 LongCat-Next 生成的图像/语音轮次应始终持久化并原样回传对应的 `replay_token`。
