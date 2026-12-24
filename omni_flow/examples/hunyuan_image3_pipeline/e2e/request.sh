#!/bin/bash
# HunyuanImage-3 e2e 烟雾测试。每个用例严格对齐 HF demo (run_demo_instruct.sh /
# README) 的参数：bot_task / image_size / use_system_prompt /
# infer_align_image_size / seed。
#
# 用法：
#   bash request.sh t2t            # 纯文 QA (omni-flow 自定义 task=understand) → graph_understand
#   bash request.sh ti2t           # 图+文→文 (omni-flow 自定义 task=understand) → graph_understand
#   bash request.sh t2i            # 文→图 (HF README T2I demo: bot_task=image) → graph_generate
#   bash request.sh t2i_distill    # 文→图 (HF run_demo_instruct.sh T2I: bot_task=think_recaption) → graph_auto
#   bash request.sh ti2i           # 图+文→图 单图编辑 (HF run_demo_instruct.sh TI2I) → 拆分 (task=auto_split)
#   bash request.sh ti2i_fridge    # 双图融合 (HF README TI2I demo: 冰箱贴示例) → graph_auto
#   bash request.sh ti2i_pets      # 三图融合 (HF run_demo_instruct.sh 三图融合: seed=44) → graph_auto
#
# 与 HF 对齐要点：
#   - bot_task=think_recaption 必须先跑 LLM AR（think+recaption+ratio token），
#     再接力 diffusion。拆分路径 (task=auto_split) 由 entry 两步派发：先调 auto_llm
#     图（LLM/CoT，session=<sid>-llm），再把 tokens 交给 auto_dit 图的 LLM
#     preprocess 解析 ratio/CoT 并进入 diffusion（session=<sid>-dit）。
#   - bot_task=image 走 task=generate（graph_generate.py），entry 直发不跑 AR
#   - HF Instruct (TI2I) 路径用 use_system_prompt=en_unified +
#     infer_align_image_size=True；LLM preprocess 解析 system prompt，并在消费端
#     读取首张 cond image 尺寸覆盖 diffusion_params 的 H/W。
#
# 官方素材（拷贝自 HunyuanImage-3.0/assets/demo_instruct_imgs/）：
#   assets/input_0_0.png         # 单图编辑：宠物
#   assets/input_1_0.png         # logo (双图融合)
#   assets/input_1_1.png         # 冰箱贴材质 (双图融合)
#   assets/input_2_0.png         # 猫咪 1 (三图融合)
#   assets/input_2_1.png         # 猫咪 2 (三图融合)
#   assets/input_2_2.png         # 乡下背景 (三图融合 / ti2t describe)
#
# 常用 env：
#   SESSION_ID=...               (默认 e2e-$timestamp)
#   IMG_PATH=/path/to.jpg        (覆盖 ti2t 默认图)
#   PROMPT="..."                 (覆盖各 case 的默认 prompt)
#   STEPS=4                      (默认 4 = 快速烟雾测试；HF demo 默认 50)
#   H=1024 W=1024 SEED=42 GS=2.5
#   REQUEST_TIMEOUT_S=1800       (端到端服务 deadline；并发 CI 可显式增大)
set -euo pipefail

CASE="${1:-t2t}"
URL="${OMNI_CI_SERVICE_ENDPOINT:-http://127.0.0.1:8181/v1/chat/completions}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASSETS_DIR="${SCRIPT_DIR}/assets"

SESSION_ID="${SESSION_ID:-e2e-$(date +%s%N)}"
# STEPS=4 是快速烟雾测试用值；HF demo 默认 diff_infer_steps=50。质量验证
# 时可以 STEPS=50 bash request.sh ...
STEPS="${STEPS:-4}"
H="${H:-1024}"
W="${W:-1024}"
# 不在全局提前填 42：distill/fridge/pets 的官方默认值分别是 41/43/44，
# 各 case 在使用处再应用自己的默认值。
SEED="${SEED:-}"
# _resolve_image_path 的兜底图使用当前 shell PID 命名；无论请求成功还是失败都清理。
trap 'rm -f -- "/tmp/hyi3_e2e_grid_$$.jpg"' EXIT
# GS=2.5 对齐 HF Instruct generation_config.json 的 diff_guidance_scale=2.5
# （> 1 触发 2-row classifier-free guidance）。GS=1.0 可关掉 CFG 做快速对比。
GS="${GS:-2.5}"
export REQUEST_TIMEOUT_S="${REQUEST_TIMEOUT_S:-1800}"

# ── 官方默认 prompt（README + run_demo_instruct.sh）──────────────────
DEFAULT_T2I_PROMPT="A photorealistic portrait of a young woman"
DEFAULT_T2I_DISTILL_PROMPT="生成图片：斗兽场里，一个女人和一头熊展开搏斗竞技，场内被火把映照。画面以3D风格展现。"
DEFAULT_TI2I_SINGLE_PROMPT="新年宠物海报，Q版圆润的可爱标题\"新年快乐汪\"，副标题\"HAPPY NEW YEAR\"。 鱼眼镜头，背景是房间门口，近景，上传的主体歪头笑，围着红色围巾，戴着红色毛线帽，高清，绒毛细节，面部特写。 宝丽莱相纸，超现实主义，写实主义，胶片摄影，打印颗粒感肌理。肌理，超写实，复古感。"
DEFAULT_TI2I_FRIDGE_PROMPT="基于图一的logo，参考图二中冰箱贴的材质，制作一个新的冰箱贴"
DEFAULT_TI2I_PETS_PROMPT="让图1的猫咪与图2的猫咪自拍，图1的猫咪说:\"妈妈，我在乡下遇到了好朋喵\"，背景为图3。"
DEFAULT_TI2T_PROMPT="Describe only what is visually present in this image. Do not suggest, propose, or describe any edits, changes, or transformations. Output the description only."

# ── helpers ──────────────────────────────────────────────────────────

# 解析为绝对路径。base64 串可能 >1MB，直接放环境变量会触发
# E2BIG (Argument list too long)，所以一律以路径形式传给 python，
# 由 python 端在进程内读文件 + base64。
_resolve_asset_path() {
    local name="$1"
    local p="${ASSETS_DIR}/${name}"
    if [ ! -f "$p" ]; then
        echo "asset not found: $p (run from e2e/ directory after assets are copied)" >&2
        exit 3
    fi
    printf "%s" "$p"
}

# 默认图选择：IMG_PATH > assets/<default> > 临时合成图
_resolve_image_path() {
    local default_asset="${1:-}"
    if [ -n "${IMG_PATH:-}" ]; then
        printf "%s" "${IMG_PATH}"
    elif [ -n "$default_asset" ] && [ -f "${ASSETS_DIR}/${default_asset}" ]; then
        printf "%s" "${ASSETS_DIR}/${default_asset}"
    else
        # 兜底合成 224x224 网格图（PIL）；写到 /tmp 后回 path
        local tmp="/tmp/hyi3_e2e_grid_$$.jpg"
        python3 - "$tmp" <<'PY'
import sys
from PIL import Image, ImageDraw
img = Image.new("RGB", (224, 224), (180, 220, 250))
d = ImageDraw.Draw(img)
for i in range(0, 224, 16):
    d.line([(i, 0), (i, 224)], fill=(60, 90, 140), width=1)
    d.line([(0, i), (224, i)], fill=(60, 90, 140), width=1)
img.save(sys.argv[1], format="JPEG", quality=85)
PY
        printf "%s" "$tmp"
    fi
}

_post() {
    local payload="$1"
    local expected_media="${2:-}"
    local args=(--url "$URL" --payload -)
    if [[ -n "${OMNI_FLOW_EXPORT_REQUEST:-}" ]]; then
        args+=(--export-plan "$OMNI_FLOW_EXPORT_REQUEST")
    fi
    if [ "$expected_media" = "image" ]; then
        args+=(--expect-image)
    fi
    if [ -n "${OUTPUT_MEDIA:-}" ]; then
        args+=(--output-image "$OUTPUT_MEDIA")
    fi
    if [ -n "${RESULT_JSON:-}" ]; then
        args+=(--result-json "$RESULT_JSON")
    fi
    # Payload 走 stdin，避免多图 base64 进入 argv 触发 E2BIG。客户端会严格校验
    # HTTP/NDJSON、终止帧以及生成图片可解码性，并保留原始帧到 stdout。
    printf '%s' "$payload" | python3 "${SCRIPT_DIR}/request_client.py" "${args[@]}"
}

case "$CASE" in
    t2t)
        # 纯文本理解（omni-flow 自定义路径，HF demo 无对照）
        PAYLOAD=$(SESSION_ID="$SESSION_ID" python3 -c '
import json, os
print(json.dumps({
    "name": "send_request",
    "meta": {"session_id": os.environ["SESSION_ID"]},
    "input_params": {
        "task": "understand",
        "messages": [{"role": "user", "content": "请用一句话介绍量子纠缠。"}],
        "sampling_params": {"max_new_tokens": 64, "temperature": 0.0}
    },
    "timeout": 600,
}))
')
        _post "$PAYLOAD"
        ;;

    ti2t)
        # 图+文→文（omni-flow 自定义路径，HF demo 无对照）
        IMG_P=$(_resolve_image_path "input_2_2.png")
        PROMPT="${PROMPT:-$DEFAULT_TI2T_PROMPT}"
        PAYLOAD=$(SESSION_ID="$SESSION_ID" IMG_P="$IMG_P" PROMPT="$PROMPT" MAX_NEW="${MAX_NEW:-512}" python3 -c '
import base64, json, mimetypes, os
p = os.environ["IMG_P"]
mime, _ = mimetypes.guess_type(p)
mime = mime or "image/png"
with open(p, "rb") as f:
    b64 = base64.b64encode(f.read()).decode("ascii")
print(json.dumps({
    "name": "send_request",
    "meta": {"session_id": os.environ["SESSION_ID"]},
    "input_params": {
        "task": "understand",
        "messages": [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                {"type": "text", "text": os.environ["PROMPT"]},
            ]}
        ],
        "sampling_params": {"max_new_tokens": int(os.environ["MAX_NEW"]), "temperature": 0.0}
    },
    "timeout": 600,
}))
')
        _post "$PAYLOAD"
        ;;

    t2i)
        # HF README T2I demo: bot_task=image, image_size 默认 auto, seed=42
        # bot_task=image → entry 走 task=generate (graph_generate.py 直发，不跑 LLM AR)
        PROMPT="${PROMPT:-$DEFAULT_T2I_PROMPT}"
        PAYLOAD=$(SESSION_ID="$SESSION_ID" H="$H" W="$W" STEPS="$STEPS" SEED="${SEED:-42}" GS="$GS" PROMPT="$PROMPT" python3 -c '
import json, os
print(json.dumps({
    "name": "send_request",
    "meta": {"session_id": os.environ["SESSION_ID"]},
    "input_params": {
        "task": "generate",
        "messages": [{"role": "user", "content": os.environ["PROMPT"]}],
        "bot_task": "image",
        "sampling_params": {
            "max_new_tokens": 1,
        },
        "diffusion_params": {
            "height": int(os.environ["H"]),
            "width": int(os.environ["W"]),
            "num_inference_steps": int(os.environ["STEPS"]),
            "guidance_scale": float(os.environ["GS"]),
            "seed": int(os.environ["SEED"]),
            "cfg_distilled": False,
        }
    },
    "timeout": int(os.environ["REQUEST_TIMEOUT_S"]),
}))
')
        _post "$PAYLOAD" image
        ;;

    t2i_distill)
        # HF run_demo_instruct.sh T2I: bot_task=think_recaption, image_size=1024x1024, seed=41
        # 拆分路径 (task=auto_split)：entry 先调 auto_llm 图跑 think→recaption→ratio
        # token，再由 auto_dit 的 LLM preprocess 解析 ratio/CoT 后 diffusion 出图。
        PROMPT="${PROMPT:-$DEFAULT_T2I_DISTILL_PROMPT}"
        SEED_DISTILL="${SEED:-41}"
        PAYLOAD=$(SESSION_ID="$SESSION_ID" H="$H" W="$W" STEPS="$STEPS" SEED="$SEED_DISTILL" GS="$GS" PROMPT="$PROMPT" python3 -c '
import json, os
print(json.dumps({
    "name": "send_request",
    "meta": {"session_id": os.environ["SESSION_ID"]},
    "input_params": {
        "task": "auto_split",
        "messages": [{"role": "user", "content": os.environ["PROMPT"]}],
        "bot_task": "think_recaption",
        "sampling_params": {
            "max_new_tokens": 2048,
            "temperature": 0.0,
        },
        "diffusion_params": {
            "height": int(os.environ["H"]),
            "width": int(os.environ["W"]),
            "num_inference_steps": int(os.environ["STEPS"]),
            "guidance_scale": float(os.environ["GS"]),
            "seed": int(os.environ["SEED"]),
            "cfg_distilled": False,
        }
    },
    "timeout": int(os.environ["REQUEST_TIMEOUT_S"]),
}))
')
        _post "$PAYLOAD" image
        ;;

    ti2i)
        # HF run_demo_instruct.sh TI2I 单图编辑：
        #   bot_task=think_recaption, image_size="auto", use_system_prompt=en_unified,
        #   infer_align_image_size=True, image=input_0_0.png, seed=42
        IMG_P="${IMG_PATH:-$(_resolve_asset_path "input_0_0.png")}"
        PROMPT="${PROMPT:-$DEFAULT_TI2I_SINGLE_PROMPT}"
        PAYLOAD=$(SESSION_ID="$SESSION_ID" IMG_P="$IMG_P" H="$H" W="$W" STEPS="$STEPS" SEED="${SEED:-42}" GS="$GS" PROMPT="$PROMPT" python3 -c '
import base64, json, mimetypes, os
p = os.environ["IMG_P"]
mime, _ = mimetypes.guess_type(p)
mime = mime or "image/png"
with open(p, "rb") as f:
    b64 = base64.b64encode(f.read()).decode("ascii")
print(json.dumps({
    "name": "send_request",
    "meta": {"session_id": os.environ["SESSION_ID"]},
    "input_params": {
        "task": "auto_split",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            {"type": "text", "text": os.environ["PROMPT"]},
        ]}],
        "bot_task": "think_recaption",
        "use_system_prompt": "en_unified",
        "infer_align_image_size": True,
        "sampling_params": {
            "max_new_tokens": 2048,
            "temperature": 0.0,
        },
        "diffusion_params": {
            "height": int(os.environ["H"]),
            "width": int(os.environ["W"]),
            "num_inference_steps": int(os.environ["STEPS"]),
            "guidance_scale": float(os.environ["GS"]),
            "seed": int(os.environ["SEED"]),
            "cfg_distilled": False,
        }
    },
    "timeout": int(os.environ["REQUEST_TIMEOUT_S"]),
}))
')
        _post "$PAYLOAD" image
        ;;

    ti2i_fridge)
        # HF run_demo_instruct.sh 双图融合：logo + 冰箱贴材质 → 新冰箱贴
        # 与 ti2i 同 bot_task=think_recaption / use_system_prompt=en_unified /
        # infer_align_image_size=True；HF 脚本该用例 seed=43（与单图编辑的 42 不同）。
        IMG_P1="${IMG_PATH_1:-$(_resolve_asset_path "input_1_0.png")}"
        IMG_P2="${IMG_PATH_2:-$(_resolve_asset_path "input_1_1.png")}"
        PROMPT="${PROMPT:-$DEFAULT_TI2I_FRIDGE_PROMPT}"
        SEED_FRIDGE="${SEED:-43}"
        PAYLOAD=$(SESSION_ID="$SESSION_ID" IMG_P1="$IMG_P1" IMG_P2="$IMG_P2" H="$H" W="$W" STEPS="$STEPS" SEED="$SEED_FRIDGE" GS="$GS" PROMPT="$PROMPT" python3 -c '
import base64, json, mimetypes, os
def _data_url(p):
    mime, _ = mimetypes.guess_type(p)
    mime = mime or "image/png"
    with open(p, "rb") as f:
        return f"data:{mime};base64," + base64.b64encode(f.read()).decode("ascii")
print(json.dumps({
    "name": "send_request",
    "meta": {"session_id": os.environ["SESSION_ID"]},
    "input_params": {
        "task": "auto_split",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _data_url(os.environ["IMG_P1"])}},
            {"type": "image_url", "image_url": {"url": _data_url(os.environ["IMG_P2"])}},
            {"type": "text", "text": os.environ["PROMPT"]},
        ]}],
        "bot_task": "think_recaption",
        "use_system_prompt": "en_unified",
        "infer_align_image_size": True,
        "sampling_params": {
            "max_new_tokens": 2048,
            "temperature": 0.0,
        },
        "diffusion_params": {
            "height": int(os.environ["H"]),
            "width": int(os.environ["W"]),
            "num_inference_steps": int(os.environ["STEPS"]),
            "guidance_scale": float(os.environ["GS"]),
            "seed": int(os.environ["SEED"]),
            "cfg_distilled": False,
        }
    },
    "timeout": int(os.environ["REQUEST_TIMEOUT_S"]),
}))
')
        _post "$PAYLOAD" image
        ;;

    ti2i_pets)
        # HF run_demo_instruct.sh 三图融合：猫咪 1 + 猫咪 2 + 背景 → 自拍合成
        # 与 ti2i 同 bot_task / system_prompt / infer_align_image_size；
        # HF 脚本该用例 seed=44。
        IMG_P1="${IMG_PATH_1:-$(_resolve_asset_path "input_2_0.png")}"
        IMG_P2="${IMG_PATH_2:-$(_resolve_asset_path "input_2_1.png")}"
        IMG_P3="${IMG_PATH_3:-$(_resolve_asset_path "input_2_2.png")}"
        PROMPT="${PROMPT:-$DEFAULT_TI2I_PETS_PROMPT}"
        SEED_PETS="${SEED:-44}"
        PAYLOAD=$(SESSION_ID="$SESSION_ID" IMG_P1="$IMG_P1" IMG_P2="$IMG_P2" IMG_P3="$IMG_P3" H="$H" W="$W" STEPS="$STEPS" SEED="$SEED_PETS" GS="$GS" PROMPT="$PROMPT" python3 -c '
import base64, json, mimetypes, os
def _data_url(p):
    mime, _ = mimetypes.guess_type(p)
    mime = mime or "image/png"
    with open(p, "rb") as f:
        return f"data:{mime};base64," + base64.b64encode(f.read()).decode("ascii")
print(json.dumps({
    "name": "send_request",
    "meta": {"session_id": os.environ["SESSION_ID"]},
    "input_params": {
        "task": "auto_split",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _data_url(os.environ["IMG_P1"])}},
            {"type": "image_url", "image_url": {"url": _data_url(os.environ["IMG_P2"])}},
            {"type": "image_url", "image_url": {"url": _data_url(os.environ["IMG_P3"])}},
            {"type": "text", "text": os.environ["PROMPT"]},
        ]}],
        "bot_task": "think_recaption",
        "use_system_prompt": "en_unified",
        "infer_align_image_size": True,
        "sampling_params": {
            "max_new_tokens": 2048,
            "temperature": 0.0,
        },
        "diffusion_params": {
            "height": int(os.environ["H"]),
            "width": int(os.environ["W"]),
            "num_inference_steps": int(os.environ["STEPS"]),
            "guidance_scale": float(os.environ["GS"]),
            "seed": int(os.environ["SEED"]),
            "cfg_distilled": False,
        }
    },
    "timeout": int(os.environ["REQUEST_TIMEOUT_S"]),
}))
')
        _post "$PAYLOAD" image
        ;;

    *)
        echo "unknown case '$CASE'." >&2
        echo "Try: t2t / ti2t / t2i / t2i_distill / ti2i / ti2i_fridge / ti2i_pets" >&2
        exit 2
        ;;
esac
