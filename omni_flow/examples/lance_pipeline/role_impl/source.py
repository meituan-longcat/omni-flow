"""Repository-local Lance loaders and request tensorization.

Only the upstream model/data definitions are reused.  No vLLM or
vLLM-Omni runtime is imported: scheduling, batching and stage transport stay
inside Omni Flow's Compute Flow roles.
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping


def model_assets(model_path: str, config: Mapping[str, Any] | None = None):
    root = Path(model_path).resolve().parent
    vit_path = Path(
        (config or {}).get("vit_path")
        or os.environ.get("OMNI_FLOW_LANCE_VIT_PATH", "")
        or root / "Qwen2.5-VL-ViT"
    ).resolve()
    vae_path = Path(
        (config or {}).get("vae_path")
        or os.environ.get("OMNI_FLOW_LANCE_VAE_PATH", "")
        or root / "Wan2.2_VAE.pth"
    ).resolve()
    return vit_path, vae_path


def _internal_task(task: str) -> str:
    return {
        "text2img": "t2i",
        "img2img": "image_edit",
        "img2text": "x2t_image",
        "text2video": "t2v",
        "image2video": "i2v",
        "video2video": "video_edit",
        "video2text": "x2t_video",
    }[task]


def _request_media(request: Mapping[str, Any], kind: str) -> str:
    _text, images, videos = _message_content(request.get("messages"))
    if kind == "image":
        supplied = request.get("images") or images
        return str(request.get("image") or (supplied[-1] if supplied else ""))
    supplied = request.get("videos") or videos
    return str(request.get("video") or (supplied[-1] if supplied else ""))


def _request_text(request: Mapping[str, Any]) -> str:
    text, _images, _videos = _message_content(request.get("messages"))
    return str(request.get("prompt") or text or "")


def request_payload(
    options: Mapping[str, Any], payload: Any = None,
) -> dict[str, Any]:
    """Decode compact encoder controls and attach the facet's media payload."""
    value = options.get("lance_encoder_request_json")
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise ValueError("Lance encoder requires lance_encoder_request_json")
    request = dict(value)
    task = str(request.get("_normalized_task") or "")
    if payload is not None:
        image_tasks = {"img2img", "img2text", "image2video"}
        video_tasks = {"video2video", "video2text"}
        if task in image_tasks:
            media_key = "image"
        elif task in video_tasks:
            media_key = "video"
        else:
            raise ValueError(
                f"Lance encoder received media for source-free task {task!r}"
            )
        request[media_key] = payload
    return request


def _materialize_data_uri_media(request: Mapping[str, Any]):
    """Give the path-only dataset scratch files for bytes and data URIs."""
    normalized = dict(request)
    temporary_paths = []
    try:
        for key, default_suffix in (("image", ".png"), ("video", ".mp4")):
            value = normalized.get(key)
            suffix = default_suffix
            if isinstance(value, (bytes, bytearray, memoryview)):
                payload = value
            elif isinstance(value, str) and value.startswith("data:"):
                header, separator, encoded = value.partition(",")
                if not separator or ";base64" not in header:
                    raise ValueError(f"Lance {key} data URI must be base64 encoded")
                mime = header[5:].split(";", 1)[0].lower()
                suffix = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "video/mp4": ".mp4"}.get(mime, default_suffix)
                try:
                    payload = base64.b64decode(encoded, validate=True)
                except ValueError as exc:
                    raise ValueError(f"Lance {key} data URI contains invalid base64") from exc
            else:
                continue
            stream = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
            temporary_paths.append(Path(stream.name))
            with stream:
                stream.write(payload)
            normalized[key] = stream.name
        return normalized, temporary_paths
    except BaseException:
        for path in temporary_paths:
            path.unlink(missing_ok=True)
        raise


def _message_content(messages):
    text, images, videos = [], [], []
    for message in messages or []:
        content = message.get("content") if isinstance(message, Mapping) else None
        if isinstance(content, str):
            text.append(content)
            continue
        for part in content or []:
            if not isinstance(part, Mapping):
                continue
            kind = str(part.get("type") or "")
            if kind == "text":
                text.append(str(part.get("text") or ""))
                continue
            if kind not in {"image", "image_url", "video", "video_url"}:
                continue
            value = part.get(kind)
            if isinstance(value, Mapping):
                value = value.get("url")
            if value is None:
                value = part.get("url")
            if value is None:
                continue
            (videos if kind.startswith("video") else images).append(value)
    return "\n".join(text), images, videos


def _write_prompt(request: Mapping[str, Any], task: str) -> str:
    internal = _internal_task(task)
    text = _request_text(request)
    image = _request_media(request, "image")
    video = _request_media(request, "video")
    system = str(request.get("system_prompt") or "")
    if internal == "t2i":
        payload = {"000000.png": text}
    elif internal == "t2v":
        payload = {"000000.mp4": text}
    elif internal == "i2v":
        payload = {"000000": {"interleave_array": [text, image], "element_dtype_array": ["text", "image"], "istarget_in_interleave": [0, 0]}}
    elif internal == "image_edit":
        payload = {"000000": {"interleave_array": [text, image, image], "element_dtype_array": ["text", "image", "image"], "istarget_in_interleave": [0, 0, 1]}}
    elif internal == "video_edit":
        payload = {"000000": {"interleave_array": [text, video, video], "element_dtype_array": ["text", "video", "video"], "istarget_in_interleave": [0, 0, 1]}}
    elif internal in {"x2t_image", "x2t_video"}:
        media = image if internal.endswith("image") else video
        default = (
            "View the image attentively and provide a suitable answer to the posed question."
            if internal.endswith("image")
            else "View the video attentively and provide a suitable answer to the posed question."
        )
        payload = {"000000": {"interleave_array": [media, [system or default, text, ""]], "element_dtype_array": ["image" if internal.endswith("image") else "video", "text"], "istarget_in_interleave": [0, 1]}}
    else:  # pragma: no cover - protected by task normalization
        raise ValueError(f"unsupported Lance task {task!r}")
    stream = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
    with stream:
        # ValidationDataset first attempts JSONL.  Pretty-printing deliberately
        # makes that parse fail so its supported mapping-file fallback converts
        # ``filename -> prompt`` into the expected {index, data} records.
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    return stream.name


def build_arguments(model_path: str, request: Mapping[str, Any], config=None):
    task = str(request["_normalized_task"])
    internal = _internal_task(task)
    frames = int(request.get("num_frames") or (1 if internal in {"t2i", "image_edit", "x2t_image"} else 97))
    default_hw = 768 if frames == 1 else 480
    video_height = int(request.get("height", request.get("video_height", default_hw)))
    video_width = int(request.get("width", request.get("video_width", default_hw)))
    resolution = request.get("resolution")
    if not resolution:
        if frames == 1:
            area = video_height * video_width
            if area <= 256**2:
                resolution = "image_256res"
            elif area <= 512**2:
                resolution = "image_512res"
            else:
                resolution = "image_768res"
        else:
            area = video_height * video_width
            if area <= 256**2:
                resolution = "video_192p"
            elif area <= 480**2:
                resolution = "video_360p"
            else:
                resolution = "video_480p"
    model_args = SimpleNamespace(
        model_path=model_path,
        vit_type="qwen_2_5_vl_original",
        llm_qk_norm=True,
        llm_qk_norm_und=True,
        llm_qk_norm_gen=True,
        tie_word_embeddings=False,
        max_num_frames=max(121, frames),
        max_latent_size=64,
        latent_patch_size=[1, 1, 1],
        vit_patch_size=14,
        vit_patch_size_temporal=2,
        vit_max_num_patch_per_side=70,
        text_cond_dropout_prob=0.1,
        vae_cond_dropout_prob=0.3,
        vit_cond_dropout_prob=0.3,
    )
    vit_path, _vae_path = model_assets(model_path, config)
    model_args.vit_path = str(vit_path)
    model_args.cfg_text_scale = float(request.get("cfg_text_scale", 4.0))
    data_args = SimpleNamespace()
    inference_args = SimpleNamespace(
        validation_num_timesteps=int(request.get("num_inference_steps", request.get("steps", 30))),
        validation_timestep_shift=float(request.get("timestep_shift", 3.0)),
        copy_init_moe=True,
        visual_und=True,
        visual_gen=True,
        vae_model_type="wan",
        apply_qwen_2_5_vl_pos_emb=True,
        apply_chat_template=False,
        cfg_type=0,
        validation_data_seed=int(request.get("seed", 42)),
        video_height=video_height,
        video_width=video_width,
        num_frames=frames,
        task=internal,
        resolution=str(resolution),
        text_template=True,
        use_KVcache=True,
    )
    inference_args.validation_noise_seed = inference_args.validation_data_seed
    return model_args, data_args, inference_args


def load_tokenizer(model_path: str, config=None):
    del config
    from .lance_preprocessing import add_special_tokens
    from .lance_tokenizer import Qwen2Tokenizer

    tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
    tokenizer, new_token_ids, num_new_tokens = add_special_tokens(tokenizer)
    with open(Path(model_path) / "llm_config.json", encoding="utf-8") as stream:
        llm_metadata = json.load(stream)
    new_token_ids["image_token_id"] = int(llm_metadata["video_token_id"])
    return tokenizer, new_token_ids, num_new_tokens


def build_request_batch(
    model_path: str,
    request: Mapping[str, Any],
    tokenizer,
    new_token_ids,
    config=None,
):
    from .lance_preprocessing import (
        DataConfig,
        ValidationDataset,
        simple_custom_collate,
    )

    request, temporary_media = _materialize_data_uri_media(request)
    prompt_path = None
    try:
        model_args, data_args, inference_args = build_arguments(model_path, request, config)
        prompt_path = _write_prompt(request, str(request["_normalized_task"]))
        dataset_config = DataConfig.from_yaml(prompt_path)
        dataset_config.vit_patch_size = model_args.vit_patch_size
        dataset_config.vit_patch_size_temporal = model_args.vit_patch_size_temporal
        dataset_config.vit_max_num_patch_per_side = model_args.vit_max_num_patch_per_side
        dataset_config.latent_patch_size = model_args.latent_patch_size
        dataset_config.vae_downsample = tuple(
            left * right
            for left, right in zip(model_args.latent_patch_size, (4, 16, 16))
        )
        dataset_config.max_latent_size = model_args.max_latent_size
        dataset_config.max_num_frames = model_args.max_num_frames
        dataset_config.text_cond_dropout_prob = model_args.text_cond_dropout_prob
        dataset_config.vae_cond_dropout_prob = model_args.vae_cond_dropout_prob
        dataset_config.vit_cond_dropout_prob = model_args.vit_cond_dropout_prob
        dataset_config.num_frames = inference_args.num_frames
        dataset_config.H = inference_args.video_height
        dataset_config.W = inference_args.video_width
        dataset_config.task = inference_args.task
        dataset_config.resolution = inference_args.resolution
        dataset_config.text_template = inference_args.text_template
        dataset = ValidationDataset(
            jsonl_path=prompt_path,
            tokenizer=tokenizer,
            data_args=data_args,
            model_args=model_args,
            training_args=inference_args,
            new_token_ids=new_token_ids,
            dataset_config=dataset_config,
            local_rank=0,
            world_size=1,
        )
        return simple_custom_collate([dataset[0]]).to_dict(), model_args, inference_args
    finally:
        if prompt_path is not None:
            Path(prompt_path).unlink(missing_ok=True)
        for path in temporary_media:
            path.unlink(missing_ok=True)


def load_vit(
    model_path: str, *, device, dtype, config=None, model_loader=None,
):
    from safetensors.torch import load_file
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
    from .lance_vision import Qwen2_5_VisionTransformerPretrainedModel

    vit_path, _ = model_assets(model_path, config)
    vit_config = Qwen2_5_VLVisionConfig.from_pretrained(vit_path)
    checkpoint = vit_path / "vit.safetensors"

    def build_model():
        return Qwen2_5_VisionTransformerPretrainedModel(vit_config)

    def load_weights(model):
        model.load_state_dict(load_file(str(checkpoint)), strict=True)

    def prepare(model):
        model.to(device=device, dtype=dtype).eval().requires_grad_(False)

    if model_loader is not None:
        return model_loader(
            build_model=build_model,
            load_weights=load_weights,
            postprocess=prepare,
            weight_root=str(checkpoint),
            target_device=device,
        )
    model = build_model()
    load_weights(model)
    prepare(model)
    return model


def load_vae(
    model_path: str,
    *,
    device,
    dtype,
    config=None,
    mode="full",
    model_loader=None,
):
    _vit_path, vae_path = model_assets(model_path, config)
    from .lance_vae import (
        WanVideoVAE,
        build_wan_vae,
        load_wan_vae_weights,
    )

    def build_model():
        return build_wan_vae(
            z_dim=48,
            dim=160,
            dim_mult=[1, 2, 4, 4],
            temperal_downsample=[False, True, True],
            mode=mode,
        )

    def load_weights(model):
        load_wan_vae_weights(model, str(vae_path))

    def prepare(model):
        model.to(device=device, dtype=dtype).eval().requires_grad_(False)

    if model_loader is not None:
        model = model_loader(
            build_model=build_model,
            load_weights=load_weights,
            postprocess=prepare,
            weight_root=str(vae_path),
            target_device=device,
        )
    else:
        model = build_model()
        load_weights(model)
        prepare(model)

    return WanVideoVAE(
        vae_path=str(vae_path),
        device=device,
        dtype=dtype,
        mode=mode,
        model=model,
    )


__all__ = [
    "build_arguments",
    "build_request_batch",
    "load_tokenizer",
    "load_vae",
    "load_vit",
    "model_assets",
]
