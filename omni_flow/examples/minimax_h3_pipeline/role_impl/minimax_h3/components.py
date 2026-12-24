# SPDX-License-Identifier: Apache-2.0
"""Real checkpoint component adapters for the MiniMax-H3 example."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .layout import H3ReferenceBlock
from .context_ir import canonicalize_references, reference_labels
from .math import pack_audio_latent, patchify_video_latent
from .runtime import H3RuntimeError, H3TextCondition, H3VisualCondition


def _component_config(path: Path) -> dict[str, Any]:
    try:
        value = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise H3RuntimeError(f"invalid component config: {path}") from exc
    if not isinstance(value, dict):
        raise H3RuntimeError(f"component config must be an object: {path}")
    return value


def resolve_h3_partition(model_root: str | Path, variant: str) -> Path:
    root = Path(model_root).expanduser().resolve()
    partition = "Ref2VA" if variant == "ref2va" else "FL2VA"
    candidate = root / partition
    if candidate.is_dir():
        return candidate
    # Also accept a directly downloaded single-partition repository.
    if (root / "model_index.json").is_file() and (root / "transformer").is_dir():
        return root
    raise H3RuntimeError(f"MiniMax-H3 partition {partition} is missing under {root}")


def _load_remote_model(component_path: Path) -> torch.nn.Module:
    config = _component_config(component_path)
    auto_map = config.get("auto_map") or {}
    reference = auto_map.get("AutoModel")
    if not isinstance(reference, str) or not reference:
        raise H3RuntimeError(f"{component_path} does not expose auto_map.AutoModel")
    try:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        cls = get_class_from_dynamic_module(reference, str(component_path))
        with torch.device("cpu"):
            model = cls.from_pretrained(str(component_path))
    except Exception as exc:
        raise H3RuntimeError(f"failed to load checkpoint component {component_path}") from exc
    if not isinstance(model, torch.nn.Module):
        raise H3RuntimeError(f"checkpoint component is not nn.Module: {component_path}")
    return model.eval()


def _normalize_decoded_video(frames: torch.Tensor) -> torch.Tensor:
    """Normalize checkpoint decoder output to the public ``[B,T,H,W,3]`` ABI."""

    if not isinstance(frames, torch.Tensor):
        raise H3RuntimeError("video decoder returned a non-tensor value")
    if frames.ndim == 4:
        # The image-only path returns [B,3,H,W].
        if frames.shape[1] != 3:
            raise H3RuntimeError(f"unexpected image decode shape {tuple(frames.shape)}")
        frames = frames[:, :, None]
    if frames.ndim != 5:
        raise H3RuntimeError(f"unexpected video decode shape {tuple(frames.shape)}")
    if frames.shape[1] == 3:
        frames = frames.permute(0, 2, 3, 4, 1)
    elif frames.shape[-1] != 3:
        raise H3RuntimeError(f"video decode has no RGB channel axis: {tuple(frames.shape)}")
    return frames.contiguous().float()


class H3CheckpointVideoVAE:
    """Checkpoint-native visual VAE with exact latent normalization."""

    def __init__(self, partition: str | Path, *, device: str | torch.device) -> None:
        self.path = Path(partition) / "video_vae"
        self.config = _component_config(self.path)
        self.device = torch.device(device)
        self.remote = _load_remote_model(self.path).to(self.device, dtype=torch.float32)
        self.model = getattr(self.remote, "model", self.remote)
        self.mean = torch.tensor(self.config["latents_mean"], dtype=torch.float32)
        self.std = torch.tensor(self.config["latents_std"], dtype=torch.float32)

    def _normalized_rows(self, latent: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        if latent.ndim == 4:
            latent = latent.unsqueeze(0)
        if latent.ndim != 5 or latent.shape[1] != 24:
            raise H3RuntimeError(f"unexpected visual latent shape {tuple(latent.shape)}")
        latent = latent.float().cpu()
        normalized = (latent - self.mean.view(1, 24, 1, 1, 1)) / self.std.view(
            1, 24, 1, 1, 1
        )
        shape = tuple(int(value) for value in normalized.shape[2:])
        return patchify_video_latent(normalized)[0], shape

    @torch.inference_mode()
    def encode_keyframes(
        self,
        images: Sequence[Any],
        *,
        frame_indices: Sequence[int],
    ) -> H3VisualCondition:
        images = tuple(images)
        indices = tuple(int(value) for value in frame_indices)
        if not images or len(images) != len(indices) or len(images) > 2:
            raise H3RuntimeError("FL2VA needs one or two keyframes with matching indices")
        rows = []
        for image in images:
            # The released VAE owns PIL/numpy preprocessing and stochastic
            # posterior sampling.  A private RNG fork makes request order safe.
            devices = [self.device] if self.device.type != "cpu" else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(42)
                latent = self.model.encode_images(image, use_fp16_latent=True)[0]
            encoded, _ = self._normalized_rows(latent)
            rows.append(encoded)
        return H3VisualCondition(torch.cat(rows, dim=0), indices)

    @torch.inference_mode()
    def encode_reference_image(
        self, image: Any
    ) -> tuple[torch.Tensor, H3ReferenceBlock]:
        with torch.random.fork_rng(
            devices=[self.device] if self.device.type != "cpu" else []
        ):
            torch.manual_seed(42)
            latent = self.model.encode_images([image], use_fp16_latent=True)[0]
        rows, (latent_t, latent_h, latent_w) = self._normalized_rows(latent)
        return rows, H3ReferenceBlock(
            "image",
            latent_t=latent_t,
            latent_h=latent_h,
            latent_w=latent_w,
        )

    @torch.inference_mode()
    def encode_reference_video(
        self, frames: np.ndarray
    ) -> tuple[torch.Tensor, H3ReferenceBlock]:
        if not isinstance(frames, np.ndarray) or frames.ndim != 4:
            raise H3RuntimeError("reference video must be a [T,H,W,3] array")
        latent = self.model.encode_videos([frames], use_fp16_latent=True)[0]
        rows, (latent_t, latent_h, latent_w) = self._normalized_rows(latent)
        return rows, H3ReferenceBlock(
            "video",
            latent_t=latent_t,
            latent_h=latent_h,
            latent_w=latent_w,
        )

    @torch.inference_mode()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        from omni_flow.compute_flow.utils.device import DeviceAdapter

        value = latent.to(self.device, dtype=torch.float32)
        value = value * self.std.to(self.device).view(1, 24, 1, 1, 1)
        value = value + self.mean.to(self.device).view(1, 24, 1, 1, 1)
        adapter = DeviceAdapter(self.device)
        with adapter.autocast(dtype=torch.float16, enabled=adapter.is_accelerator):
            decoded = self.model.decode_base(value)
        frames = self.model.processor.revert_tensor(decoded)
        return _normalize_decoded_video(frames)


class H3CheckpointAudioVAE:
    """Checkpoint-native stereo AudioVAE decode adapter."""

    def __init__(self, partition: str | Path, *, device: str | torch.device) -> None:
        self.path = Path(partition) / "audio_vae"
        self.config = _component_config(self.path)
        self.device = torch.device(device)
        self.remote = _load_remote_model(self.path).to(self.device, dtype=torch.float32)
        self.model = getattr(self.remote, "model", self.remote)
        self.mean = torch.tensor(self.config["latents_mean"], dtype=torch.float32)
        self.std = torch.tensor(self.config["latents_std"], dtype=torch.float32)

    @torch.inference_mode()
    def encode_reference(self, waveform: torch.Tensor) -> tuple[torch.Tensor, int]:
        if not isinstance(waveform, torch.Tensor) or waveform.ndim not in {1, 2}:
            raise H3RuntimeError("reference waveform must have shape [C,T] or [T]")
        value = waveform.float()
        if value.ndim == 1:
            value = value[None]
        if value.shape[0] == 1:
            value = value.repeat(2, 1)
        value = value[:2].to(self.device)
        model = self.model
        native = model.preprocess(value.unsqueeze(1), int(self.config["sample_rate"]))
        latent = model.encoder(native)
        if bool(getattr(model, "attn_proj", False)):
            latent = model.pre_block(latent.transpose(1, 2)).transpose(1, 2)
        latent = model.mean_proj(latent).transpose(1, 2).contiguous().float().cpu()
        if latent.ndim != 3 or latent.shape[0] != 2 or latent.shape[2] != 32:
            raise H3RuntimeError(f"unexpected encoded audio shape {tuple(latent.shape)}")
        mean = self.mean.view(1, 1, 32)
        std = self.std.view(1, 1, 32)
        normalized = (latent - mean) / std
        rows = pack_audio_latent(normalized[None])[0]
        return rows, int(latent.shape[1])

    @torch.inference_mode()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        value = latent.to(self.device, dtype=torch.float32)
        value = value * self.std.to(self.device).view(1, 1, 1, 32)
        value = value + self.mean.to(self.device).view(1, 1, 1, 32)
        # Latent shape [B=1, stereo=2, T, 32] becomes two independent
        # decoder batch rows [2,32,T].
        if value.ndim != 4 or value.shape[:2] != (1, 2):
            raise H3RuntimeError(f"unexpected audio latent shape {tuple(value.shape)}")
        native = value[0].permute(0, 2, 1).contiguous()
        waveform = self.remote.decode(native)
        if waveform.ndim != 3 or waveform.shape[1] != 1:
            raise H3RuntimeError(f"unexpected audio decode shape {tuple(waveform.shape)}")
        return waveform[:, 0].float()


class H3TransformersTextEncoder:
    """Qwen3-VL condition encoder returning the unnormalized layer-50 state."""

    selected_layer = 50

    def __init__(self, partition: str | Path, *, device: str | torch.device) -> None:
        self.partition = Path(partition)
        self.device = torch.device(device)
        try:
            from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.partition / "tokenizer", local_files_only=True
            )
            self.processor = AutoProcessor.from_pretrained(
                self.partition / "processor", local_files_only=True
            )
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                self.partition / "text_encoder",
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            ).eval().to(self.device)
        except Exception as exc:
            raise H3RuntimeError("failed to load the H3 Qwen3-VL encoder") from exc

    def _presentation(
        self, prompt: str, images: Sequence[Any]
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if not isinstance(prompt, str) or not prompt:
            raise H3RuntimeError("prompt must be non-empty")
        if not images:
            ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids[0]
            return ids, torch.ones_like(ids), {}
        processed = self.processor.image_processor(images=list(images), return_tensors="pt")
        grids = processed["image_grid_thw"]
        merge = int(self.processor.image_processor.merge_size) ** 2
        ids: list[int] = []
        tags: list[int] = []
        vision_start = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        vision_end = self.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        image_pad = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        for index, grid in enumerate(grids, start=1):
            label = self.tokenizer(
                f"<Picture {index}>: ", add_special_tokens=False
            ).input_ids
            count = int(grid.prod().item()) // merge
            block = [vision_start, *([image_pad] * count), vision_end]
            ids.extend(label)
            tags.extend([1] * len(label))
            ids.extend(block)
            tags.extend([0] * len(block))
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        ids.extend(prompt_ids)
        tags.extend([1] * len(prompt_ids))
        vision = {
            "pixel_values": processed["pixel_values"],
            "image_grid_thw": grids,
        }
        return torch.tensor(ids), torch.tensor(tags), vision

    def _reference_presentation(
        self, prompt: str, references: Sequence[Mapping[str, Any]]
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if not isinstance(prompt, str) or not prompt or not references:
            raise H3RuntimeError("Ref2VA presentation requires prompt and references")
        references = canonicalize_references(references)
        images = [item["image"] for item in references if item["kind"] == "image"]
        videos = [
            item["qwen_frames"] for item in references if item["kind"] == "video"
        ]
        image_counts: list[int] = []
        video_counts: list[list[int]] = []
        vision: dict[str, torch.Tensor] = {}
        merge = int(self.processor.image_processor.merge_size) ** 2
        if images:
            processed = self.processor.image_processor(
                images=list(images), return_tensors="pt"
            )
            image_counts = [int(grid.prod().item()) // merge for grid in processed["image_grid_thw"]]
            vision.update(
                pixel_values=processed["pixel_values"],
                image_grid_thw=processed["image_grid_thw"],
            )
        if videos:
            processed = self.processor.video_processor(
                videos=list(videos),
                return_tensors="pt",
                # Media normalization already selected exactly 2 fps.  A
                # second processor-side sample assumes 24-fps metadata and
                # drops most frames, desynchronizing token blocks/timestamps.
                do_sample_frames=False,
            )
            for grid in processed["video_grid_thw"]:
                temporal, height, width = (int(value) for value in grid.tolist())
                video_counts.append([height * width // merge] * temporal)
            vision.update(
                pixel_values_videos=processed["pixel_values_videos"],
                video_grid_thw=processed["video_grid_thw"],
            )

        ids: list[int] = []
        tags: list[int] = []
        labels = iter(reference_labels(references))
        image_ordinal = 0
        video_ordinal = 0
        vision_start = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        vision_end = self.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        image_pad = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        video_pad = self.tokenizer.convert_tokens_to_ids("<|video_pad|>")

        def append_text(value: str) -> None:
            token_ids = self.tokenizer(value, add_special_tokens=False).input_ids
            ids.extend(token_ids)
            tags.extend([1] * len(token_ids))

        def append_vision(pad: int, count: int) -> None:
            block = [vision_start, *([pad] * count), vision_end]
            ids.extend(block)
            tags.extend([0] * len(block))

        for item in references:
            kind = str(item["kind"])
            if kind == "image":
                image_ordinal += 1
                append_text(f"{next(labels)}: ")
                append_vision(image_pad, image_counts[image_ordinal - 1])
            elif kind == "audio":
                append_text(f"{next(labels)}: ")
            elif kind == "video":
                if item.get("waveform") is not None:
                    append_text(f"{next(labels)}: ")
                video_ordinal += 1
                append_text(f"{next(labels)}: ")
                timestamps = tuple(float(value) for value in item["qwen_timestamps"])
                if len(timestamps) % 2:
                    timestamps = (*timestamps, timestamps[-1])
                merged_times = [
                    (timestamps[index] + timestamps[index + 1]) * 0.5
                    for index in range(0, len(timestamps), 2)
                ]
                counts = video_counts[video_ordinal - 1]
                if len(counts) != len(merged_times):
                    raise H3RuntimeError("Qwen video blocks and timestamps differ")
                for count, timestamp in zip(counts, merged_times):
                    append_text(f"<{timestamp:.1f} seconds>")
                    append_vision(video_pad, count)
            else:
                raise H3RuntimeError(f"unknown Ref2VA presentation kind: {kind}")
        append_text(prompt)
        return torch.tensor(ids), torch.tensor(tags), vision

    @torch.inference_mode()
    def encode(self, prompt: str, images: Sequence[Any] = ()) -> H3TextCondition:
        ids, tags, vision = self._presentation(prompt, images)
        kwargs = {name: value.to(self.device) for name, value in vision.items()}
        output = self.model(
            input_ids=ids[None].to(self.device),
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
            **kwargs,
        )
        hidden_states = output.hidden_states
        if hidden_states is None or len(hidden_states) <= self.selected_layer:
            raise H3RuntimeError("Qwen encoder did not return layer-50 hidden state")
        hidden = hidden_states[self.selected_layer][0]
        if hidden.shape != (ids.numel(), 5120):
            raise H3RuntimeError(f"unexpected Qwen condition shape {tuple(hidden.shape)}")
        return H3TextCondition(hidden.to(torch.bfloat16), tags.long())

    @torch.inference_mode()
    def encode_references(
        self, prompt: str, references: Sequence[Mapping[str, Any]]
    ) -> H3TextCondition:
        ids, tags, vision = self._reference_presentation(prompt, references)
        kwargs = {name: value.to(self.device) for name, value in vision.items()}
        output = self.model(
            input_ids=ids[None].to(self.device),
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
            **kwargs,
        )
        hidden_states = output.hidden_states
        if hidden_states is None or len(hidden_states) <= self.selected_layer:
            raise H3RuntimeError("Qwen encoder did not return layer-50 hidden state")
        hidden = hidden_states[self.selected_layer][0]
        if hidden.shape != (ids.numel(), 5120):
            raise H3RuntimeError(f"unexpected Qwen condition shape {tuple(hidden.shape)}")
        return H3TextCondition(hidden.to(torch.bfloat16), tags.long())


__all__ = (
    "H3CheckpointAudioVAE",
    "H3CheckpointVideoVAE",
    "H3TransformersTextEncoder",
    "_normalize_decoded_video",
    "resolve_h3_partition",
)
