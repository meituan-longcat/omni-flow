"""First-image/Qwen conditioning and authoritative camera preprocessing."""

import numpy as np
import torch

from .contracts import geometry


def prepare_condition(request, components, *, device):
    plan = _full_length_geometry(request.num_frames)
    if request.condition_path:
        from safetensors.torch import load_file
        values = load_file(request.condition_path, device="cpu")
    else:
        from PIL import Image
        from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
        with Image.open(request.image) as source:
            image = source.convert("RGB").resize((1344, 768), Image.Resampling.LANCZOS)
        if request.camera:
            poses = np.load(request.camera, allow_pickle=False)
            if poses.shape != (request.num_frames, 4, 4) or not np.isfinite(poses).all():
                raise ValueError("camera must contain one finite C2W 4x4 matrix per source frame")
            if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5):
                raise ValueError("invalid camera homogeneous row")
            rotations = poses[:, :3, :3]
            if not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-4) or not np.allclose(np.linalg.det(rotations), 1, atol=1e-4):
                raise ValueError("camera rotations must be orthonormal with determinant +1")
            if request.interactive:
                raise ValueError("interactive camera cannot be combined with a fixed trajectory")
            poses = torch.from_numpy(poses).float()
            relative = _invert_se3(poses[:1]) @ poses
            relative[0] = torch.eye(4)
            views = _invert_se3(relative)[list(plan.camera_indices)].contiguous()
        else:
            views = torch.eye(4).repeat(plan.rollout_latents, 1, 1)
        K = torch.tensor([[1., 0., .5], [0., 1., .5], [0., 0., 1.]]).repeat(plan.rollout_latents, 1, 1)
        with torch.inference_mode():
            prompt, tags = _encode_joint_prompt_condition(
                image, request.prompt, processor=components.processor,
                tokenizer=components.tokenizer, text_encoder=components.text_encoder, device=device,
            )
            pixels = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)[None, :, None].to(device)
            anchor = encode_vae_condition(components.video_vae, pixels,
                                         (.485, .456, .406), (.229, .224, .225), encode_seed=42)
        values = dict(prompt_embeds=prompt.cpu(), text_token_tags=tags.cpu(),
                      anchor_latents=anchor.cpu(), viewmats=views, K=K)
    return validate_condition(values, request.num_frames)


def validate_condition(values, num_frames, *, max_text_tokens=8192):
    names = {"prompt_embeds", "text_token_tags", "anchor_latents", "viewmats", "K"}
    if set(values) != names:
        raise ValueError(f"condition tensors must be exactly {sorted(names)}")
    values = dict(values)
    prompt, anchor, tags = values["prompt_embeds"], values["anchor_latents"], values["text_token_tags"]
    if prompt.ndim == 2:
        prompt = prompt.unsqueeze(0)
    if anchor.ndim == 4:
        anchor = anchor.unsqueeze(0)
    if prompt.ndim != 3 or prompt.shape[0] != 1 or prompt.shape[2] != 5120 or not 1 <= prompt.shape[1] <= max_text_tokens:
        raise ValueError("prompt must be [1, T<=8192, 5120]")
    if tuple(anchor.shape) != (1, 24, 1, 48, 84):
        raise ValueError("anchor must be [1,24,1,48,84] (768x1344 pixels)")
    if tuple(tags.shape) != (prompt.shape[1],) or not set(tags.tolist()) <= {0, 1}:
        raise ValueError("invalid text token tags")
    rollout = geometry(num_frames)[1]
    if tuple(values["viewmats"].shape) != (rollout, 4, 4) or tuple(values["K"].shape) != (rollout, 3, 3):
        raise ValueError("condition camera count differs from rollout geometry")
    if not all(bool(torch.isfinite(v).all()) for v in values.values()):
        raise ValueError("condition contains non-finite values")
    values.update(prompt_embeds=prompt, anchor_latents=anchor)
    return values


def build_inputs(values, silence, request, *, device):
    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.math import patchify_video_latent
    from .sampler import H3SGFInputs, sample_shifted_timestep, scale_noise

    rng = torch.Generator(device=device).manual_seed(request.seed)
    def random(value):
        return torch.randn(value.shape, device=device, dtype=torch.float32, generator=rng)
    anchor = values["anchor_latents"].to(device).float()
    anchor = scale_noise(anchor, random(anchor), .999)
    audio_time = sample_shifted_timestep(1, 3., device, torch.float32, generator=rng).reshape(())
    audio = scale_noise(silence, random(silence), audio_time)
    views = values["viewmats"].unsqueeze(0).to(device)
    K = values["K"].unsqueeze(0).to(device)
    inputs = H3SGFInputs(values["prompt_embeds"].to(device, torch.bfloat16),
                        values["text_token_tags"].to(device, torch.long), patchify_video_latent(anchor),
                        audio, audio_time, torch.cat((views[:, :1], views), 1),
                        torch.cat((K[:, :1], K), 1), 48, 84, .999, False)
    # Keep SolarWM's exact RNG ordering (all initial noise precedes resampling).
    noise = torch.randn((1, 24, geometry(request.num_frames)[1], 48, 84),
                        device=device, dtype=torch.float32, generator=rng)
    return inputs, noise, rng


def _full_length_geometry(source_frames):
    from types import SimpleNamespace
    decode, rollout, decoded = geometry(source_frames)
    cadence, indices, source_index = (1, 4, 4, 4, 4), [0], 0
    for index in range(rollout - 1):
        source_index += cadence[index % 5]
        indices.append(source_index if source_index < source_frames else indices[-1])
    return SimpleNamespace(decode_latents=decode, rollout_latents=rollout,
                           decoded_frames=decoded, camera_indices=tuple(indices))


def _invert_se3(value):
    output = value.new_zeros(value.shape)
    rotation = value[..., :3, :3].transpose(-1, -2)
    output[..., :3, :3] = rotation
    output[..., :3, 3] = -torch.einsum("...ij,...j->...i", rotation, value[..., :3, 3])
    output[..., 3, 3] = 1
    return output


def _encode_joint_prompt_condition(keyframe, caption, *, processor, tokenizer,
                                   text_encoder, device):
    vision = processor.image_processor(images=[keyframe], return_tensors="pt")
    grid = vision["image_grid_thw"]
    image_tokens = int(grid[0].prod()) // processor.image_processor.merge_size**2
    label = tokenizer("<Picture 1>: ", add_special_tokens=False)["input_ids"]
    visual = ([tokenizer.convert_tokens_to_ids("<|vision_start|>")]
              + [tokenizer.convert_tokens_to_ids("<|image_pad|>")] * image_tokens
              + [tokenizer.convert_tokens_to_ids("<|vision_end|>")])
    text = tokenizer(str(caption), add_special_tokens=False)["input_ids"]
    ids = label + visual + text
    tags = [1] * len(label) + [0] * len(visual) + [1] * len(text)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    token_types = torch.tensor(processor.create_mm_token_type_ids([ids]),
                               dtype=torch.long, device=device)
    outputs = text_encoder.model(
        input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
        mm_token_type_ids=token_types, use_cache=False, output_hidden_states=True,
        pixel_values=vision["pixel_values"].to(device, text_encoder.dtype),
        image_grid_thw=grid.to(device),
    )
    hidden = outputs.hidden_states[50][0].to(torch.bfloat16).contiguous().cpu()
    if tuple(hidden.shape) != (len(ids), 5120):
        raise ValueError("H3 Qwen layer-50 condition shape differs")
    return hidden, torch.tensor(tags, dtype=torch.long)
