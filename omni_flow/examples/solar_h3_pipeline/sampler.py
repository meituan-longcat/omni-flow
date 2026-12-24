"""Standalone four-step SGF sampler and W6 raw-KV attention."""

from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
import math

import numpy as np
import torch
from torch.nn import functional as F

from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.layout import build_fl2va_layout
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.math import (
    H3ShapePlan, patchify_video_latent, unpatchify_video_tokens,
)


@dataclass
class H3SGFInputs:
    prompt: torch.Tensor
    text_tags: torch.Tensor
    anchor_rows: torch.Tensor
    audio_rows: torch.Tensor
    audio_timestep: torch.Tensor
    camera_viewmats: torch.Tensor
    camera_K: torch.Tensor
    latent_height: int
    latent_width: int
    keyframe_timestep: float = .999
    sp_enabled: bool = False


def _broadcast(value, sample):
    value = torch.as_tensor(value, device=sample.device, dtype=sample.dtype)
    while value.ndim < sample.ndim:
        value = value.unsqueeze(-1)
    return value


def scale_noise(clean, noise, timestep):
    time = _broadcast(timestep, clean)
    return time * clean + (1 - time) * noise


def sample_shifted_timestep(batch, shift, device, dtype, generator=None):
    sigma = torch.rand((batch,), device=device, dtype=dtype, generator=generator)
    sigma = shift * sigma / (1 + (shift - 1) * sigma)
    return 1 - sigma


def _schedule(device):
    sigma = torch.linspace(1, 0, 5, device=device)
    sigma = 12 * sigma / (1 + 11 * sigma)
    return 1 - sigma[:-1]


def _shape(frames, audio_steps):
    h, w = 48, 84
    return H3ShapePlan(4., 768, 1344, 0, 0, frames, h, w, audio_steps,
                       frames * (h // 2) * (w // 2), 2 * audio_steps)


def _layout(inputs, timestep):
    audio_steps = inputs.audio_rows.shape[1] // 2
    layout = build_fl2va_layout(_shape(5, audio_steps), text_tags=inputs.text_tags.cpu(),
                                keyframe_indices=(0,))
    used = layout.used_length
    row_times = torch.empty(used, device=inputs.prompt.device, dtype=torch.float32)
    row_times[layout.text_indices] = 1.
    condition_count = inputs.anchor_rows.shape[1]
    row_times[layout.video_indices[:condition_count]] = inputs.keyframe_timestep
    row_times[layout.audio_indices] = inputs.audio_timestep
    row_times[layout.video_indices[condition_count:]] = timestep
    times, inverse = torch.unique(row_times, sorted=True, return_inverse=True)
    return layout, times, inverse


@dataclass
class _RawKVCache:
    layers: dict = field(default_factory=dict)

    def history(self, layer, chunk):
        values = self.layers.get(layer, [])
        expected = list(range(max(0, chunk - 5), chunk))
        if [item[0] for item in values] != expected:
            raise RuntimeError(f"W6 KV history differs at layer={layer}, chunk={chunk}")
        return values

    def commit(self, layer, chunk, key, value):
        prior = self.history(layer, chunk)
        self.layers[layer] = [*prior, (chunk, key.detach().clone(), value.detach().clone())][-5:]

    def clear(self):
        self.layers.clear()


@dataclass
class _AttentionControl:
    layer_layout: object
    viewmats: torch.Tensor
    intrinsics: torch.Tensor
    chunk: int
    cache: _RawKVCache
    commit: bool
    prefix_rotary: tuple
    window_rotaries: dict


_CONTROL = ContextVar("omni_flow_solar_h3_stage2_attention", default=None)


def _video_positions(frames, height, width, origin):
    sqrt_area = math.sqrt(height * width)
    axes = []
    for length in (height, width):
        ratio = length / sqrt_area
        left = (1 - ratio) / 2
        axes.append(torch.from_numpy(np.linspace(left, left + ratio, length // 2,
                                                endpoint=False) * 32).double())
    hh, ww = torch.meshgrid(*axes, indexing="ij")
    spatial = torch.stack((hh.flatten(), ww.flatten()), -1)
    spans = torch.tensor([5 / 3 * (1, 4, 4, 4, 4)[i % 5] for i in range(frames)]).double()
    times = origin + torch.cat((torch.zeros(1).double(), spans[:-1].cumsum(0)))
    result = torch.empty(frames, spatial.shape[0], 3, dtype=torch.float64)
    result[..., 0] = times[:, None]
    result[..., 1:] = spatial[None]
    return result.reshape(-1, 3)


def _apply_rotary(value, rotary):
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
    return _apply_rotary_emb(value, *rotary)


def _project(features, matrix):
    b, h, s, width = features.shape
    size = matrix.shape[-1]
    values = features.reshape(b, h, s, width // size, size)
    return torch.einsum("bsij,bhspj->bhspi", matrix.to(features), values).reshape(features.shape)


def _camera_transforms(viewmats, intrinsics):
    views = viewmats.float().clone()
    translation = views[..., :3, 3]
    norm = torch.linalg.vector_norm(translation, dim=-1, keepdim=True)
    views[..., :3, 3] = translation * torch.where(
        norm > 0, torch.log1p(norm) / (4 * norm.clamp_min(torch.finfo(torch.float32).tiny)),
        torch.zeros_like(norm))
    k = torch.zeros_like(intrinsics.float())
    k[..., 0, 0] = 969.6969696969696 / 1920
    k[..., 1, 1] = 969.6969696969696 / 1080
    k[..., 2, 2] = 1
    lifted = torch.zeros((*k.shape[:-2], 4, 4), device=k.device)
    lifted[..., :3, :3], lifted[..., 3, 3] = k, 1
    inv_k = torch.zeros_like(k)
    inv_k[..., 0, 0], inv_k[..., 1, 1], inv_k[..., 2, 2] = 1/k[..., 0, 0], 1/k[..., 1, 1], 1
    inv_lifted = torch.zeros_like(lifted)
    inv_lifted[..., :3, :3], inv_lifted[..., 3, 3] = inv_k, 1
    inverse = torch.zeros_like(views)
    rotation = views[..., :3, :3].transpose(-1, -2)
    inverse[..., :3, :3] = rotation
    inverse[..., :3, 3] = -torch.einsum("...ij,...j->...i", rotation, views[..., :3, 3])
    inverse[..., 3, 3] = 1
    projection = lifted @ views
    return projection.transpose(-1, -2), inverse @ inv_lifted, projection


def _camera_qkv(q, k, v, qcamera, kcamera):
    qmat, _, outmat = _camera_transforms(*qcamera)
    _, kvmat, _ = _camera_transforms(*kcamera)
    def suffix(value, matrix):
        return torch.cat((value[..., :96], _project(value[..., 96:128], matrix)), -1)
    return suffix(q, qmat), suffix(k, kvmat), suffix(v, kvmat), partial(suffix, matrix=outmat)


def _attend(q, k, v):
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                          v.transpose(1, 2)).transpose(1, 2)


def _segment(q, k, v, qrotary, krotary, qcamera, kcamera):
    q, k = _apply_rotary(q, qrotary), _apply_rotary(k, krotary)
    q, k, v, restore = _camera_qkv(q.transpose(1, 2), k.transpose(1, 2),
                                   v.transpose(1, 2), qcamera, kcamera)
    output = _attend(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return restore(output.transpose(1, 2)).transpose(1, 2)


class _Stage2Processor:
    def __init__(self, layer):
        self.layer = layer

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        control = _CONTROL.get()
        if control is None:
            raise RuntimeError("Stage2 attention used outside an SGF request")
        if attn.fused_projections:
            q, k, v = attn.to_qkv(hidden_states).chunk(3, -1)
        else:
            q, k, v = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
        q = attn.norm_q(q.unflatten(-1, (attn.heads, -1)))
        k = attn.norm_k(k.unflatten(-1, (attn.heads, -1)))
        v = v.unflatten(-1, (attn.heads, -1))
        layout = control.layer_layout
        condition = int(layout.text_indices.numel() + layout.video_indices.numel() - layout.video_update_mask.sum())
        prefix = condition + int(layout.audio_indices.numel())
        rows = 5 * 24 * 42
        batch = q.shape[0]
        prefix_views = torch.eye(4, device=q.device).repeat(batch, prefix, 1, 1)
        prefix_k = torch.eye(3, device=q.device).repeat(batch, prefix, 1, 1)
        anchors = layout.video_indices[~layout.video_update_mask].to(q.device)
        prefix_views[:, anchors] = control.viewmats[:, :1]
        prefix_k[:, anchors] = control.intrinsics[:, :1]
        prefix_camera = (prefix_views, prefix_k)
        outputs = [_segment(q[:, :condition], k[:, :condition], v[:, :condition],
                            tuple(x[:condition] for x in control.prefix_rotary),
                            tuple(x[:condition] for x in control.prefix_rotary),
                            (prefix_views[:, :condition], prefix_k[:, :condition]),
                            (prefix_views[:, :condition], prefix_k[:, :condition]))]
        if prefix > condition:
            outputs.append(_segment(q[:, condition:prefix], k[:, :prefix], v[:, :prefix],
                                    tuple(x[condition:prefix] for x in control.prefix_rotary),
                                    control.prefix_rotary,
                                    (prefix_views[:, condition:prefix], prefix_k[:, condition:prefix]),
                                    prefix_camera))
        history = control.cache.history(self.layer, control.chunk)
        history_k = torch.cat([x[1] for x in history], 1) if history else k[:, :0]
        history_v = torch.cat([x[2] for x in history], 1) if history else v[:, :0]
        first = max(0, control.chunk - 5)
        local_frames = (control.chunk - first + 1) * 5
        current_views = control.viewmats[:, 1 + control.chunk*5:1 + (control.chunk+1)*5].repeat_interleave(1008, 1)
        current_k = control.intrinsics[:, 1 + control.chunk*5:1 + (control.chunk+1)*5].repeat_interleave(1008, 1)
        window_views = control.viewmats[:, 1 + first*5:1 + (control.chunk+1)*5].repeat_interleave(1008, 1)
        window_k = control.intrinsics[:, 1 + first*5:1 + (control.chunk+1)*5].repeat_interleave(1008, 1)
        key = torch.cat((k[:, :prefix], history_k, k[:, prefix:prefix+rows]), 1)
        value = torch.cat((v[:, :prefix], history_v, v[:, prefix:prefix+rows]), 1)
        rotary = control.window_rotaries[local_frames]
        qrotary = tuple(x[-rows:] for x in rotary)
        krotary = tuple(torch.cat((p, x), 0) for p, x in zip(control.prefix_rotary, rotary))
        key_camera = (torch.cat((prefix_views, window_views), 1),
                      torch.cat((prefix_k, window_k), 1))
        outputs.append(_segment(q[:, prefix:prefix+rows], key, value, qrotary, krotary,
                                (current_views, current_k), key_camera))
        if control.commit:
            control.cache.commit(self.layer, control.chunk, k[:, prefix:prefix+rows], v[:, prefix:prefix+rows])
        output = torch.cat(outputs, 1).flatten(2, 3).type_as(q)
        return attn.to_out[1](attn.to_out[0](output))


def install_stage2_attention(model):
    for index, block in enumerate(model.transformer_blocks):
        block.attn.set_processor(_Stage2Processor(index))


def _student_forward(student, inputs, noisy, timestep, chunk, cache, commit=False):
    layout, times, indices = _layout(inputs, timestep)
    used = layout.used_length
    positions = layout.position_ids[:used].to(inputs.prompt.device)
    prefix = int(layout.text_indices.numel() + inputs.anchor_rows.shape[1] + layout.audio_indices.numel())
    prefix_rotary = student.rope(positions[:prefix])
    window_rotaries = {frames: student.rope(_video_positions(frames, 48, 84,
                         float(layout.text_indices.numel())).to(inputs.prompt.device))
                        for frames in (5, 10, 15, 20, 25, 30)}
    control = _AttentionControl(layout, inputs.camera_viewmats, inputs.camera_K, chunk,
                                cache, commit, prefix_rotary, window_rotaries)
    token = _CONTROL.set(control)
    try:
        prediction, _ = student(
            hidden_states=torch.cat((inputs.anchor_rows, patchify_video_latent(noisy)), 1),
            audio_hidden_states=inputs.audio_rows,
            encoder_hidden_states=inputs.prompt,
            timestep=times,
            timestep_indices=indices,
            token_tags=layout.token_tags[:used].to(inputs.prompt.device),
            position_ids=positions,
            video_indices=layout.video_indices.to(inputs.prompt.device),
            audio_indices=layout.audio_indices.to(inputs.prompt.device),
            text_indices=layout.text_indices.to(inputs.prompt.device),
            return_dict=False,
        )
    finally:
        _CONTROL.reset(token)
    target = prediction[:, inputs.anchor_rows.shape[1]:]
    velocity = unpatchify_video_tokens(target, frames=5, height=48, width=84)
    return noisy + (1 - _broadcast(timestep, noisy)) * velocity


def sample_chunks(student, inputs, noise, *, generator, check=lambda: None, camera=None):
    count = noise.shape[2]
    if count <= 0 or count % 5 or inputs.sp_enabled:
        raise ValueError("SGF requires complete five-latent chunks with SP=1")
    cache = _RawKVCache()
    try:
        for index, start in enumerate(range(0, count, 5)):
            if camera is not None:
                camera.wait_for_playback(index, check)
            with torch.no_grad():
                control_sequence = -1
                if camera is not None:
                    views, control_sequence = camera.window(index)
                    inputs.camera_viewmats[:, 1+start:1+start+5].copy_(
                        torch.from_numpy(views).to(inputs.prompt.device).unsqueeze(0))
                current = noise[:, :, start:start+5]
                clean = None
                for step, timestep in enumerate(_schedule(noise.device)):
                    check()
                    clean = _student_forward(student, inputs, current, timestep, index, cache)
                    if not bool(torch.isfinite(clean).all()):
                        raise FloatingPointError(f"non-finite SGF chunk {index}, step {step}")
                    if step < 3:
                        current = scale_noise(clean, torch.randn(clean.shape, device=clean.device,
                                              dtype=clean.dtype, generator=generator),
                                              _schedule(noise.device)[step+1])
                check()
                _student_forward(student, inputs, clean, noise.new_tensor(1.), index, cache, True)
                chunk = clean.detach().cpu()
            check()
            yield index, chunk, control_sequence
    finally:
        cache.clear()
