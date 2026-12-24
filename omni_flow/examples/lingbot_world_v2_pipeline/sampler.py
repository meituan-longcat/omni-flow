"""Four-step causal-fast sampling with per-chunk clean KV commits."""

import numpy as np
import torch

from .geometry import pluecker


def shifted_schedule(shift=5.0, indices=(0, 179, 358, 679)):
    # Matches the published Flow-UniPC setup; causal-fast only uses x0
    # conversion and forward re-noising, not the multistep solver update.
    base = np.linspace(.999, 0., 1001)[:-1]
    sigmas = shift * base / (1 + (shift - 1) * base)
    selected = torch.tensor(sigmas[list(indices)], dtype=torch.float32)
    timesteps = (selected * 1000).to(torch.int64)
    return timesteps, selected


def _caches(model, frame_tokens, context_len, local_attn_size, padded_latents, device):
    heads, head_dim = model.num_heads, model.dim // model.num_heads
    frames = padded_latents if local_attn_size < 0 else local_attn_size
    self_cache = [{"k": torch.zeros((1, frame_tokens * frames, heads, head_dim),
                                    dtype=torch.bfloat16, device=device),
                   "v": torch.zeros((1, frame_tokens * frames, heads, head_dim),
                                    dtype=torch.bfloat16, device=device),
                   "global_end_index": torch.zeros(1, dtype=torch.long, device=device),
                   "local_end_index": torch.zeros(1, dtype=torch.long, device=device)}
                  for _ in range(model.num_layers)]
    cross_cache = [{"k": torch.zeros((1, model.text_len, heads, head_dim),
                                     dtype=torch.bfloat16, device=device),
                    "v": torch.zeros((1, model.text_len, heads, head_dim),
                                     dtype=torch.bfloat16, device=device),
                    "is_init": torch.zeros(1, dtype=torch.int32, device=device)}
                   for _ in range(model.num_layers)]
    return self_cache, cross_cache


@torch.no_grad()
def sample_chunks(runtime, encoded, request, *, camera, check):
    model, device = runtime.model, runtime.device
    geo = encoded.stream_geometry
    padded, lat_h, lat_w = geo["padded_latents"], geo["lat_h"], geo["lat_w"]
    frame_tokens = lat_h * lat_w // 4
    max_seq_len = 4 * frame_tokens
    generator = torch.Generator(device=device).manual_seed(request.seed)
    noise = torch.randn((16, padded, lat_h, lat_w), generator=generator,
                        dtype=torch.float32, device=device)
    timesteps, sigmas = shifted_schedule()
    timesteps, sigmas = timesteps.to(device), sigmas.to(device)
    context = encoded.prompt_context.to(device=device, dtype=torch.bfloat16)
    self_cache, cross_cache = _caches(model, frame_tokens, context.shape[0],
                                      runtime.local_attn_size, padded, device)
    first_cross = True
    try:
        for index, current in enumerate(noise.split(4, dim=1)):
            check()
            if camera is not None:
                camera.wait_for_playback(index, check)
                camera.wait_for_action(index, check)
                poses, sequence = camera.window(index)
            else:
                poses = encoded.relative_poses[index * 4:(index + 1) * 4]
                sequence = -1
            control = pluecker(poses, encoded.intrinsics, geo["height"], geo["width"],
                               lat_h, lat_w, device=device)
            condition = encoded.condition[:, index * 4:(index + 1) * 4].to(
                device=device, dtype=torch.bfloat16)
            kwargs = dict(context=[context], seq_len=max_seq_len, y=[condition],
                          dit_cond_dict={"c2ws_plucker_emb": (control,)},
                          kv_cache=self_cache, crossattn_cache=cross_cache,
                          current_start=index * 4 * frame_tokens,
                          max_attention_size=frame_tokens * (
                              padded if runtime.local_attn_size < 0 else runtime.local_attn_size),
                          frame_seqlen=frame_tokens)
            for step, (timestep, sigma) in enumerate(zip(timesteps, sigmas)):
                check()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prediction = model(x=[current], t=timestep[None],
                                       cross_attn_first_call=first_cross, **kwargs)[0]
                first_cross = False
                x0 = current - sigma * prediction
                if step + 1 < len(timesteps):
                    current = (1 - sigmas[step + 1]) * x0 + sigmas[step + 1] * torch.randn(
                        x0.shape, generator=generator, device=device, dtype=x0.dtype)
            check()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(x=[x0], t=torch.zeros(1, device=device),
                      cross_attn_first_call=False, **kwargs)
            yield index, x0[None].detach().cpu(), sequence
            del control, condition, current, prediction, x0
    finally:
        del self_cache, cross_cache, noise, context
