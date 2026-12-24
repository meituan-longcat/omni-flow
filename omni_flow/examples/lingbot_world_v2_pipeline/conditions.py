"""Prompt, anchor-frame and fixed-camera preparation."""

import math
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .contracts import latent_geometry
from .geometry import interpolate_poses, relative_framewise, transform_intrinsics


MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
        0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
       3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]


def output_size(image, max_area=480 * 832):
    width, height = image.size
    ratio = height / width
    lat_h = round(math.sqrt(max_area * ratio) // 8 // 2 * 2)
    lat_w = round(math.sqrt(max_area / ratio) // 8 // 2 * 2)
    return lat_h * 8, lat_w * 8, lat_h, lat_w


def _image_tensor(path):
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32).copy()
    return torch.from_numpy(array).permute(2, 0, 1).div_(127.5).sub_(1)


def prepare_condition(request, components, *, device):
    image = Image.open(request.image).convert("RGB")
    height, width, lat_h, lat_w = output_size(image)
    required, padded, _ = latent_geometry(request.num_frames)
    total_frames = (padded - 1) * 4 + 1
    pixels = _image_tensor(request.image).to(device)
    pixels = F.interpolate(pixels[None], size=(height, width), mode="bicubic", align_corners=False)[0]
    video = torch.zeros((1, 3, total_frames, height, width), device=device)
    video[:, :, 0] = pixels
    with torch.no_grad():
        prompt = components.text_encoder([request.prompt], device)[0].cpu()
        posterior = components.vae.encode(video).latent_dist.mode()
        mean = torch.tensor(MEAN, device=device).view(1, 16, 1, 1, 1)
        std = torch.tensor(STD, device=device).view(1, 16, 1, 1, 1)
        anchor = ((posterior - mean) / std).cpu()[0]
    del video, pixels, posterior
    mask = torch.zeros((4, padded, lat_h, lat_w), dtype=anchor.dtype)
    mask[:, 0] = 1
    condition = torch.cat((mask, anchor), dim=0)
    result = {"prompt_context": prompt, "condition": condition,
              "stream_geometry": {"height": height, "width": width,
                                  "lat_h": lat_h, "lat_w": lat_w,
                                  "required_latents": required, "padded_latents": padded}}
    if request.interactive:
        # Official 480x832 camera calibration, scaled to the admitted geometry.
        intrinsic = np.array([415.5298, 415.6922, 415.77786, 239.77779], np.float32)
        result["intrinsics"] = transform_intrinsics(intrinsic, height, width)
        result["relative_poses"] = torch.empty((0, 4, 4))
    else:
        poses_path, intrinsics_path = (request.action_path + "/poses.npy",
                                       request.action_path + "/intrinsics.npy")
        poses, intrinsics = np.load(poses_path), np.load(intrinsics_path)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < request.num_frames:
            raise ValueError("poses.npy must contain at least num_frames C2W matrices")
        sampled = interpolate_poses(poses[:request.num_frames], required)
        relative = relative_framewise(sampled)
        if padded > required:
            relative = torch.cat((relative, torch.eye(4).repeat(padded - required, 1, 1)))
        result["relative_poses"] = relative
        result["intrinsics"] = transform_intrinsics(intrinsics, height, width)
    return result


def validate_condition(values, request):
    _, padded, _ = latent_geometry(request.num_frames)
    geo = values["stream_geometry"]
    expected = (20, padded, geo["lat_h"], geo["lat_w"])
    if tuple(values["condition"].shape) != expected or values["prompt_context"].ndim != 2:
        raise ValueError("encoded LingBot condition shape differs from geometry")
    if tuple(values["intrinsics"].shape) != (4,):
        raise ValueError("intrinsics must contain fx,fy,cx,cy")
    return SimpleNamespace(**values)

