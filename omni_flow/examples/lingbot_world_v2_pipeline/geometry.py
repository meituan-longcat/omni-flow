"""Camera interpolation and Pluecker conditioning without an upstream runtime import."""

import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp


def interpolate_poses(poses, count):
    source = np.linspace(0, len(poses) - 1, len(poses))
    target = np.linspace(0, len(poses) - 1, count)
    translations = interp1d(source, poses[:, :3, 3], axis=0, fill_value="extrapolate")(target)
    quats = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
    for index in range(1, len(quats)):
        if np.dot(quats[index], quats[index - 1]) < 0:
            quats[index] *= -1
    rotations = Slerp(source, Rotation.from_quat(quats))(target).as_matrix()
    result = np.tile(np.eye(4, dtype=np.float32), (count, 1, 1))
    result[:, :3, :3], result[:, :3, 3] = rotations, translations
    return result


def relative_framewise(poses):
    poses = torch.as_tensor(poses, dtype=torch.float32)
    rotations = poses[:, :3, :3]
    translations = poses[:, :3, 3:]
    inverse = torch.eye(4).repeat(len(poses), 1, 1)
    inverse[:, :3, :3] = rotations.transpose(1, 2)
    inverse[:, :3, 3:] = -torch.bmm(rotations.transpose(1, 2), translations)
    relative = inverse[0:1] @ poses
    relative[0] = torch.eye(4)
    relative[1:] = torch.bmm(torch.linalg.inv(relative[:-1].clone()), relative[1:].clone())
    norms = torch.linalg.vector_norm(relative[:, :3, 3], dim=-1)
    if norms.max() > 0:
        relative[:, :3, 3] /= norms.max()
    return relative


def transform_intrinsics(intrinsics, height, width):
    values = torch.as_tensor(intrinsics, dtype=torch.float32).reshape(-1, 4)[0]
    values = values * torch.tensor([width / 832, height / 480, width / 832, height / 480])
    return values


def pluecker(poses, intrinsics, height, width, lat_h, lat_w, *, device):
    poses = torch.as_tensor(poses, dtype=torch.float32, device=device)
    K = torch.as_tensor(intrinsics, dtype=torch.float32, device=device)
    yy, xx = torch.meshgrid(torch.arange(height, device=device) + .5,
                            torch.arange(width, device=device) + .5, indexing="ij")
    dirs = torch.stack(((xx.flatten() - K[2]) / K[0],
                        (yy.flatten() - K[3]) / K[1], torch.ones(height * width, device=device)), -1)
    dirs /= torch.linalg.vector_norm(dirs, dim=-1, keepdim=True)
    rays_d = (poses[:, :3, :3] @ dirs.T).transpose(1, 2)
    rays_o = poses[:, :3, 3].unsqueeze(1).expand_as(rays_d)
    value = torch.cat((rays_o, rays_d), -1).reshape(len(poses), lat_h, 8, lat_w, 8, 6)
    value = value.permute(0, 1, 3, 5, 2, 4).reshape(len(poses), lat_h, lat_w, 384)
    return value.permute(3, 0, 1, 2).unsqueeze(0).to(torch.bfloat16)
