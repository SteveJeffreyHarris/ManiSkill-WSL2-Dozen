from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from mani_skill.utils.pointcloud_sampling import sample_fixed_points


def extract_wrist_pointcloud(
    observation: Mapping,
    camera_uid: str,
    obj_id: int,
    gripper_ids: Sequence[int],
    num_obj: int,
    num_gripper: int,
    device: torch.device | str,
    max_pre_sample: int = 8192,
) -> dict[str, torch.Tensor]:
    sensor_data = observation["sensor_data"][camera_uid]
    if "PositionSegmentation" in sensor_data:
        raw = sensor_data["PositionSegmentation"].to(
            device=device, dtype=torch.float32
        )
        position = raw[..., :3] / 1000.0
        segmentation = raw[..., 3].to(device=device, dtype=torch.long)
    else:
        position = sensor_data["position"].to(
            device=device, dtype=torch.float32
        ) / 1000.0
        segmentation = sensor_data["segmentation"].to(
            device=device, dtype=torch.long
        )[..., 0]

    batch_size = position.shape[0]
    points = position.reshape(batch_size, -1, 3)
    segmentation = segmentation.reshape(batch_size, -1)
    valid = (
        (segmentation != 0)
        & torch.isfinite(points).all(dim=-1)
        & (points.abs().sum(dim=-1) > 0)
    )

    gripper_id_tensor = torch.tensor(
        tuple(gripper_ids), device=device, dtype=torch.long
    )
    obj_mask = valid & (segmentation == obj_id)
    gripper_mask = valid & torch.isin(segmentation, gripper_id_tensor)
    p_obj, m_obj = sample_fixed_points(
        points, obj_mask, num_obj, max_pre_sample=max_pre_sample
    )
    p_gripper, m_gripper = sample_fixed_points(
        points, gripper_mask, num_gripper, max_pre_sample=max_pre_sample
    )
    raw_counts = torch.stack(
        [obj_mask.sum(dim=1), gripper_mask.sum(dim=1)], dim=1
    )
    return {
        "P_obj": p_obj,
        "P_gripper": p_gripper,
        "M_obj": m_obj,
        "M_gripper": m_gripper,
        "raw_counts": raw_counts,
    }


def project_goal_to_wrist(
    observation: Mapping,
    goal_world: torch.Tensor,
    camera_uid: str,
) -> torch.Tensor:
    cam2world = observation["sensor_param"][camera_uid]["cam2world_gl"].to(
        device=goal_world.device, dtype=goal_world.dtype
    )
    goal_h = torch.cat(
        [goal_world, torch.ones_like(goal_world[..., :1])], dim=-1
    )
    goal_wrist = torch.linalg.solve(cam2world, goal_h.unsqueeze(-1)).squeeze(-1)
    return goal_wrist[..., :3]


def sample_unit_sphere(
    num_points: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    indices = torch.arange(num_points, device=device, dtype=dtype)
    z = 1 - 2 * (indices + 0.5) / num_points
    theta = torch.pi * (3 - torch.sqrt(torch.tensor(5.0, device=device, dtype=dtype))) * indices
    radius = torch.sqrt(1 - z.square())
    return torch.stack(
        [radius * torch.cos(theta), radius * torch.sin(theta), z], dim=-1
    )


def transform_points_to_wrist(
    observation: Mapping,
    points_world: torch.Tensor,
    camera_uid: str,
) -> torch.Tensor:
    cam2world = observation["sensor_param"][camera_uid]["cam2world_gl"].to(
        device=points_world.device, dtype=points_world.dtype
    )
    world2cam = torch.linalg.inv(cam2world)
    points_h = torch.cat(
        [points_world, torch.ones_like(points_world[..., :1])], dim=-1
    )
    return torch.einsum("bij,bnj->bni", world2cam[:, :3, :], points_h)


def sample_goal_pointcloud(
    observation: Mapping,
    goal_world: torch.Tensor,
    camera_uid: str,
    num_points: int = 128,
    radius: float = 1.0,
) -> torch.Tensor:
    if goal_world.ndim == 1:
        goal_world = goal_world.unsqueeze(0)
    unit_sphere = sample_unit_sphere(
        num_points, goal_world.device, goal_world.dtype
    )
    points_world = goal_world.unsqueeze(1) + radius * unit_sphere.unsqueeze(0)
    return transform_points_to_wrist(observation, points_world, camera_uid)
