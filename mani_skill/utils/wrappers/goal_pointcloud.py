from __future__ import annotations

import gymnasium as gym
import torch

from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils import common
from mani_skill.utils.geometry.rotation_conversions import (
    quaternion_apply,
    quaternion_invert,
)


def _random_pre_sample(points: torch.Tensor, valid: torch.Tensor, max_points: int):
    batch_size, num_points, _ = points.shape
    max_points = min(max_points, num_points)
    scores = torch.rand(
        (batch_size, num_points), device=points.device, dtype=points.dtype
    )
    scores = scores.masked_fill(~valid, -torch.inf)
    indices = scores.topk(max_points, dim=1).indices
    sampled_points = torch.gather(
        points, 1, indices.unsqueeze(-1).expand(-1, -1, 3)
    )
    sampled_valid = torch.gather(valid, 1, indices)
    return sampled_points, sampled_valid


def _farthest_point_sampling(
    points: torch.Tensor, valid: torch.Tensor, num_points: int
):
    batch_size, max_points, _ = points.shape
    num_points = min(num_points, max_points)
    device = points.device

    selected = torch.zeros(
        (batch_size, num_points), device=device, dtype=torch.long
    )
    selected_valid = torch.zeros(
        (batch_size, num_points), device=device, dtype=torch.bool
    )
    distances = torch.full(
        (batch_size, max_points), torch.inf, device=device, dtype=points.dtype
    )
    distances = distances.masked_fill(~valid, torch.inf)

    initial_scores = torch.rand(
        (batch_size, max_points), device=device, dtype=points.dtype
    ).masked_fill(~valid, -torch.inf)
    farthest = initial_scores.argmax(dim=1)
    batch_indices = torch.arange(batch_size, device=device)

    for index in range(num_points):
        selected[:, index] = farthest
        current_valid = valid[batch_indices, farthest]
        selected_valid[:, index] = current_valid

        current = points[batch_indices, farthest]
        diff = points - current.unsqueeze(1)
        dist = torch.einsum("bnd,bnd->bn", diff, diff)
        distances = torch.minimum(distances, dist)
        distances = distances.masked_fill(~valid, torch.inf)
        distances[batch_indices, farthest] = torch.inf
        farthest = distances.argmax(dim=1)

    sampled = torch.gather(
        points, 1, selected.unsqueeze(-1).expand(-1, -1, 3)
    )
    sampled = sampled.masked_fill(~selected_valid.unsqueeze(-1), 0)
    return sampled, selected_valid


def _sample_fixed_points(
    points: torch.Tensor,
    valid: torch.Tensor,
    num_points: int,
    max_pre_sample: int,
):
    sampled_points, sampled_valid = _random_pre_sample(
        points, valid, max_pre_sample
    )
    return _farthest_point_sampling(sampled_points, sampled_valid, num_points)


class GoalConditionedPointCloudWrapper(gym.ObservationWrapper):
    def __init__(
        self,
        env: gym.Env,
        obj_id: int = 18,
        gripper_ids: tuple[int, ...] = (10, 12, 13, 14, 15),
        num_obj: int = 512,
        num_gripper: int = 256,
        num_env: int = 1024,
        max_pre_sample: int = 8192,
    ) -> None:
        self.base_env: BaseEnv = env.unwrapped
        super().__init__(env)
        self.obj_id = obj_id
        self.gripper_ids = torch.tensor(
            gripper_ids, device=self.base_env.device, dtype=torch.long
        )
        self.num_obj = num_obj
        self.num_gripper = num_gripper
        self.num_env = num_env
        self.max_pre_sample = max_pre_sample
        new_obs = self.observation(self.base_env._init_raw_obs)
        self.base_env.update_obs_space(new_obs)

    def observation(self, observation: dict):
        pointcloud = observation["pointcloud"]
        xyzw = pointcloud["xyzw"].to(self.base_env.device)
        segmentation = pointcloud["segmentation"][..., 0].to(self.base_env.device)
        valid = xyzw[..., 3] > 0

        base_pose = self.base_env.agent.robot.pose.raw_pose
        base_position = base_pose[:, None, :3]
        base_rotation_inv = quaternion_invert(base_pose[:, None, 3:])
        points_base = quaternion_apply(
            base_rotation_inv, xyzw[..., :3] - base_position
        )

        obj_mask = valid & (segmentation == self.obj_id)
        gripper_mask = valid & torch.isin(segmentation, self.gripper_ids)
        env_mask = valid & ~obj_mask & ~gripper_mask

        p_obj, m_obj = _sample_fixed_points(
            points_base, obj_mask, self.num_obj, self.max_pre_sample
        )
        p_gripper, m_gripper = _sample_fixed_points(
            points_base, gripper_mask, self.num_gripper, self.max_pre_sample
        )
        p_env, m_env = _sample_fixed_points(
            points_base, env_mask, self.num_env, self.max_pre_sample
        )

        proprioception = common.flatten_state_dict(
            observation["agent"], use_torch=True, device=self.base_env.device
        )
        raw_counts = torch.stack(
            [
                obj_mask.sum(dim=1),
                gripper_mask.sum(dim=1),
                env_mask.sum(dim=1),
            ],
            dim=1,
        )

        return {
            "P_obj": p_obj,
            "P_gripper": p_gripper,
            "P_env": p_env,
            "M_obj": m_obj,
            "M_gripper": m_gripper,
            "M_env": m_env,
            "proprioception": proprioception,
            "raw_counts": raw_counts,
        }
