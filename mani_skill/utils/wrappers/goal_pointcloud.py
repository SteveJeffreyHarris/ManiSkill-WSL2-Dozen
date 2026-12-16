from __future__ import annotations

import gymnasium as gym
import torch

from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils import common
from mani_skill.utils.pointcloud_sampling import sample_fixed_points
from mani_skill.utils.geometry.rotation_conversions import (
    quaternion_apply,
    quaternion_invert,
)


def _sample_fixed_points(
    points: torch.Tensor,
    valid: torch.Tensor,
    num_points: int,
    max_pre_sample: int,
):
    return sample_fixed_points(points, valid, num_points, max_pre_sample)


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
