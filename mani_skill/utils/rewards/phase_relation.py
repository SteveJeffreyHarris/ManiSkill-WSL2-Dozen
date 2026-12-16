from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import gymnasium as gym
import torch

from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.rewards.pointcloud_relation import (
    _rbf_mmd,
    soft_cross_distance_field,
)
from mani_skill.utils.wrappers.wrist_pointcloud import (
    extract_wrist_pointcloud,
    sample_goal_pointcloud,
)


def _expand_batch(value: torch.Tensor, batch_size: int) -> torch.Tensor:
    if value.ndim == 1:
        value = value.unsqueeze(0)
    if value.shape[0] == 1 and batch_size > 1:
        return value.expand(batch_size, *value.shape[1:])
    return value


def _field_mmd(
    current: torch.Tensor,
    current_mask: torch.Tensor,
    goal: torch.Tensor,
    goal_mask: torch.Tensor,
    bandwidth_scales: tuple[float, ...],
) -> torch.Tensor:
    goal = _expand_batch(goal, current.shape[0])
    goal_mask = _expand_batch(goal_mask, current.shape[0])
    return _rbf_mmd(
        current,
        goal,
        current_mask,
        goal_mask,
        bandwidth_scales=bandwidth_scales,
    )


def compute_go_fields(
    p_obj: torch.Tensor,
    m_obj: torch.Tensor,
    p_gripper: torch.Tensor,
    m_gripper: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g2o, g2o_mask = soft_cross_distance_field(
        p_gripper, p_obj, m_gripper, m_obj, temperature=temperature
    )
    o2g, o2g_mask = soft_cross_distance_field(
        p_obj, p_gripper, m_obj, m_gripper, temperature=temperature
    )
    return g2o, g2o_mask, o2g, o2g_mask


def compute_oo_fields(
    p_obj: torch.Tensor,
    m_obj: torch.Tensor,
    p_goal: torch.Tensor,
    m_goal: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    o2g, o2g_mask = soft_cross_distance_field(
        p_obj, p_goal, m_obj, m_goal, temperature=temperature
    )
    goal2obj, goal2obj_mask = soft_cross_distance_field(
        p_goal, p_obj, m_goal, m_obj, temperature=temperature
    )
    return o2g, o2g_mask, goal2obj, goal2obj_mask


def compute_oo_field(
    p_obj: torch.Tensor,
    m_obj: torch.Tensor,
    p_goal: torch.Tensor,
    m_goal: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return soft_cross_distance_field(
        p_obj, p_goal, m_obj, m_goal, temperature=temperature
    )


class WristPhaseRelationRewardWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        bank_dir: str | Path,
        camera_uid: str = "hand_camera",
        obj_id: int = 18,
        gripper_ids: Sequence[int] = (10, 12, 13, 14, 15),
        num_obj: int = 512,
        num_gripper: int = 256,
        num_goal: int = 128,
        max_pre_sample: int = 8192,
        temperature: float = 0.02,
        sigma_go: float = 1.5,
        sigma_oo: float = 1.5,
        reward_mapping: str = "linear",
        mmd_scale_go: float = 3.0,
        mmd_scale_oo: float = 3.0,
        bandwidth_scales: tuple[float, ...] = (0.5, 1.0, 2.0),
        relation_weight_go: float = 1.0,
        relation_weight_oo: float = 1.0,
        force_weight_stage1: float = 1.0,
        force_weight_stage2: float = 0.1,
        phase_threshold: float = 0.8,
        phase_consecutive_steps: int = 2,
        escape_threshold: float = 5e-3,
        escape_steps: int = 5,
        escape_weight: float = 0.01,
        fixed_phase: int | None = None,
    ) -> None:
        super().__init__(env)
        self.base_env: BaseEnv = env.unwrapped
        self.device = self.base_env.device
        self.num_envs = self.base_env.num_envs
        self.camera_uid = camera_uid
        self.obj_id = obj_id
        self.gripper_ids = tuple(gripper_ids)
        self.num_obj = num_obj
        self.num_gripper = num_gripper
        self.num_goal = num_goal
        self.max_pre_sample = max_pre_sample
        self.temperature = temperature
        self.sigma_go = sigma_go
        self.sigma_oo = sigma_oo
        if reward_mapping not in ("exp", "linear"):
            raise ValueError("reward_mapping must be 'exp' or 'linear'")
        if mmd_scale_go <= 0 or mmd_scale_oo <= 0:
            raise ValueError("mmd_scale_go and mmd_scale_oo must be positive")
        self.reward_mapping = reward_mapping
        self.mmd_scale_go = mmd_scale_go
        self.mmd_scale_oo = mmd_scale_oo
        self.bandwidth_scales = bandwidth_scales
        self.relation_weights = torch.tensor(
            [relation_weight_go, relation_weight_oo],
            device=self.device,
            dtype=torch.float32,
        )
        self.force_weights = torch.tensor(
            [force_weight_stage1, force_weight_stage2],
            device=self.device,
            dtype=torch.float32,
        )
        self.phase_threshold = phase_threshold
        self.phase_consecutive_steps = phase_consecutive_steps
        self.escape_threshold = escape_threshold
        self.escape_steps = escape_steps
        self.escape_weight = escape_weight
        if fixed_phase not in (None, 0, 1):
            raise ValueError("fixed_phase must be None, 0, or 1")
        self.fixed_phase = fixed_phase

        self.bank_go = self._load_bank(Path(bank_dir), 40)
        self.bank_oo = self._load_bank(Path(bank_dir), 74)
        self._policy_observation(self.base_env._init_raw_obs)

        self.phase_index = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self.phase_consecutive_count = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self.stagnation_count = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self.previous_relation_reward = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        self.previous_relation_valid = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )

    def _load_bank(self, bank_dir: Path, frame: int) -> dict[str, torch.Tensor]:
        candidates = sorted(bank_dir.glob(f"*_frame_{frame:03d}.pt"))
        if not candidates:
            raise FileNotFoundError(
                f"No wrist relation bank file found for frame {frame} in {bank_dir}"
            )
        bank = torch.load(candidates[0], map_location=self.device, weights_only=False)
        required = {"P_obj", "M_obj"}
        if frame == 40:
            required.update({"P_gripper", "M_gripper"})
        else:
            required.update(
                {
                    "P_goal",
                    "M_goal",
                    "phi_o2g",
                    "mask_o2g",
                    "phi_goal2obj",
                    "mask_goal2obj",
                }
            )
        missing = required.difference(bank)
        if missing:
            raise KeyError(f"Bank frame {frame} is missing keys: {sorted(missing)}")
        if frame == 74 and bank["P_goal"].shape[1] != self.num_goal:
            raise ValueError(
                f"OO bank has {bank['P_goal'].shape[1]} goal points, "
                f"but the wrapper expects {self.num_goal}"
            )
        return {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in bank.items()
        }

    def _reset_state(self, env_idx: torch.Tensor | None = None) -> None:
        if env_idx is None:
            self.phase_index.zero_()
            self.phase_consecutive_count.zero_()
            self.stagnation_count.zero_()
            self.previous_relation_reward.zero_()
            self.previous_relation_valid.zero_()
            if self.fixed_phase is not None:
                self.phase_index.fill_(self.fixed_phase)
            return
        env_idx = torch.as_tensor(env_idx, device=self.device, dtype=torch.long)
        self.phase_index[env_idx] = 0 if self.fixed_phase is None else self.fixed_phase
        self.phase_consecutive_count[env_idx] = 0
        self.stagnation_count[env_idx] = 0
        self.previous_relation_reward[env_idx] = 0
        self.previous_relation_valid[env_idx] = False

    def _pointcloud(self, observation: Mapping) -> dict[str, torch.Tensor]:
        return extract_wrist_pointcloud(
            observation,
            camera_uid=self.camera_uid,
            obj_id=self.obj_id,
            gripper_ids=self.gripper_ids,
            num_obj=self.num_obj,
            num_gripper=self.num_gripper,
            device=self.device,
            max_pre_sample=self.max_pre_sample,
        )

    def _policy_observation(self, observation: Mapping) -> Mapping:
        camera_data = observation["sensor_data"][self.camera_uid]
        if "rgb" not in camera_data and "Color" in camera_data:
            camera_data["rgb"] = camera_data["Color"][..., :3]
        return observation

    def _goal_pointcloud(self, observation: Mapping) -> tuple[torch.Tensor, torch.Tensor]:
        goal_world = self.base_env.goal_site.pose.p.to(
            device=self.device, dtype=torch.float32
        )
        goal_wrist = sample_goal_pointcloud(
            observation,
            goal_world,
            self.camera_uid,
            num_points=self.num_goal,
            radius=float(self.base_env.goal_thresh),
        )
        goal_mask = torch.ones(
            (self.num_envs, self.num_goal), device=self.device, dtype=torch.bool
        )
        return goal_wrist, goal_mask

    def _map_distance(
        self,
        distance: torch.Tensor,
        mmd_scale: float,
        sigma: float,
    ) -> torch.Tensor:
        if self.reward_mapping == "linear":
            return torch.clamp(1.0 - distance / mmd_scale, 0.0, 1.0)
        return torch.exp(-distance / (2 * sigma**2))

    def _relation(self, observation: Mapping, pointcloud: Mapping[str, torch.Tensor]):
        g2o, g2o_mask, o2g, o2g_mask = compute_go_fields(
            pointcloud["P_obj"],
            pointcloud["M_obj"],
            pointcloud["P_gripper"],
            pointcloud["M_gripper"],
            self.temperature,
        )
        go_distance = _field_mmd(
            g2o,
            g2o_mask,
            self.bank_go["phi_g2o"],
            self.bank_go["mask_g2o"],
            self.bandwidth_scales,
        ) + _field_mmd(
            o2g,
            o2g_mask,
            self.bank_go["phi_o2g"],
            self.bank_go["mask_o2g"],
            self.bandwidth_scales,
        )
        go_reward = self._map_distance(
            go_distance, self.mmd_scale_go, self.sigma_go
        )
        valid_go = pointcloud["M_obj"].any(dim=1) & pointcloud["M_gripper"].any(dim=1)
        self.current_go_relation_reward = go_reward

        oo_reward = torch.zeros_like(go_reward)
        oo_distance = torch.zeros_like(go_reward)
        valid_oo = torch.zeros_like(valid_go)
        phase1_mask = self.phase_index == 1
        if phase1_mask.any():
            p_goal, m_goal = self._goal_pointcloud(observation)
            o2g, o2g_mask, goal2obj, goal2obj_mask = compute_oo_fields(
                pointcloud["P_obj"][phase1_mask],
                pointcloud["M_obj"][phase1_mask],
                p_goal[phase1_mask],
                m_goal[phase1_mask],
                self.temperature,
            )
            oo_distance[phase1_mask] = _field_mmd(
                o2g,
                o2g_mask,
                self.bank_oo["phi_o2g"],
                self.bank_oo["mask_o2g"],
                self.bandwidth_scales,
            ) + _field_mmd(
                goal2obj,
                goal2obj_mask,
                self.bank_oo["phi_goal2obj"],
                self.bank_oo["mask_goal2obj"],
                self.bandwidth_scales,
            )
            valid_oo[phase1_mask] = pointcloud["M_obj"][phase1_mask].any(dim=1)
            oo_reward[phase1_mask] = torch.where(
                valid_oo[phase1_mask],
                self._map_distance(
                    oo_distance[phase1_mask], self.mmd_scale_oo, self.sigma_oo
                ),
                torch.zeros_like(oo_distance[phase1_mask]),
            )
        self.current_oo_relation_reward = oo_reward

        relation_reward = (
            self.relation_weights[0] * go_reward
            + self.relation_weights[1] * oo_reward
        )
        relation_distance = go_distance + oo_distance
        valid_relation = valid_go | valid_oo
        relation_reward = torch.where(
            valid_relation, relation_reward, torch.zeros_like(relation_reward)
        )
        return relation_reward, relation_distance, valid_relation

    def _escape_reward(
        self,
        relation_reward: torch.Tensor,
        valid_relation: torch.Tensor,
    ) -> torch.Tensor:
        delta = (
            relation_reward - self.previous_relation_reward
        ).abs()
        comparable = self.previous_relation_valid & valid_relation
        self.stagnation_count = torch.where(
            comparable & (delta < self.escape_threshold),
            self.stagnation_count + 1,
            torch.zeros_like(self.stagnation_count),
        )
        penalty_steps = (
            self.stagnation_count - self.escape_steps + 1
        ).float()
        escape_reward = torch.where(
            self.stagnation_count >= self.escape_steps,
            -self.escape_weight * penalty_steps,
            torch.zeros_like(delta),
        )
        self.previous_relation_reward = relation_reward
        self.previous_relation_valid = valid_relation
        return escape_reward

    def _update_phase(
        self,
        relation_reward: torch.Tensor,
        is_grasped: torch.Tensor,
    ) -> None:
        if self.fixed_phase is not None:
            return
        can_switch = self.phase_index == 0
        threshold_hit = (
            can_switch
            & (relation_reward >= self.phase_threshold)
            & is_grasped.to(dtype=torch.bool)
        )
        self.phase_consecutive_count = torch.where(
            threshold_hit,
            self.phase_consecutive_count + 1,
            torch.zeros_like(self.phase_consecutive_count),
        )
        switch = (
            can_switch
            & (self.phase_consecutive_count >= self.phase_consecutive_steps)
        )
        self.phase_index = self.phase_index + switch.to(torch.long)
        self.phase_consecutive_count = torch.where(
            switch, torch.zeros_like(self.phase_consecutive_count), self.phase_consecutive_count
        )
        self.stagnation_count = torch.where(
            switch, torch.zeros_like(self.stagnation_count), self.stagnation_count
        )
        self.previous_relation_valid = torch.where(
            switch,
            torch.zeros_like(self.previous_relation_valid),
            self.previous_relation_valid,
        )

    def _add_info(
        self,
        info: dict,
        pointcloud: Mapping[str, torch.Tensor],
        relation_reward: torch.Tensor,
        relation_distance: torch.Tensor,
        valid_relation: torch.Tensor,
        force_reward: torch.Tensor,
        success_reward: torch.Tensor,
        escape_reward: torch.Tensor,
        combined_reward: torch.Tensor,
    ) -> dict:
        info["pointcloud_raw_counts"] = pointcloud["raw_counts"]
        info["relation_reward"] = relation_reward
        info["relation_distance"] = relation_distance
        info["relation_valid"] = valid_relation
        info["force_reward"] = force_reward
        info["success_reward"] = success_reward
        info["escape_reward"] = escape_reward
        info["combined_reward"] = combined_reward
        info["phase_index"] = self.phase_index.clone()
        info["next_phase_index"] = self.phase_index.clone()
        info["phase_consecutive_count"] = self.phase_consecutive_count.clone()
        info["stagnation_count"] = self.stagnation_count.clone()
        return info

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        observation, info = self.env.reset(seed=seed, options=options)
        env_idx = options.get("env_idx") if options is not None else None
        self._reset_state(env_idx)
        pointcloud = self._pointcloud(observation)
        relation_reward, relation_distance, valid_relation = self._relation(
            observation, pointcloud
        )
        force_reward = torch.as_tensor(
            info.get(
                "is_grasped",
                torch.zeros(self.num_envs, device=self.device),
            ),
            device=self.device,
            dtype=torch.float32,
        ).reshape(-1)
        success_reward = torch.as_tensor(
            info.get(
                "success",
                torch.zeros(self.num_envs, device=self.device),
            ),
            device=self.device,
            dtype=torch.float32,
        ).reshape(-1)
        escape_reward = torch.zeros_like(relation_reward)
        combined_reward = (
            relation_reward
            + self.force_weights[self.phase_index] * force_reward
            + success_reward
            + escape_reward
        )
        self.previous_relation_reward = relation_reward
        self.previous_relation_valid = valid_relation
        info = self._add_info(
            info,
            pointcloud,
            relation_reward,
            relation_distance,
            valid_relation,
            force_reward,
            success_reward,
            escape_reward,
            combined_reward,
        )
        return self._policy_observation(observation), info

    def step(self, action):
        observation, _, terminated, truncated, info = self.env.step(action)
        pointcloud = self._pointcloud(observation)
        relation_reward, relation_distance, valid_relation = self._relation(
            observation, pointcloud
        )
        force_reward = torch.as_tensor(
            info.get(
                "is_grasped",
                torch.zeros(self.num_envs, device=self.device),
            ),
            device=self.device,
            dtype=torch.float32,
        ).reshape(-1)
        success_reward = torch.as_tensor(
            info.get(
                "success",
                torch.zeros(self.num_envs, device=self.device),
            ),
            device=self.device,
            dtype=torch.float32,
        ).reshape(-1)
        escape_reward = self._escape_reward(relation_reward, valid_relation)
        phase_before_update = self.phase_index.clone()
        combined_reward = (
            relation_reward
            + self.force_weights[phase_before_update] * force_reward
            + success_reward
            + escape_reward
        )
        self._update_phase(self.current_go_relation_reward, force_reward)
        info = self._add_info(
            info,
            pointcloud,
            relation_reward,
            relation_distance,
            valid_relation,
            force_reward,
            success_reward,
            escape_reward,
            combined_reward,
        )
        info["phase_index"] = phase_before_update
        return (
            self._policy_observation(observation),
            combined_reward,
            terminated,
            truncated,
            info,
        )
