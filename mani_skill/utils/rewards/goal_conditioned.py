from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import gymnasium as gym
import torch

from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.rewards.phase_gating import ThresholdPhaseGate
from mani_skill.utils.rewards.pointcloud_relation import PointCloudRelationReward


class GoalConditionedRelationRewardWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        goal_bank_dir: str | Path,
        phase_configs: Sequence[Mapping],
        relation_reward_fn: PointCloudRelationReward | None = None,
        relation_reward_scale: float = 1.0,
        threshold: float = 0.8,
        consecutive_steps: int = 3,
        compute_relation_reward: bool = True,
    ) -> None:
        self.base_env: BaseEnv = env.unwrapped
        super().__init__(env)
        self.device = self.base_env.device
        self.num_envs = self.base_env.num_envs
        self.relation_reward_scale = relation_reward_scale
        self.compute_relation_reward = compute_relation_reward
        self.relation_reward_fn = relation_reward_fn or PointCloudRelationReward()
        self.goal_keys = (
            "P_obj",
            "P_gripper",
            "P_env",
            "M_obj",
            "M_gripper",
            "M_env",
        )
        self.relation_keys = self.goal_keys
        self.goals = self._load_goals(Path(goal_bank_dir), phase_configs)
        self.goal_components_cache = (
            {
                frame: self.relation_reward_fn.encode(goal)
                for frame, goal in self.goals.items()
            }
            if self.compute_relation_reward
            else {}
        )
        self.phase_gate = ThresholdPhaseGate(
            phase_configs=phase_configs,
            num_envs=self.num_envs,
            device=self.device,
            threshold=threshold,
            consecutive_steps=consecutive_steps,
        )

    def _load_goals(
        self, goal_bank_dir: Path, phase_configs: Sequence[Mapping]
    ) -> dict[int, dict[str, torch.Tensor]]:
        frames = {
            int(config["goal_frame"])
            for config in phase_configs
            if config.get("goal_frame") is not None
        }
        goals = {}
        for frame in sorted(frames):
            candidates = sorted(goal_bank_dir.glob(f"*_frame_{frame:03d}.pt"))
            if not candidates:
                raise FileNotFoundError(
                    f"No goal file found for frame {frame} in {goal_bank_dir}"
                )
            goal = torch.load(
                candidates[0], map_location=self.device, weights_only=False
            )
            goals[frame] = {
                key: goal[key].to(self.device) for key in self.goal_keys
            }
        return goals

    def _expand_goal(
        self, goal: Mapping[str, torch.Tensor], batch_size: int
    ) -> dict[str, torch.Tensor]:
        return {
            key: value.unsqueeze(0).expand(batch_size, *value.shape)
            for key, value in goal.items()
        }

    def get_current_goal(self) -> dict[str, torch.Tensor]:
        goal_frames = self.phase_gate.get_goal_frames()
        sample_goal = next(iter(self.goals.values()))
        goal_observation = {
            key: torch.zeros(
                (self.num_envs, *sample_goal[key].shape),
                device=self.device,
                dtype=sample_goal[key].dtype,
            )
            for key in self.goal_keys
        }

        for frame in torch.unique(goal_frames).cpu().tolist():
            if frame < 0:
                continue
            mask = goal_frames == frame
            batch_size = int(mask.sum())
            if batch_size == 0:
                continue
            expanded_goal = self._expand_goal(self.goals[int(frame)], batch_size)
            for key in self.goal_keys:
                goal_observation[key][mask] = expanded_goal[key]

        return goal_observation

    def _compute_relation_reward(self, observation: Mapping[str, torch.Tensor]):
        relation_reward = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        relation_distance = torch.zeros_like(relation_reward)
        if not self.compute_relation_reward:
            return relation_reward, relation_distance

        goal_frames = self.phase_gate.get_goal_frames()
        for frame in torch.unique(goal_frames).cpu().tolist():
            if frame < 0:
                continue
            mask = goal_frames == frame
            batch_size = int(mask.sum())
            if batch_size == 0:
                continue

            current = {
                key: observation[key][mask] for key in self.relation_keys
            }
            goal = self._expand_goal(self.goals[int(frame)], batch_size)
            result = self.relation_reward_fn(
                current,
                goal,
                goal_components=self.goal_components_cache[int(frame)],
            )
            relation_reward[mask] = result["reward"]
            relation_distance[mask] = result["relation_distance"]

        return relation_reward, relation_distance

    def _add_info(
        self,
        info: dict,
        observation: Mapping[str, torch.Tensor],
        task_reward: torch.Tensor,
        relation_reward: torch.Tensor,
        relation_distance: torch.Tensor,
        combined_reward: torch.Tensor,
        phase_index: torch.Tensor,
        phase_names: list[str],
    ) -> dict:
        info["task_reward"] = task_reward
        info["relation_reward"] = relation_reward
        info["relation_distance"] = relation_distance
        info["combined_reward"] = combined_reward
        info["phase_index"] = phase_index
        info["phase_name"] = phase_names
        info["next_phase_index"] = self.phase_gate.phase_index.clone()
        info["phase_consecutive_count"] = self.phase_gate.consecutive_count.clone()
        return info

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        observation, info = self.env.reset(seed=seed, options=options)
        env_idx = options.get("env_idx") if options is not None else None
        self.phase_gate.reset(env_idx)

        task_reward = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        relation_reward, relation_distance = self._compute_relation_reward(
            observation
        )
        combined_reward = (
            task_reward + self.relation_reward_scale * relation_reward
        )
        phase_index = self.phase_gate.phase_index.clone()
        phase_names = self.phase_gate.get_phase_names()
        info = self._add_info(
            info,
            observation,
            task_reward,
            relation_reward,
            relation_distance,
            combined_reward,
            phase_index,
            phase_names,
        )
        return observation, info

    def step(self, action):
        observation, task_reward, terminated, truncated, info = self.env.step(
            action
        )
        task_reward = torch.as_tensor(
            task_reward, device=self.device, dtype=torch.float32
        ).reshape(-1)
        phase_index = self.phase_gate.phase_index.clone()
        phase_names = self.phase_gate.get_phase_names()

        relation_reward, relation_distance = self._compute_relation_reward(
            observation
        )
        relation_weight = self.phase_gate.get_relation_weights()
        combined_reward = (
            task_reward
            + self.relation_reward_scale * relation_weight * relation_reward
        )

        success = info.get("success")
        self.phase_gate.update(relation_reward, success=success)

        info = self._add_info(
            info,
            observation,
            task_reward,
            relation_reward,
            relation_distance,
            combined_reward,
            phase_index,
            phase_names,
        )
        return observation, combined_reward, terminated, truncated, info
