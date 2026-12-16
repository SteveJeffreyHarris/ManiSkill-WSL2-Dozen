from __future__ import annotations

import copy
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.normal import Normal

import mani_skill.envs
from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper
from mani_skill.utils.wrappers.goal_pointcloud import GoalConditionedPointCloudWrapper
from mani_skill.utils.wrappers.record import RecordEpisode
from mani_skill.utils.rewards import (
    GoalConditionedRelationRewardWrapper,
    ValueStagnationTracker,
)
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv


PHASE_CONFIGS = [
    {
        "name": "approach",
        "goal_frame": 30,
        "relation_weight": 1.0,
        "threshold": 0.95,
    },
    {
        "name": "grasp",
        "goal_frame": 40,
        "relation_weight": 1.0,
        "threshold": 0.95,
    },
    {
        "name": "lift",
        "goal_frame": 50,
        "relation_weight": 1.0,
        "threshold": 0.95,
    },
    {
        "name": "transfer",
        "goal_frame": 60,
        "relation_weight": 1.0,
        "threshold": 0.95,
    },
    {
        "name": "place",
        "goal_frame": 74,
        "relation_weight": 1.0,
        "threshold": 0.95,
    },
]


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias: float = 0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


def masked_max_pool(features: torch.Tensor, mask: torch.Tensor | None):
    if mask is None:
        return features.max(dim=1).values
    mask = mask.to(dtype=torch.bool)
    masked = features.masked_fill(~mask.unsqueeze(-1), -1e4)
    pooled = masked.max(dim=1).values
    return torch.where(
        mask.any(dim=1, keepdim=True), pooled, torch.zeros_like(pooled)
    )


def safe_attention_mask(mask: torch.Tensor | None):
    if mask is None:
        return None
    mask = mask.to(dtype=torch.bool).clone()
    mask[:, 0] = mask[:, 0] | ~mask.any(dim=1)
    return mask


class PointCloudEncoder(nn.Module):
    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.feature_dim = feature_dim
        self.mlp = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim),
            nn.ReLU(),
        )

    def forward(self, points: torch.Tensor, mask: torch.Tensor | None):
        features = self.mlp(points)
        pooled = masked_max_pool(features, mask)
        return features, pooled


class Agent(nn.Module):
    def __init__(
        self,
        sample_observation: dict[str, torch.Tensor],
        sample_goal: dict[str, torch.Tensor],
        action_dim: int,
        feature_dim: int = 256,
    ):
        super().__init__()
        self.obj_encoder = PointCloudEncoder(feature_dim)
        self.gripper_encoder = PointCloudEncoder(feature_dim)
        self.env_encoder = PointCloudEncoder(feature_dim)
        self.g2o_attention = nn.MultiheadAttention(
            feature_dim, num_heads=4, batch_first=True
        )
        self.o2g_attention = nn.MultiheadAttention(
            feature_dim, num_heads=4, batch_first=True
        )

        relation_dim = feature_dim * 5
        proprio_dim = sample_observation["proprioception"].shape[-1]
        self.fusion = nn.Sequential(
            layer_init(nn.Linear(relation_dim * 3 + proprio_dim, 512)),
            nn.ReLU(),
            layer_init(nn.Linear(512, 512)),
            nn.ReLU(),
        )
        self.actor_mean = layer_init(
            nn.Linear(512, action_dim), std=0.01 * np.sqrt(2)
        )
        self.critic = layer_init(nn.Linear(512, 1))
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))

    def encode_relation(self, observation: dict[str, torch.Tensor]):
        obj_mask = observation.get("M_obj")
        gripper_mask = observation.get("M_gripper")
        env_mask = observation.get("M_env")

        obj_features, obj_global = self.obj_encoder(
            observation["P_obj"], obj_mask
        )
        gripper_features, gripper_global = self.gripper_encoder(
            observation["P_gripper"], gripper_mask
        )
        _, env_global = self.env_encoder(observation["P_env"], env_mask)

        g2o, _ = self.g2o_attention(
            gripper_features,
            obj_features,
            obj_features,
            key_padding_mask=(
                None
                if safe_attention_mask(obj_mask) is None
                else ~safe_attention_mask(obj_mask)
            ),
            need_weights=False,
        )
        o2g, _ = self.o2g_attention(
            obj_features,
            gripper_features,
            gripper_features,
            key_padding_mask=(
                None
                if safe_attention_mask(gripper_mask) is None
                else ~safe_attention_mask(gripper_mask)
            ),
            need_weights=False,
        )

        g2o_global = masked_max_pool(g2o, gripper_mask)
        o2g_global = masked_max_pool(o2g, obj_mask)
        return torch.cat(
            [
                obj_global,
                gripper_global,
                env_global,
                g2o_global,
                o2g_global,
            ],
            dim=1,
        )

    def get_features(
        self,
        observation: dict[str, torch.Tensor],
        goal: dict[str, torch.Tensor],
        goal_relation: torch.Tensor | None = None,
    ):
        current_relation = self.encode_relation(observation)
        if goal_relation is None:
            goal_relation = self.encode_relation(goal)
        return self.fusion(
            torch.cat(
                [
                    current_relation,
                    goal_relation,
                    current_relation - goal_relation,
                    observation["proprioception"],
                ],
                dim=1,
            )
        )

    def get_value(
        self,
        observation: dict[str, torch.Tensor],
        goal: dict[str, torch.Tensor],
        goal_relation: torch.Tensor | None = None,
    ):
        return self.critic(self.get_features(observation, goal, goal_relation))

    def get_action(
        self,
        observation: dict[str, torch.Tensor],
        goal: dict[str, torch.Tensor],
        deterministic: bool = False,
        goal_relation: torch.Tensor | None = None,
    ):
        action_mean = self.actor_mean(
            self.get_features(observation, goal, goal_relation)
        )
        if deterministic:
            return action_mean
        action_std = self.actor_logstd.exp().expand_as(action_mean)
        return Normal(action_mean, action_std).sample()

    def get_action_and_value(
        self,
        observation: dict[str, torch.Tensor],
        goal: dict[str, torch.Tensor],
        action: torch.Tensor | None = None,
        goal_relation: torch.Tensor | None = None,
    ):
        features = self.get_features(observation, goal, goal_relation)
        action_mean = self.actor_mean(features)
        action_std = self.actor_logstd.exp().expand_as(action_mean)
        distribution = Normal(action_mean, action_std)
        if action is None:
            action = distribution.sample()
        return (
            action,
            distribution.log_prob(action).sum(dim=1),
            distribution.entropy().sum(dim=1),
            self.critic(features),
        )


class DictStorage:
    def __init__(
        self,
        buffer_shape: tuple[int, ...],
        sample: dict[str, torch.Tensor],
        device: torch.device,
    ):
        self.buffer_shape = tuple(buffer_shape)
        self.data = {
            key: torch.zeros(
                self.buffer_shape + tuple(value.shape),
                dtype=value.dtype,
                device=device,
            )
            for key, value in sample.items()
        }

    def __getitem__(self, index):
        return {key: value[index] for key, value in self.data.items()}

    def __setitem__(self, index, value: dict[str, torch.Tensor]):
        for key, tensor in value.items():
            self.data[key][index] = tensor

    def reshape(self, shape: tuple[int, ...]):
        output = DictStorage.__new__(DictStorage)
        output.buffer_shape = tuple(shape)
        output.data = {
            key: value.reshape(
                output.buffer_shape + tuple(value.shape[len(self.buffer_shape) :])
            )
            for key, value in self.data.items()
        }
        return output


@dataclass
class Args:
    exp_name: Optional[str] = None
    seed: int = 1
    cuda: bool = False
    env_id: str = "PickCube-v1"
    robot_uid: str = "panda_wristcam"
    goal_bank_dir: str = "data/pickcube_goal_bank_128_wristcam_triton"
    fixed_goal: bool = True
    sensor_size: int = 128
    sim_backend: str = "physx_cpu"
    total_timesteps: int = 10000
    learning_rate: float = 3e-4
    num_envs: int = 1
    num_steps: int = 50
    num_minibatches: int = 1
    update_epochs: int = 4
    partial_reset: bool = True
    gamma: float = 0.8
    gae_lambda: float = 0.9
    clip_coef: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.1
    reward_scale: float = 1.0
    relation_reward_scale: float = 1.0
    official_reward: bool = False
    value_stagnation_weight: float = 0.2
    value_stagnation_window: int = 5
    value_stagnation_epsilon: float = 1e-3
    value_stagnation_warmup_steps: int = 1000
    target_update_tau: float = 0.005
    save_model: bool = True
    checkpoint: Optional[str] = None
    log_interval: int = 1
    checkpoint_interval: int = 0
    eval_interval: int = 0
    eval_max_steps: int = 50
    eval_video_fps: int = 30

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def make_env(args: Args):
    relation_reward_scale = 0.0 if args.official_reward else args.relation_reward_scale
    phase_configs = [PHASE_CONFIGS[-1]] if args.fixed_goal else PHASE_CONFIGS
    env = gym.make(
        args.env_id,
        num_envs=args.num_envs,
        robot_uids=args.robot_uid,
        obs_mode="pointcloud",
        reward_mode="normalized_dense" if args.official_reward else "none",
        control_mode="pd_joint_delta_pos",
        sim_backend=args.sim_backend,
        sensor_configs={"width": args.sensor_size, "height": args.sensor_size},
    )
    env = GoalConditionedPointCloudWrapper(env)
    if isinstance(env.action_space, gym.spaces.Dict):
        env = FlattenActionSpaceWrapper(env)
    reward_env = GoalConditionedRelationRewardWrapper(
        env,
        goal_bank_dir=args.goal_bank_dir,
        phase_configs=phase_configs,
        relation_reward_scale=0.0 if args.official_reward else args.relation_reward_scale,
        threshold=0.8,
        consecutive_steps=3,
        compute_relation_reward=not (args.official_reward and args.fixed_goal),
    )
    vector_env = ManiSkillVectorEnv(
        reward_env,
        args.num_envs,
        ignore_terminations=not args.partial_reset,
        record_metrics=True,
    )
    return vector_env, reward_env


def move_to_device(data, device):
    if isinstance(data, dict):
        return {key: move_to_device(value, device) for key, value in data.items()}
    if isinstance(data, torch.Tensor):
        return data.to(device)
    return data


def run_evaluation(
    agent: Agent,
    args: Args,
    device: torch.device,
    iteration: int,
    global_step: int,
    run_dir: Path,
) -> None:
    phase_configs = [PHASE_CONFIGS[-1]] if args.fixed_goal else PHASE_CONFIGS
    env = gym.make(
        args.env_id,
        num_envs=1,
        robot_uids=args.robot_uid,
        obs_mode="pointcloud",
        reward_mode="normalized_dense" if args.official_reward else "none",
        control_mode="pd_joint_delta_pos",
        sim_backend=args.sim_backend,
        sensor_configs={"width": args.sensor_size, "height": args.sensor_size},
        render_mode="rgb_array",
    )
    env = GoalConditionedPointCloudWrapper(env)
    if isinstance(env.action_space, gym.spaces.Dict):
        env = FlattenActionSpaceWrapper(env)
    reward_env = GoalConditionedRelationRewardWrapper(
        env,
        goal_bank_dir=args.goal_bank_dir,
        phase_configs=phase_configs,
        relation_reward_scale=0.0 if args.official_reward else args.relation_reward_scale,
        threshold=0.8,
        consecutive_steps=3,
        compute_relation_reward=not (args.official_reward and args.fixed_goal),
    )
    video_dir = run_dir / "eval_videos"
    record_env = RecordEpisode(
        reward_env,
        output_dir=str(video_dir),
        save_trajectory=False,
        save_video=True,
        info_on_video=False,
        save_on_reset=False,
        max_steps_per_video=None,
        video_fps=args.eval_video_fps,
        avoid_overwriting_video=True,
        source_type="rl",
        source_desc="periodic goal-conditioned point cloud PPO evaluation",
    )

    observation, _ = record_env.reset(seed=args.seed + 10000)
    goal = reward_env.get_current_goal()
    total_reward = 0.0
    success = False
    final_phase = phase_configs[0]["name"]
    steps = 0
    agent.eval()
    goal_relation = None
    if args.fixed_goal:
        with torch.no_grad():
            goal_relation = agent.encode_relation(goal)

    for step in range(args.eval_max_steps):
        observation_device = move_to_device(observation, device)
        goal_device = move_to_device(goal, device)
        with torch.no_grad():
            action = agent.get_action(
                observation_device,
                goal_device,
                deterministic=True,
                goal_relation=goal_relation,
            )
        action = action.cpu()
        if isinstance(record_env.action_space, gym.spaces.Box):
            action = torch.from_numpy(
                np.clip(
                    action.numpy(),
                    record_env.action_space.low,
                    record_env.action_space.high,
                )
            )

        observation, reward, terminated, truncated, info = record_env.step(action)
        goal = reward_env.get_current_goal()
        total_reward += float(reward.mean().item())
        steps = step + 1

        success_tensor = info.get("success")
        if success_tensor is not None:
            success = success or bool(success_tensor.any().item())
        phase_names = info.get("phase_name")
        if phase_names:
            final_phase = str(phase_names[0])

        if bool((terminated | truncated).any().item()):
            break

    video_name = f"iteration_{iteration:06d}_step_{global_step}"
    record_env.flush_video(name=video_name)
    record_env.close()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"eval iteration={iteration} step={global_step} "
        f"steps={steps} reward={total_reward:.4f} "
        f"success={success} final_phase={final_phase} "
        f"video={video_dir / (video_name + '.mp4')}"
    )


def main(args: Args):
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = max(1, args.batch_size // args.num_minibatches)
    args.num_iterations = max(1, args.total_timesteps // args.batch_size)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and args.cuda else "cpu"
    )

    run_name = args.exp_name or f"ppo_goal_pointcloud__{args.seed}__{int(time.time())}"
    run_dir = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    envs, reward_env = make_env(args)
    active_phase_configs = reward_env.phase_gate.phase_configs
    next_observation, _ = envs.reset(seed=args.seed)
    next_observation = move_to_device(next_observation, device)
    next_goal = move_to_device(reward_env.get_current_goal(), device)
    next_done = torch.zeros(args.num_envs, device=device, dtype=torch.float32)

    action_dim = int(np.prod(envs.single_action_space.shape))
    agent = Agent(next_observation, next_goal, action_dim).to(device)
    if args.checkpoint:
        agent.load_state_dict(torch.load(args.checkpoint, map_location=device))
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    target_agent = None
    stagnation_tracker = None
    if args.value_stagnation_weight != 0.0:
        target_agent = copy.deepcopy(agent).to(device)
        target_agent.eval()
        for parameter in target_agent.parameters():
            parameter.requires_grad_(False)

        stagnation_tracker = ValueStagnationTracker(
            num_envs=args.num_envs,
            window_size=args.value_stagnation_window,
            epsilon=args.value_stagnation_epsilon,
            penalty_weight=args.value_stagnation_weight,
            device=device,
        )
        with torch.no_grad():
            initial_target_value = target_agent.get_value(
                next_observation, next_goal
            ).flatten()
        stagnation_tracker.update(
            initial_target_value,
            torch.zeros(args.num_envs, device=device, dtype=torch.long),
        )

    observations = DictStorage(
        (args.num_steps, args.num_envs),
        {key: value[0] for key, value in next_observation.items()},
        device,
    )
    goals = DictStorage(
        (args.num_steps, args.num_envs),
        {key: value[0] for key, value in next_goal.items()},
        device,
    )
    actions = torch.zeros(
        (args.num_steps, args.num_envs, action_dim), device=device
    )
    logprobs = torch.zeros((args.num_steps, args.num_envs), device=device)
    rewards = torch.zeros((args.num_steps, args.num_envs), device=device)
    dones = torch.zeros((args.num_steps, args.num_envs), device=device)
    values = torch.zeros((args.num_steps, args.num_envs), device=device)

    global_step = 0
    start_time = time.time()
    metrics = defaultdict(float)

    for iteration in range(1, args.num_iterations + 1):
        agent.eval()
        goal_relation = None
        target_goal_relation = None
        if args.fixed_goal:
            with torch.no_grad():
                goal_relation = agent.encode_relation(next_goal)
                if target_agent is not None:
                    target_goal_relation = target_agent.encode_relation(next_goal)
        for step in range(args.num_steps):
            global_step += args.num_envs
            observations[step] = next_observation
            goals[step] = next_goal
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(
                    next_observation,
                    next_goal,
                    goal_relation=goal_relation,
                )
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_observation, reward, terminations, truncations, infos = envs.step(
                action.cpu()
            )
            next_observation = move_to_device(next_observation, device)
            next_goal = move_to_device(reward_env.get_current_goal(), device)
            next_done = torch.logical_or(terminations, truncations).to(
                device=device, dtype=torch.float32
            )

            if stagnation_tracker is None:
                stagnation_penalty = torch.zeros(
                    args.num_envs, device=device, dtype=torch.float32
                )
                value_improvement = torch.zeros_like(stagnation_penalty)
                stagnation_ready = torch.zeros(
                    args.num_envs, device=device, dtype=torch.bool
                )
            else:
                with torch.no_grad():
                    next_target_value = target_agent.get_value(
                        next_observation,
                        next_goal,
                        goal_relation=target_goal_relation,
                    ).flatten()

                if "phase_index" in infos and "next_phase_index" in infos:
                    phase_index = infos["phase_index"].to(device)
                    next_phase_index = infos["next_phase_index"].to(device)
                    phase_changed = phase_index != next_phase_index
                else:
                    next_phase_index = torch.zeros(
                        args.num_envs, device=device, dtype=torch.long
                    )
                    phase_changed = torch.zeros(
                        args.num_envs, device=device, dtype=torch.bool
                    )

                stagnation_tracker.reset(next_done.bool() | phase_changed)
                stagnation_penalty, value_improvement, stagnation_ready = (
                    stagnation_tracker.update(next_target_value, next_phase_index)
                )
                if global_step < args.value_stagnation_warmup_steps:
                    stagnation_penalty = torch.zeros_like(stagnation_penalty)

            rewards[step] = (
                reward.reshape(-1).to(device) + stagnation_penalty
            ) * args.reward_scale

            metrics["reward"] += reward.mean().item()
            metrics["total_reward"] += (
                reward.mean().item() + stagnation_penalty.mean().item()
            )
            metrics["value_stagnation_penalty"] += stagnation_penalty.mean().item()
            metrics["value_improvement"] += value_improvement.mean().item()
            metrics["value_stagnation_ready"] += stagnation_ready.float().mean().item()
            if "task_reward" in infos:
                metrics["task_reward"] += infos["task_reward"].mean().item()
            if "relation_reward" in infos:
                metrics["relation_reward"] += infos["relation_reward"].mean().item()
            if "phase_index" in infos:
                for phase_index, phase_config in enumerate(active_phase_configs):
                    metrics[f"phase_{phase_index}_{phase_config['name']}"] += (
                        (infos["phase_index"] == phase_index).float().mean().item()
                    )
            episode_info = infos.get("episode", {})
            if "success_once" in episode_info:
                metrics["success_once"] += (
                    episode_info["success_once"].float().mean().item()
                )

        with torch.no_grad():
            next_value = agent.get_value(
                next_observation,
                next_goal,
                goal_relation=goal_relation,
            ).flatten()
            advantages = torch.zeros_like(rewards)
            last_gae = 0.0
            for step in reversed(range(args.num_steps)):
                if step == args.num_steps - 1:
                    next_not_done = 1.0 - next_done
                    next_values = next_value
                else:
                    next_not_done = 1.0 - dones[step + 1]
                    next_values = values[step + 1]
                delta = (
                    rewards[step]
                    + args.gamma * next_not_done * next_values
                    - values[step]
                )
                last_gae = (
                    delta
                    + args.gamma
                    * args.gae_lambda
                    * next_not_done
                    * last_gae
                )
                advantages[step] = last_gae
            returns = advantages + values

        batch_observations = observations.reshape((args.batch_size,))
        batch_goals = goals.reshape((args.batch_size,))
        batch_logprobs = logprobs.reshape(-1)
        batch_actions = actions.reshape((args.batch_size, action_dim))
        batch_advantages = advantages.reshape(-1)
        batch_returns = returns.reshape(-1)

        agent.train()
        batch_indices = np.arange(args.batch_size)
        clip_fractions = []
        final_policy_loss = 0.0
        final_value_loss = 0.0
        final_entropy = 0.0
        final_kl = 0.0

        for _ in range(args.update_epochs):
            np.random.shuffle(batch_indices)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                minibatch_indices = batch_indices[start:end]
                minibatch_goal_relation = None
                if args.fixed_goal:
                    single_goal = {
                        key: value.unsqueeze(0)
                        for key, value in batch_goals[0].items()
                    }
                    minibatch_goal_relation = agent.encode_relation(
                        single_goal
                    ).expand(len(minibatch_indices), -1)

                _, new_logprob, entropy, new_value = agent.get_action_and_value(
                    batch_observations[minibatch_indices],
                    batch_goals[minibatch_indices],
                    batch_actions[minibatch_indices],
                    goal_relation=minibatch_goal_relation,
                )
                log_ratio = new_logprob - batch_logprobs[minibatch_indices]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_fractions.append(
                        ((ratio - 1).abs() > args.clip_coef).float().mean().item()
                    )

                minibatch_advantages = batch_advantages[minibatch_indices]
                minibatch_advantages = (
                    minibatch_advantages - minibatch_advantages.mean()
                ) / (minibatch_advantages.std() + 1e-8)

                policy_loss = torch.max(
                    -minibatch_advantages * ratio,
                    -minibatch_advantages
                    * torch.clamp(
                        ratio,
                        1 - args.clip_coef,
                        1 + args.clip_coef,
                    ),
                ).mean()
                value_loss = 0.5 * (
                    new_value.flatten() - batch_returns[minibatch_indices]
                ).square().mean()
                entropy_loss = entropy.mean()
                loss = (
                    policy_loss
                    - args.ent_coef * entropy_loss
                    + args.vf_coef * value_loss
                )

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    agent.parameters(), args.max_grad_norm
                )
                optimizer.step()

                final_policy_loss = policy_loss.item()
                final_value_loss = value_loss.item()
                final_entropy = entropy_loss.item()
                final_kl = approx_kl.item()

            if args.target_kl is not None and final_kl > args.target_kl:
                break

        if target_agent is not None:
            with torch.no_grad():
                for target_parameter, parameter in zip(
                    target_agent.parameters(), agent.parameters()
                ):
                    target_parameter.mul_(args.target_update_tau).add_(
                        parameter, alpha=1.0 - args.target_update_tau
                    )

        if args.checkpoint_interval > 0 and iteration % args.checkpoint_interval == 0:
            checkpoint_dir = run_dir / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = checkpoint_dir / f"ckpt_iter_{iteration:06d}.pt"
            torch.save(agent.state_dict(), checkpoint_path)
            print(f"checkpoint saved to {checkpoint_path}")

        if args.eval_interval > 0 and iteration % args.eval_interval == 0:
            run_evaluation(
                agent,
                args,
                device,
                iteration,
                global_step,
                run_dir,
            )

        if iteration % args.log_interval == 0:
            denominator = max(1, iteration * args.num_steps)
            phase_metrics = " ".join(
                "phase_{}_{}={:.3f}".format(
                    phase_index,
                    phase_config["name"],
                    metrics["phase_{}_{}".format(phase_index, phase_config["name"])]
                    / denominator,
                )
                for phase_index, phase_config in enumerate(active_phase_configs)
            )
            print(
                f"iteration={iteration} step={global_step} "
                f"reward={metrics['reward'] / denominator:.4f} "
                f"total_reward={metrics['total_reward'] / denominator:.4f} "
                f"task={metrics['task_reward'] / denominator:.4f} "
                f"relation={metrics['relation_reward'] / denominator:.4f} "
                f"value_penalty={metrics['value_stagnation_penalty'] / denominator:.4f} "
                f"value_improvement={metrics['value_improvement'] / denominator:.4f} "
                f"stagnation_ready={metrics['value_stagnation_ready'] / denominator:.3f} "
                f"{phase_metrics} "
                f"success_once={metrics['success_once'] / denominator:.3f} "
                f"policy_loss={final_policy_loss:.4f} "
                f"value_loss={final_value_loss:.4f} "
                f"kl={final_kl:.4f} "
                f"clipfrac={np.mean(clip_fractions) if clip_fractions else 0:.3f} "
                f"fps={global_step / (time.time() - start_time):.1f}"
            )

    if args.save_model:
        checkpoint_path = run_dir / "final_ckpt.pt"
        torch.save(agent.state_dict(), checkpoint_path)
        print(f"model saved to {checkpoint_path}")

    envs.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
