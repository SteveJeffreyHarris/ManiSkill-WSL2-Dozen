from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from mani_skill.utils.rewards import GoalConditionedRelationRewardWrapper
from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper
from mani_skill.utils.wrappers.goal_pointcloud import GoalConditionedPointCloudWrapper
from mani_skill.utils.wrappers.record import RecordEpisode

from ppo_goal_pointcloud import PHASE_CONFIGS, Agent, move_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a goal-conditioned point cloud PPO checkpoint and record videos."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="runs/pickcube_goal_pcd_gpu/final_ckpt.pt",
    )
    parser.add_argument("--env-id", type=str, default="PickCube-v1")
    parser.add_argument("--robot-uid", type=str, default="panda_wristcam")
    parser.add_argument(
        "--goal-bank-dir",
        type=str,
        default="data/pickcube_goal_bank_128_wristcam_triton",
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--num-episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--sensor-size", type=int, default=128)
    parser.add_argument("--sim-backend", type=str, default="physx_cuda")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument("--official-reward", action="store_true")
    parser.add_argument(
        "--fixed-goal",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--save-trajectory", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    output_dir = Path(args.output_dir or checkpoint.parent / "eval_videos")
    output_dir.mkdir(parents=True, exist_ok=True)
    state_dict = torch.load(checkpoint, map_location=device, weights_only=True)
    summaries = []
    phase_configs = [PHASE_CONFIGS[-1]] if args.fixed_goal else PHASE_CONFIGS

    for episode in range(args.num_episodes):
        seed = args.seed + episode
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
            relation_reward_scale=0.0 if args.official_reward else 1.0,
            threshold=0.8,
            consecutive_steps=3,
            compute_relation_reward=not (args.official_reward and args.fixed_goal),
        )

        episode_name = f"episode_{episode:03d}_seed_{seed}"
        record_env = RecordEpisode(
            reward_env,
            output_dir=str(output_dir),
            save_trajectory=args.save_trajectory,
            trajectory_name=episode_name,
            save_video=True,
            info_on_video=False,
            save_on_reset=False,
            max_steps_per_video=None,
            video_fps=args.video_fps,
            avoid_overwriting_video=True,
            source_type="rl",
            source_desc="goal-conditioned point cloud PPO evaluation rollout",
        )

        observation, _ = record_env.reset(seed=seed)
        goal = reward_env.get_current_goal()
        action_dim = int(np.prod(record_env.action_space.shape))
        agent = Agent(observation, goal, action_dim).to(device)
        agent.load_state_dict(state_dict)
        agent.eval()

        total_reward = 0.0
        success = False
        steps = 0
        final_phase = phase_configs[0]["name"]
        goal_relation = None
        if args.fixed_goal:
            with torch.no_grad():
                goal_relation = agent.encode_relation(goal)

        for step in range(args.max_steps):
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

            if step % 10 == 0 or step == args.max_steps - 1:
                print(
                    f"episode={episode} seed={seed} step={steps} "
                    f"reward={total_reward:.4f} phase={final_phase} success={success}"
                )

            if bool((terminated | truncated).any().item()):
                break

        if args.save_trajectory:
            record_env.flush_trajectory(ignore_empty_transition=False)
        record_env.flush_video(name=episode_name)
        record_env.close()

        summary = {
            "episode": episode,
            "seed": seed,
            "steps": steps,
            "total_reward": total_reward,
            "success": success,
            "final_phase": final_phase,
            "video": str(output_dir / f"{episode_name}.mp4"),
        }
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False))

    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summaries, handle, indent=2, ensure_ascii=False)

    success_rate = float(np.mean([item["success"] for item in summaries]))
    print(f"success_rate={success_rate:.3f}")
    print(f"videos saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
