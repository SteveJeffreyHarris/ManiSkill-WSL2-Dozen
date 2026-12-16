from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import h5py
import torch

import mani_skill.envs
from mani_skill.trajectory import utils as trajectory_utils
from mani_skill.utils.rewards.phase_relation import compute_go_fields, compute_oo_fields
from mani_skill.utils.wrappers.wrist_pointcloud import (
    extract_wrist_pointcloud,
    sample_goal_pointcloud,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traj-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--traj-name", default="traj_0")
    parser.add_argument("--frames", default="40,74")
    parser.add_argument("--camera-uid", default="hand_camera")
    parser.add_argument("--obj-id", type=int, default=18)
    parser.add_argument("--gripper-ids", default="10,12,13,14,15")
    parser.add_argument("--num-obj", type=int, default=512)
    parser.add_argument("--num-gripper", type=int, default=256)
    parser.add_argument("--num-goal", type=int, default=128)
    parser.add_argument("--max-pre-sample", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    frames = [int(value) for value in args.frames.split(",") if value.strip()]
    if frames != [40, 74]:
        raise ValueError("Wrist relation bank requires frames 40,74 in that order")
    gripper_ids = tuple(int(value) for value in args.gripper_ids.split(",") if value.strip())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = gym.make(
        "PickCubeWristOnly-v1",
        num_envs=1,
        robot_uids="panda_wristcam",
        obs_mode="sensor_data",
        render_mode="sensors",
        reward_mode="none",
        control_mode="pd_joint_pos",
        sim_backend="physx_cpu",
    )
    base_env = env.unwrapped
    base_env.reset(seed=args.seed)

    with h5py.File(args.traj_path, "r") as trajectory:
        group = trajectory[args.traj_name]
        env_states = trajectory_utils.dict_to_list_of_dicts(group["env_states"])
        if max(frames) >= len(env_states):
            raise ValueError(
                f"Requested frames {frames}, trajectory only has {len(env_states)} states"
            )

        for frame in frames:
            base_env.set_state_dict(env_states[frame])
            observation = base_env.get_obs()
            if args.camera_uid not in observation["sensor_data"]:
                raise KeyError(
                    f"Camera {args.camera_uid} not found; got {list(observation['sensor_data'])}"
                )
            pointcloud = extract_wrist_pointcloud(
                observation,
                camera_uid=args.camera_uid,
                obj_id=args.obj_id,
                gripper_ids=gripper_ids,
                num_obj=args.num_obj,
                num_gripper=args.num_gripper,
                device=base_env.device,
                max_pre_sample=args.max_pre_sample,
            )
            output = {
                "P_obj": pointcloud["P_obj"].cpu(),
                "M_obj": pointcloud["M_obj"].cpu(),
                "raw_counts": pointcloud["raw_counts"].cpu(),
                "frame_idx": frame,
                "camera_uid": args.camera_uid,
                "coordinate_frame": "wrist",
                "obj_id": args.obj_id,
                "gripper_ids": torch.tensor(gripper_ids, dtype=torch.long),
            }

            if frame == 40:
                g2o, g2o_mask, o2g, o2g_mask = compute_go_fields(
                    pointcloud["P_obj"],
                    pointcloud["M_obj"],
                    pointcloud["P_gripper"],
                    pointcloud["M_gripper"],
                    args.temperature,
                )
                output.update(
                    {
                        "P_gripper": pointcloud["P_gripper"].cpu(),
                        "M_gripper": pointcloud["M_gripper"].cpu(),
                        "phi_g2o": g2o.cpu(),
                        "mask_g2o": g2o_mask.cpu(),
                        "phi_o2g": o2g.cpu(),
                        "mask_o2g": o2g_mask.cpu(),
                    }
                )
            else:
                goal_world = base_env.goal_site.pose.p.to(
                    device=base_env.device, dtype=torch.float32
                )
                goal_wrist = sample_goal_pointcloud(
                    observation,
                    goal_world,
                    args.camera_uid,
                    num_points=args.num_goal,
                    radius=float(base_env.goal_thresh),
                )
                goal_mask = torch.ones(
                    (1, args.num_goal), device=base_env.device, dtype=torch.bool
                )
                o2g, o2g_mask, goal2obj, goal2obj_mask = compute_oo_fields(
                    pointcloud["P_obj"],
                    pointcloud["M_obj"],
                    goal_wrist,
                    goal_mask,
                    args.temperature,
                )
                output.update(
                    {
                        "P_goal": goal_wrist.cpu(),
                        "M_goal": goal_mask.cpu(),
                        "phi_o2g": o2g.cpu(),
                        "mask_o2g": o2g_mask.cpu(),
                        "phi_goal2obj": goal2obj.cpu(),
                        "mask_goal2obj": goal2obj_mask.cpu(),
                    }
                )

            file_name = f"{args.traj_name}_frame_{frame:03d}.pt"
            torch.save(output, output_dir / file_name)
            print(
                f"frame {frame:03d}: object={int(pointcloud['raw_counts'][0, 0])}, "
                f"gripper={int(pointcloud['raw_counts'][0, 1])}, "
                f"saved={output_dir / file_name}"
            )

    env.close()
    manifest = {
        "traj_path": str(Path(args.traj_path).resolve()),
        "traj_name": args.traj_name,
        "frames": frames,
        "camera_uid": args.camera_uid,
        "coordinate_frame": "wrist",
        "temperature": args.temperature,
        "num_obj": args.num_obj,
        "num_gripper": args.num_gripper,
        "num_goal": args.num_goal,
        "goal_radius": float(base_env.goal_thresh),
        "oo_directions": ["o2g", "goal2obj"],
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    print(f"Saved wrist relation bank to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
