import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from mani_skill.utils.pointcloud_sampling import sample_fixed_points


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traj-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--traj-name", default="traj_0")
    parser.add_argument("--frames", default="0,10,20,30,40,50,60,74")
    parser.add_argument("--obj-id", type=int, default=18)
    parser.add_argument("--gripper-ids", default="10,12,13,14,15")
    parser.add_argument("--robot-state-key", default="env_states/articulations/panda")
    parser.add_argument("--num-obj", type=int, default=512)
    parser.add_argument("--num-gripper", type=int, default=256)
    parser.add_argument("--num-env", type=int, default=1024)
    parser.add_argument("--max-pre-sample", type=int, default=8192)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def quat_to_rotation_matrix(q):
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def world_to_robot_base(points, robot_pose):
    position = np.asarray(robot_pose[:3], dtype=np.float64)
    rotation = quat_to_rotation_matrix(robot_pose[3:7])
    return (np.asarray(points, dtype=np.float64) - position) @ rotation


def sample_category(points, mask, num_points, device, max_pre_sample):
    category_points = torch.from_numpy(points[mask]).to(
        device=device,
        dtype=torch.float32,
    ).unsqueeze(0)
    valid = torch.ones(
        category_points.shape[:2],
        dtype=torch.bool,
        device=device,
    )
    sampled, sampled_mask = sample_fixed_points(
        category_points,
        valid,
        num_points,
        max_pre_sample=max_pre_sample,
    )
    return sampled[0].cpu().numpy(), sampled_mask[0].cpu().numpy()


def main():
    args = parse_args()
    frames = [int(value) for value in args.frames.split(",") if value.strip()]
    gripper_ids = {int(value) for value in args.gripper_ids.split(",") if value.strip()}
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    manifest = []

    with h5py.File(args.traj_path, "r") as trajectory:
        group = trajectory[args.traj_name]
        xyzw_dataset = group["obs/pointcloud/xyzw"]
        seg_dataset = group["obs/pointcloud/segmentation"]
        robot_states = group[args.robot_state_key]

        for frame in frames:
            xyzw = np.asarray(xyzw_dataset[frame], dtype=np.float32)
            segmentation = np.asarray(seg_dataset[frame]).reshape(-1)
            valid = xyzw[:, 3] > 0
            points_world = xyzw[:, :3]

            obj_mask = valid & (segmentation == args.obj_id)
            gripper_mask = valid & np.isin(segmentation, list(gripper_ids))
            env_mask = valid & ~obj_mask & ~gripper_mask

            if not obj_mask.any():
                raise ValueError(f"Frame {frame}: no task object points")
            if not gripper_mask.any():
                raise ValueError(f"Frame {frame}: no gripper points")
            if not env_mask.any():
                raise ValueError(f"Frame {frame}: no environment points")

            robot_pose = np.asarray(robot_states[frame]).reshape(-1)[:7]
            points_base = world_to_robot_base(points_world, robot_pose)

            p_obj, m_obj = sample_category(
                points_base,
                obj_mask,
                args.num_obj,
                args.device,
                args.max_pre_sample,
            )
            p_gripper, m_gripper = sample_category(
                points_base,
                gripper_mask,
                args.num_gripper,
                args.device,
                args.max_pre_sample,
            )
            p_env, m_env = sample_category(
                points_base,
                env_mask,
                args.num_env,
                args.device,
                args.max_pre_sample,
            )

            output = {
                "P_obj": torch.from_numpy(p_obj),
                "P_gripper": torch.from_numpy(p_gripper),
                "P_env": torch.from_numpy(p_env),
                "M_obj": torch.from_numpy(m_obj),
                "M_gripper": torch.from_numpy(m_gripper),
                "M_env": torch.from_numpy(m_env),
                "frame_idx": frame,
                "obj_id": args.obj_id,
                "gripper_ids": torch.tensor(sorted(gripper_ids), dtype=torch.long),
                "robot_pose_base_to_world": torch.from_numpy(robot_pose.astype(np.float32)),
                "raw_point_counts": torch.tensor(
                    [int(obj_mask.sum()), int(gripper_mask.sum()), int(env_mask.sum())],
                    dtype=torch.long,
                ),
            }

            file_name = f"{args.traj_name}_frame_{frame:03d}.pt"
            torch.save(output, output_dir / file_name)
            manifest.append(
                {
                    "file": file_name,
                    "frame_idx": frame,
                    "counts": output["raw_point_counts"].tolist(),
                }
            )
            print(
                f"frame {frame:03d}: object={int(obj_mask.sum())}, "
                f"gripper={int(gripper_mask.sum())}, env={int(env_mask.sum())}"
            )

    with open(output_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "traj_path": str(Path(args.traj_path).resolve()),
                "traj_name": args.traj_name,
                "frames": frames,
                "goals": manifest,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Saved {len(manifest)} goals to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
