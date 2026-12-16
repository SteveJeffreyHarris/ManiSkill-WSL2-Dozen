from __future__ import annotations

from pathlib import Path

import torch

from mani_skill.utils.rewards.pointcloud_relation import PointCloudRelationReward


def make_gripper() -> torch.Tensor:
    points = []
    for x in (-0.04, 0.04):
        for y in torch.linspace(-0.03, 0.03, 5):
            for z in torch.linspace(-0.02, 0.02, 5):
                points.append([x, float(y), float(z)])
    return torch.tensor(points, dtype=torch.float32)


def make_object() -> torch.Tensor:
    generator = torch.Generator().manual_seed(11)
    directions = torch.randn((256, 3), generator=generator)
    directions = directions / directions.norm(dim=1, keepdim=True)
    return directions * 0.02


def make_environment() -> torch.Tensor:
    x = torch.linspace(-0.2, 0.2, 12)
    y = torch.linspace(-0.2, 0.2, 12)
    grid = torch.cartesian_prod(x, y)
    return torch.cat([grid, torch.full((len(grid), 1), -0.02)], dim=1)


def rigid_transform(
    points: torch.Tensor, translation: torch.Tensor, angle: float, axis: str
) -> torch.Tensor:
    if axis == "x":
        rotation = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, torch.cos(torch.tensor(angle)), -torch.sin(torch.tensor(angle))],
                [0.0, torch.sin(torch.tensor(angle)), torch.cos(torch.tensor(angle))],
            ]
        )
    elif axis == "y":
        rotation = torch.tensor(
            [
                [torch.cos(torch.tensor(angle)), 0.0, torch.sin(torch.tensor(angle))],
                [0.0, 1.0, 0.0],
                [-torch.sin(torch.tensor(angle)), 0.0, torch.cos(torch.tensor(angle))],
            ]
        )
    else:
        rotation = torch.tensor(
            [
                [torch.cos(torch.tensor(angle)), -torch.sin(torch.tensor(angle)), 0.0],
                [torch.sin(torch.tensor(angle)), torch.cos(torch.tensor(angle)), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
    return points @ rotation.T + translation


def observation(
    gripper: torch.Tensor,
    obj: torch.Tensor,
    env: torch.Tensor,
) -> dict[str, torch.Tensor]:
    return {
        "P_gripper": gripper,
        "P_obj": obj,
        "P_env": env,
        "M_gripper": torch.ones(len(gripper), dtype=torch.bool),
        "M_obj": torch.ones(len(obj), dtype=torch.bool),
        "M_env": torch.ones(len(env), dtype=torch.bool),
    }


def add_padding(obs: dict[str, torch.Tensor], count: int = 128):
    padded = {}
    for key, value in obs.items():
        if key.startswith("P_"):
            padding = torch.zeros((count, 3), dtype=value.dtype)
            padded[key] = torch.cat([value, padding], dim=0)
        elif key.startswith("M_"):
            padding = torch.zeros(count, dtype=torch.bool)
            padded[key] = torch.cat([value, padding], dim=0)
        else:
            padded[key] = value
    return padded


def main():
    torch.manual_seed(0)
    reward_fn = PointCloudRelationReward(temperature=0.02, sigma=1.5)
    gripper = make_gripper()
    obj = make_object()
    env = make_environment()
    goal = observation(gripper, obj, env)

    with torch.no_grad():
        identical = reward_fn(goal, goal)
        assert torch.allclose(identical["reward"], torch.ones(1), atol=1e-5)
        assert identical["relation_distance"].item() < 1e-6

        current_transformed = observation(
            rigid_transform(
                gripper,
                torch.tensor([0.4, -0.2, 0.1]),
                angle=0.8,
                axis="z",
            ),
            rigid_transform(
                obj,
                torch.tensor([0.4, -0.2, 0.1]),
                angle=0.8,
                axis="z",
            ),
            rigid_transform(
                env,
                torch.tensor([0.4, -0.2, 0.1]),
                angle=0.8,
                axis="z",
            ),
        )
        goal_transformed = observation(
            rigid_transform(
                gripper,
                torch.tensor([-0.3, 0.5, 0.2]),
                angle=-1.1,
                axis="y",
            ),
            rigid_transform(
                obj,
                torch.tensor([-0.3, 0.5, 0.2]),
                angle=-1.1,
                axis="y",
            ),
            rigid_transform(
                env,
                torch.tensor([-0.3, 0.5, 0.2]),
                angle=-1.1,
                axis="y",
            ),
        )
        invariant = reward_fn(current_transformed, goal_transformed)
        assert torch.allclose(
            invariant["reward"], identical["reward"], atol=1e-3, rtol=1e-3
        )

        moved_obj = obj + torch.tensor([0.05, 0.0, 0.0])
        sensitive = reward_fn(observation(gripper, moved_obj, env), goal)
        assert sensitive["reward"].item() < identical["reward"].item() - 0.05
        assert sensitive["oe_distance"].item() > 1e-6

        moved_env = env + torch.tensor([0.0, 0.0, 0.05])
        ge_sensitive = reward_fn(observation(gripper, obj, moved_env), goal)
        assert ge_sensitive["ge_distance"].item() > 1e-6

        padded_current = add_padding(observation(gripper, obj, env))
        padded_goal = add_padding(goal)
        padded = reward_fn(padded_current, padded_goal)
        assert torch.allclose(padded["reward"], identical["reward"], atol=1e-5)

        goal_path = (
            Path(__file__).resolve().parents[1]
            / "data/pickcube_goal_bank_512_wristcam_triton/traj_0_frame_020.pt"
        )
        real_goal = torch.load(goal_path, map_location="cpu", weights_only=False)
        real_identical = reward_fn(real_goal, real_goal)
        assert real_identical["reward"].item() > 0.99999

        batched_current = {
            key: torch.stack([goal[key], current_transformed[key]], dim=0)
            for key in goal
        }
        batched_goal = {
            key: torch.stack([goal[key], goal_transformed[key]], dim=0)
            for key in goal
        }
        batched = reward_fn(batched_current, batched_goal)
        assert batched["reward"].shape == (2,)

    print("identical reward:", identical["reward"].item())
    print("rigid-transform reward:", invariant["reward"].item())
    print("moved-object reward:", sensitive["reward"].item())
    print("moved-object OE distance:", sensitive["oe_distance"].item())
    print("moved-environment GE distance:", ge_sensitive["ge_distance"].item())
    print("padding reward:", padded["reward"].item())
    print("real goal self reward:", real_identical["reward"].item())
    print("batched rewards:", batched["reward"].tolist())
    print("all relation reward tests passed")


if __name__ == "__main__":
    main()
