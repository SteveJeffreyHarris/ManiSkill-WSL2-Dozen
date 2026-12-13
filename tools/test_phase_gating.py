from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import torch

import mani_skill.envs
from mani_skill.utils.rewards import (
    GoalConditionedRelationRewardWrapper,
    ThresholdPhaseGate,
)
from mani_skill.utils.wrappers.goal_pointcloud import GoalConditionedPointCloudWrapper


PHASE_CONFIGS = [
    {
        "name": "grasp",
        "goal_frame": 40,
        "relation_weight": 1.0,
        "threshold": 0.8,
    },
    {
        "name": "place",
        "goal_frame": 74,
        "relation_weight": 1.0,
        "threshold": 0.98,
    },
]


def test_threshold_phase_gate():
    gate = ThresholdPhaseGate(
        PHASE_CONFIGS,
        num_envs=2,
        device="cpu",
        threshold=0.8,
        consecutive_steps=3,
    )

    gate.update(torch.tensor([0.70, 0.70]))
    assert gate.phase_index.tolist() == [0, 0]

    gate.update(torch.tensor([0.90, 0.70]))
    assert gate.phase_index.tolist() == [0, 0]
    assert gate.consecutive_count.tolist() == [1, 0]

    gate.update(torch.tensor([0.70, 0.70]))
    assert gate.consecutive_count.tolist() == [0, 0]

    gate.update(torch.tensor([0.90, 0.70]))
    gate.update(torch.tensor([0.90, 0.70]))
    gate.update(torch.tensor([0.90, 0.70]))
    assert gate.phase_index.tolist() == [1, 0]
    assert gate.consecutive_count.tolist() == [0, 0]

    gate.update(torch.tensor([0.99, 0.99]))
    gate.update(torch.tensor([0.99, 0.99]))
    gate.update(torch.tensor([0.99, 0.99]))
    assert gate.phase_index.tolist() == [1, 1]
    assert gate.done.tolist() == [True, False]

    gate.update(torch.tensor([0.99, 0.99]))
    gate.update(torch.tensor([0.99, 0.99]))
    gate.update(torch.tensor([0.99, 0.99]))
    assert gate.done.tolist() == [True, True]

    gate.reset(torch.tensor([0]))
    assert gate.phase_index.tolist() == [0, 1]
    assert gate.done.tolist() == [False, True]

    gate.reset()
    assert gate.phase_index.tolist() == [0, 0]
    assert gate.done.tolist() == [False, False]
    print("threshold phase gate tests passed")


def test_reward_wrapper_integration():
    env = gym.make(
        "PickCube-v1",
        robot_uids="panda_wristcam",
        obs_mode="pointcloud",
        reward_mode="normalized_dense",
        sensor_configs={"width": 256, "height": 256},
    )
    env = GoalConditionedPointCloudWrapper(env)
    env = GoalConditionedRelationRewardWrapper(
        env,
        goal_bank_dir=Path(__file__).resolve().parents[1]
        / "data/pickcube_goal_bank_512_wristcam",
        phase_configs=PHASE_CONFIGS,
        threshold=0.8,
        consecutive_steps=3,
    )

    observation, info = env.reset(seed=0)
    assert observation["P_obj"].shape == (1, 512, 3)
    assert info["phase_index"].tolist() == [0]
    assert info["phase_name"] == ["grasp"]

    for step in range(3):
        observation, reward, terminated, truncated, info = env.step(
            env.action_space.sample() * 0
        )
        assert reward.shape == (1,)
        assert info["relation_reward"].shape == (1,)
        assert info["relation_distance"].shape == (1,)
        print(
            f"step={step} phase={info['phase_name'][0]} "
            f"task={info['task_reward'].item():.4f} "
            f"relation={info['relation_reward'].item():.4f} "
            f"combined={reward.item():.4f} "
            f"count={info['phase_consecutive_count'].item()}"
        )

    env.close()
    print("reward wrapper integration test passed")


if __name__ == "__main__":
    test_threshold_phase_gate()
    test_reward_wrapper_integration()
