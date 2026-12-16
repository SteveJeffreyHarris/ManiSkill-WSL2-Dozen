from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import torch

from mani_skill.utils.rewards import (
    GoalConditionedRelationRewardWrapper,
    ThresholdPhaseGate,
)
from mani_skill.utils.wrappers.goal_pointcloud import GoalConditionedPointCloudWrapper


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


def test_threshold_phase_gate():
    gate = ThresholdPhaseGate(
        PHASE_CONFIGS,
        num_envs=2,
        device="cpu",
        threshold=0.8,
        consecutive_steps=3,
    )

    gate.update(torch.tensor([0.99, 0.60]))
    assert gate.phase_index.tolist() == [0, 0]
    assert gate.consecutive_count.tolist() == [1, 0]

    gate.update(torch.tensor([0.60, 0.60]))
    assert gate.consecutive_count.tolist() == [0, 0]

    for target_phase in range(1, len(PHASE_CONFIGS)):
        for _ in range(3):
            gate.update(torch.tensor([0.99, 0.60]))
        assert gate.phase_index.tolist() == [target_phase, 0]
        assert gate.consecutive_count.tolist() == [0, 0]

    for _ in range(3):
        gate.update(torch.tensor([0.99, 0.60]))
    assert gate.done.tolist() == [True, False]

    gate.reset(torch.tensor([0]))
    assert gate.phase_index.tolist() == [0, 0]
    assert gate.done.tolist() == [False, False]

    gate.reset()
    assert gate.phase_index.tolist() == [0, 0]
    assert gate.done.tolist() == [False, False]
    print("threshold phase gate tests passed")


def test_reward_wrapper_integration():
    env = gym.make(
        "PickCube-v1",
        robot_uids="panda_wristcam",
        obs_mode="pointcloud",
        reward_mode="none",
        sensor_configs={"width": 256, "height": 256},
    )
    env = GoalConditionedPointCloudWrapper(env)
    env = GoalConditionedRelationRewardWrapper(
        env,
        goal_bank_dir=Path(__file__).resolve().parents[1]
        / "data/pickcube_goal_bank_512_wristcam_triton",
        phase_configs=[PHASE_CONFIGS[-1]],
        threshold=0.8,
        consecutive_steps=3,
    )

    observation, info = env.reset(seed=0)
    assert observation["P_obj"].shape == (1, 512, 3)
    assert info["phase_index"].tolist() == [0]
    assert info["phase_name"] == [PHASE_CONFIGS[-1]["name"]]

    for step in range(3):
        observation, reward, _, _, info = env.step(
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
