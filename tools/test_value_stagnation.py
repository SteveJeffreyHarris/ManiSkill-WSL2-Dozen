from __future__ import annotations

import torch

from mani_skill.utils.rewards import ValueStagnationTracker


def main():
    tracker = ValueStagnationTracker(
        num_envs=2,
        window_size=2,
        epsilon=0.01,
        penalty_weight=0.1,
        device="cpu",
    )

    tracker.update(torch.zeros(2), torch.zeros(2, dtype=torch.long))
    tracker.update(torch.zeros(2), torch.zeros(2, dtype=torch.long))
    penalty, improvement, ready = tracker.update(
        torch.zeros(2), torch.zeros(2, dtype=torch.long)
    )
    assert ready.tolist() == [True, True]
    assert torch.allclose(improvement, torch.zeros(2))
    assert torch.allclose(penalty, torch.full((2,), -0.002))

    tracker.reset()
    tracker.update(torch.zeros(2), torch.zeros(2, dtype=torch.long))
    tracker.update(torch.full((2,), 0.1), torch.zeros(2, dtype=torch.long))
    penalty, improvement, ready = tracker.update(
        torch.full((2,), 0.2), torch.zeros(2, dtype=torch.long)
    )
    assert ready.tolist() == [True, True]
    assert torch.allclose(improvement, torch.full((2,), 0.2))
    assert torch.allclose(penalty, torch.zeros(2))

    tracker.reset()
    tracker.update(torch.full((2,), 0.2), torch.zeros(2, dtype=torch.long))
    tracker.update(torch.full((2,), 0.1), torch.zeros(2, dtype=torch.long))
    penalty, improvement, ready = tracker.update(
        torch.zeros(2), torch.zeros(2, dtype=torch.long)
    )
    assert torch.allclose(improvement, torch.full((2,), -0.2))
    assert torch.allclose(penalty, torch.full((2,), -0.022))

    tracker.reset()
    tracker.update(torch.zeros(2), torch.zeros(2, dtype=torch.long))
    tracker.update(torch.zeros(2), torch.zeros(2, dtype=torch.long))
    penalty, _, ready = tracker.update(
        torch.zeros(2), torch.tensor([1, 0], dtype=torch.long)
    )
    assert ready.tolist() == [False, True]
    assert penalty[0].item() == 0.0
    assert penalty[1].item() < 0.0

    tracker.reset(torch.tensor([0]))
    assert tracker.count.tolist() == [0, 3]

    tracker.reset(torch.tensor([True, False]))
    assert tracker.count.tolist() == [0, 3]

    print("value stagnation tracker tests passed")


if __name__ == "__main__":
    main()
